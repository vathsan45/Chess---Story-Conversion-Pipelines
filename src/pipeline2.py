"""
pipeline2.py
------------
Pipeline 2: Emotional Scores → Story → Extracted Emotional Scores

COMPONENTS:
-----------
  1. StoryGenerator
       Takes S1 (emotional sequence) + setting + relationship + outcome tone
       Calls Groq/Llama 3.3 to produce a story.
       Fixed — no weights updated here.

  2. ExtractionModel
       Sentence transformer (frozen) + MLP regression head (trainable).
       Reads a story sentence by sentence.
       Outputs emotional score vector per sentence.
       The only learnable component in the entire system.

  3. TrainingDataGenerator
       Pulls games from analysis_results.json or a folder of PGN files.
       Runs Pipeline 1 to get S1.
       Calls StoryGenerator across varied settings.
       Saves (story, S1) pairs as training data.

  4. Trainer
       Loads training pairs.
       Runs extraction model on each story.
       Computes DTW(S1, S2) loss.
       Backpropagates through MLP only.
       Saves best model checkpoint.

  5. Inference
       Loads trained model.
       Takes any story.
       Returns S2 — emotional sequence extracted from story.

USAGE:
------
  # Step 1 — Generate training data
  python pipeline2.py --mode generate
      --groq-key YOUR_KEY
      --games-json analysis_results.json
      --n-stories 500
      --out-dir training_data

  # Step 2 — Train extraction model
  python pipeline2.py --mode train
      --training-dir training_data
      --epochs 20
      --out-model extraction_model.pt

  # Step 3 — Extract emotional sequence from a story
  python pipeline2.py --mode extract
      --model extraction_model.pt
      --story "path/to/story.txt"
      --out-json s2.json

  # Step 4 — Full pipeline (story in, S2 out, for use with Pipeline 3)
  python pipeline2.py --mode full
      --model extraction_model.pt
      --s1 emotional_sequence.json
      --groq-key YOUR_KEY
      --setting war
      --relationship "rival nations"
      --outcome "make the winner feel like one"
      --out-s2 s2.json
      --out-story story.txt
"""

import os
import json
import math
import time
import random
import argparse
import re
from typing import Optional

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import GroqKeyManager, MODEL_PATH, TRAINING_DIR, LLM_MODEL, INPUT_DIR, OUTPUT_DIR


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer


# -----------------------------------------------------------------------------
# Settings and relationships for varied training data
# The extraction model generalizes better when trained on diverse contexts.
# -----------------------------------------------------------------------------

SETTINGS = [
    "war",
    "boxing",
    "politics",
    "corporate takeover",
    "courtroom",
    "chess tournament",
    "election campaign",
    "scientific rivalry",
    "sports championship",
    "negotiation",
]

RELATIONSHIPS = [
    "rival nations",
    "opponents",
    "opposing party leaders",
    "rival companies",
    "prosecutor and defendant",
    "two grandmasters",
    "two candidates",
    "rival scientists",
    "two teams",
    "union and management",
]

OUTCOME_TONES = [
    "make the winner feel like one",
    "make winning feel hollow",
    "both sides lose something",
    "the winner earns it completely",
    "pyrrhic victory",
]

# Pair settings with relationships naturally
SETTING_PAIRS = list(zip(SETTINGS, RELATIONSHIPS))


# -----------------------------------------------------------------------------
# Emotional distance and DTW — self-contained, no Pipeline 1 dependency
# -----------------------------------------------------------------------------

EMOTION_WEIGHTS = [0.25, 0.25, 0.15, 0.15, 0.10, 0.10]


def emotional_distance(v1, v2):
    return sum(w * abs(a - b) for w, a, b in zip(EMOTION_WEIGHTS, v1, v2))


def dtw_loss(seq1, seq2):
    """
    DTW distance between two sequences of emotional vectors.
    seq1, seq2: lists of 6-element lists (or tensors).
    Returns scalar tensor — differentiable through seq2.

    seq1 = S1 (ground truth, detached)
    seq2 = S2 (model output, needs gradient)
    """
    n, m = len(seq1), len(seq2)
    INF = float("inf")

    # Build cost matrix
    # seq1 is ground truth (no grad), seq2 is model output (has grad)
    dtw = [[torch.tensor(INF)] * (m + 1) for _ in range(n + 1)]
    dtw[0][0] = torch.tensor(0.0)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            v1 = seq1[i - 1]  # ground truth vector
            v2 = seq2[j - 1]  # model output vector (tensor with grad)
            if isinstance(v1, (list, tuple)):
                v1 = torch.tensor(v1, dtype=torch.float32)
            cost = sum(
                w * torch.abs(v1[k] - v2[k])
                for k, w in enumerate(EMOTION_WEIGHTS)
            )
            prev = torch.stack([
                dtw[i-1][j] if dtw[i-1][j] != torch.tensor(INF) else torch.tensor(1e6),
                dtw[i][j-1] if dtw[i][j-1] != torch.tensor(INF) else torch.tensor(1e6),
                dtw[i-1][j-1] if dtw[i-1][j-1] != torch.tensor(INF) else torch.tensor(1e6),
            ])
            dtw[i][j] = cost + torch.min(prev)

    return dtw[n][m]


# -----------------------------------------------------------------------------
# 1. Story Generator
# Calls Groq/Llama 3.3 with your validated prompt format.
# Fixed — no weights here.
# -----------------------------------------------------------------------------

STORY_PROMPT = """You are a literary translator of game states into narrative fiction.

You will be given a sequence of emotional states for two characters across time,
alongside numerical scores for confidence, anxiety, and aggression per state,
and a tension level per state.

Your rules:
- NEVER name any emotion directly. No words like anxious, confident, dominant, desperate, aggressive.
- Translate each emotional state into a SITUATION whose natural weight produces that feeling in the reader.
- Honor the SHAPE of the data — the opening, the reversals, the volatility windows, the decisive moments, the ending.
- Every major shift in the data must appear as a concrete story beat. Nothing smoothed over.
- Characters must be equally present on the page. The losing character's arc matters as much as the winner's.
- One specific physical or sensory detail per major beat. No abstract descriptions.
- Hard limit: {word_limit} words.

Setting: {setting}
Relationship: {relationship}
Outcome tone: {outcome_tone}

Data (one row per game state):
State | W_conf | B_conf | W_anx | B_anx | W_aggr | B_aggr | Tension | W_emotion | B_emotion
{data_rows}

Write the story now. No preamble. No explanation. Just the story."""


def format_data_rows(emotional_sequence):
    """Format emotional sequence into the table the prompt expects."""
    rows = []
    for s in emotional_sequence:
        rows.append(
            f"{s.get('state_index', s.get('move_number', 0)):3d} | "
            f"{s['white_confidence']:5.2f} | "
            f"{s['black_confidence']:5.2f} | "
            f"{s['white_anxiety']:5.2f} | "
            f"{s['black_anxiety']:5.2f} | "
            f"{s['white_aggression']:5.2f} | "
            f"{s['black_aggression']:5.2f} | "
            f"{s.get('tension_level', 'Medium'):10s} | "
            f"{s.get('white_emotion', ''):25s} | "
            f"{s.get('black_emotion', '')}"
        )
    return "\n".join(rows)


class StoryGenerator:
    """
    Generates stories from emotional sequences using Groq/Llama 3.3.
    Fixed component — no training here.
    """

    def __init__(self, groq_api_key_or_manager, model: str = "llama-3.1-8b-instant"):
        self.model = model
        if isinstance(groq_api_key_or_manager, str):
            self.key_manager = GroqKeyManager([groq_api_key_or_manager])
        else:
            self.key_manager = groq_api_key_or_manager

    def generate(
        self,
        emotional_sequence: list,
        setting: str,
        relationship: str,
        outcome_tone: str,
        word_limit: int = None,
    ) -> str:
        if word_limit is None:
            # Scale word limit with game length
            word_limit = max(200, min(600, 150 + len(emotional_sequence) * 3))

        data_rows = format_data_rows(emotional_sequence)

        prompt = STORY_PROMPT.format(
            setting=setting,
            relationship=relationship,
            outcome_tone=outcome_tone,
            word_limit=word_limit,
            data_rows=data_rows,
        )

        max_retries = max(5, len(self.key_manager.keys) * 2)
        backoff = 10
        for attempt in range(max_retries):
            try:
                client = self.key_manager.get_client()
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=1200,
                    temperature=0.7,
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                err_str = str(e).lower()
                is_rate_limit = "rate_limit" in err_str or "429" in err_str or "tokens" in err_str
                if is_rate_limit and len(self.key_manager.keys) > 1:
                    print(f"Rate limit hit. Rotating key...")
                    self.key_manager.rotate_key()
                    time.sleep(2)
                else:
                    print(f"Groq API call error: {e}. Attempt {attempt+1}/{max_retries}")
                    if attempt == max_retries - 1:
                        raise e
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 60)

class ExtractionMLP(nn.Module):
    """
    MLP regression head on top of frozen sentence embeddings.
    Maps 384-dim sentence embedding → 6 emotional scores in [0, 10].
    """

    def __init__(self, input_dim: int = 384, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 6),
            nn.Sigmoid(),  # outputs in [0, 1]
        )

    def forward(self, x):
        # Scale sigmoid output to [0, 10]
        return self.net(x) * 10.0


class ExtractionModel:
    """
    Full extraction model: sentence transformer + MLP head.

    Usage:
        model = ExtractionModel()
        s2 = model.extract(story_text)
        # s2 is list of 6-element lists, one per sentence
    """

    def __init__(
        self,
        encoder_name: str = "all-MiniLM-L6-v2",
        device: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Extraction model device: {self.device}")

        # Frozen sentence encoder
        print(f"Loading sentence encoder: {encoder_name}")
        self.encoder = SentenceTransformer(encoder_name)
        self.encoder.to(self.device)
        for param in self.encoder.parameters():
            param.requires_grad = False

        # Trainable MLP head
        input_dim = self.encoder.get_sentence_embedding_dimension()
        self.mlp = ExtractionMLP(input_dim=input_dim).to(self.device)

        print(f"Encoder dim: {input_dim}")
        print(f"MLP parameters: {sum(p.numel() for p in self.mlp.parameters()):,}")

    def extract(self, story: str) -> list:
        """
        Extract emotional sequence from a story.

        Splits story into sentences, encodes each, runs MLP.
        Returns list of 6-element lists — one per sentence.
        DTW handles alignment to S1's state count.
        """
        sentences = self._split_sentences(story)
        if not sentences:
            return []

        self.mlp.eval()
        with torch.no_grad():
            embeddings = self.encoder.encode(
                sentences,
                convert_to_tensor=True,
                device=self.device,
                show_progress_bar=False,
            )
            outputs = self.mlp(embeddings)

        return outputs.cpu().tolist()

    def extract_with_grad(self, story: str):
        """
        Extract with gradients — used during training.
        Returns tensor of shape [n_sentences, 6].
        """
        sentences = self._split_sentences(story)
        if not sentences:
            return torch.zeros(1, 6, device=self.device)

        self.mlp.train()
        embeddings = self.encoder.encode(
            sentences,
            convert_to_tensor=True,
            device=self.device,
            show_progress_bar=False,
        )
        # Encoder is frozen — detach to prevent grad flow into it
        embeddings = embeddings.detach().clone()
        outputs = self.mlp(embeddings)
        return outputs

    def _split_sentences(self, text: str) -> list:
        """
        Split story into sentences.
        Simple rule-based — good enough for literary prose.
        Filters out very short fragments.
        """
        # Split on sentence-ending punctuation
        raw = re.split(r'(?<=[.!?])\s+', text.strip())
        # Filter blanks and very short fragments
        sentences = [s.strip() for s in raw if len(s.strip()) > 15]
        return sentences

    def save(self, path: str):
        torch.save({
            "mlp_state": self.mlp.state_dict(),
            "encoder_name": "all-MiniLM-L6-v2",
        }, path)
        print(f"Model saved: {path}")

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.mlp.load_state_dict(checkpoint["mlp_state"])
        print(f"Model loaded: {path}")


# -----------------------------------------------------------------------------
# 3. Training Data Generator
# Generates (story, S1) pairs from chess games + Groq LLM.
# -----------------------------------------------------------------------------

class TrainingDataGenerator:
    """
    Generates training pairs: (story, emotional_sequence).

    For each game:
      - Load emotional sequence (S1) from Pipeline 1 output
      - Pick random setting + relationship + outcome tone
      - Call Groq to generate story
      - Save pair to disk
    """

    def __init__(self, groq_api_key_or_manager, out_dir: str = None, llm_model: str = "llama-3.1-8b-instant"):
        if out_dir is None:
            out_dir = TRAINING_DIR
        self.generator = StoryGenerator(groq_api_key_or_manager, model=llm_model)
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

    def generate_from_emotional_sequences(
        self,
        sequences: list,
        n_stories: int = 500,
        delay: float = 0.5,
    ):
        """
        Generate training pairs from a list of emotional sequences.

        sequences: list of emotional sequences (each is a list of state dicts)
        n_stories: total number of stories to generate
        delay: seconds between API calls (rate limiting)
        """
        print(f"Generating {n_stories} training stories...")
        print(f"Output: {self.out_dir}/\n")

        # Check existing
        existing = len([f for f in os.listdir(self.out_dir) if f.endswith(".json")])
        if existing > 0:
            print(f"Found {existing} existing pairs — resuming from {existing}.")

        generated = 0
        errors = 0
        start = time.time()

        for i in range(existing, n_stories):
            # Pick a sequence (cycle through available ones)
            seq = sequences[i % len(sequences)]

            # Pick varied setting/relationship/outcome
            setting_idx = i % len(SETTING_PAIRS)
            setting, relationship = SETTING_PAIRS[setting_idx]
            outcome_tone = OUTCOME_TONES[i % len(OUTCOME_TONES)]

            try:
                story = self.generator.generate(
                    emotional_sequence=seq,
                    setting=setting,
                    relationship=relationship,
                    outcome_tone=outcome_tone,
                )

                pair = {
                    "story":              story,
                    "emotional_sequence": seq,
                    "setting":            setting,
                    "relationship":       relationship,
                    "outcome_tone":       outcome_tone,
                    "n_states":           len(seq),
                }

                out_path = os.path.join(self.out_dir, f"pair_{i:05d}.json")
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(pair, f, indent=2)

                generated += 1

                if generated % 10 == 0:
                    elapsed = time.time() - start
                    rate = generated / elapsed
                    remaining = (n_stories - existing - generated) / rate
                    print(
                        f"  Generated: {generated:4d}/{n_stories-existing} | "
                        f"Errors: {errors} | "
                        f"ETA: {remaining/60:.1f}m | "
                        f"Setting: {setting}"
                    )

                time.sleep(delay)

            except Exception as e:
                errors += 1
                print(f"  Error at pair {i}: {e}")
                time.sleep(2)  # longer wait on error
                continue

        print(f"\nGeneration complete.")
        print(f"Generated: {generated} | Errors: {errors}")
        print(f"Total pairs in {self.out_dir}: {existing + generated}")


# -----------------------------------------------------------------------------
# 4. Dataset
# -----------------------------------------------------------------------------

class StoryEmotionDataset(Dataset):
    """
    PyTorch dataset of (story, S1) pairs.
    Loads from training_data/ directory.
    """

    def __init__(self, data_dir: str, max_pairs: int = None):
        self.pairs = []
        files = sorted([
            f for f in os.listdir(data_dir) if f.endswith(".json")
        ])
        if max_pairs:
            files = files[:max_pairs]

        for fname in files:
            with open(os.path.join(data_dir, fname), encoding="utf-8") as f:
                pair = json.load(f)
            self.pairs.append({
                "story": pair["story"],
                "s1":    pair["emotional_sequence"],
            })

        print(f"Dataset: {len(self.pairs)} pairs loaded from {data_dir}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


# -----------------------------------------------------------------------------
# 5. Trainer
# -----------------------------------------------------------------------------

class Trainer:
    """
    Trains the ExtractionModel using DTW(S1, S2) as loss.

    Only the MLP head trains. Sentence encoder stays frozen.
    Saves best model checkpoint based on validation loss.
    """

    def __init__(
        self,
        model: ExtractionModel,
        out_model: str = "extraction_model.pt",
        lr: float = 1e-3,
    ):
        self.model = model
        self.out_model = out_model
        self.optimizer = optim.Adam(model.mlp.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=3, factor=0.5
        )
        self.best_val_loss = float("inf")

    def train(
        self,
        data_dir: str,
        epochs: int = 20,
        val_split: float = 0.1,
        max_pairs: int = None,
    ):
        """
        Train the extraction model.

        Parameters
        ----------
        data_dir    Directory containing pair_XXXXX.json files
        epochs      Training epochs
        val_split   Fraction of data used for validation
        max_pairs   Cap training data (useful for quick tests)
        """
        dataset = StoryEmotionDataset(data_dir, max_pairs=max_pairs)

        if len(dataset) < 2:
            raise ValueError(
                f"Need at least 2 training pairs. Found {len(dataset)}. "
                f"Run --mode generate first."
            )

        # Train/val split
        n_val = max(1, int(len(dataset) * val_split))
        n_train = len(dataset) - n_val
        train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val])

        print(f"\nTraining: {n_train} pairs | Validation: {n_val} pairs")
        print(f"Epochs: {epochs} | LR: {self.optimizer.param_groups[0]['lr']}\n")

        for epoch in range(1, epochs + 1):
            train_loss = self._run_epoch(train_set, training=True)
            val_loss   = self._run_epoch(val_set,   training=False)

            self.scheduler.step(val_loss)

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.model.save(self.out_model)
                marker = " ← best"
            else:
                marker = ""

            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train loss: {train_loss:.4f} | "
                f"Val loss: {val_loss:.4f}{marker}"
            )

        print(f"\nTraining complete. Best val loss: {self.best_val_loss:.4f}")
        print(f"Best model saved to: {self.out_model}")

    def _run_epoch(self, dataset, training: bool) -> float:
        """Run one epoch. Returns mean DTW loss."""
        total_loss = 0.0
        n = 0

        for item in dataset:
            story = item["story"]
            s1 = item["s1"]

            # S1 as list of float lists
            s1_vectors = [
                [
                    s["white_confidence"],
                    s["black_confidence"],
                    s["white_anxiety"],
                    s["black_anxiety"],
                    s["white_aggression"],
                    s["black_aggression"],
                ]
                for s in s1
            ]

            if training:
                self.optimizer.zero_grad()
                s2_tensor = self.model.extract_with_grad(story)
                # Convert to list of tensors for DTW
                s2_vectors = [s2_tensor[i] for i in range(s2_tensor.shape[0])]
            else:
                with torch.no_grad():
                    s2_raw = self.model.extract(story)
                    s2_vectors = [
                        torch.tensor(v, dtype=torch.float32)
                        for v in s2_raw
                    ]

            if not s2_vectors or not s1_vectors:
                continue

            loss = dtw_loss(s1_vectors, s2_vectors)

            if training and loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.mlp.parameters(), 1.0)
                self.optimizer.step()

            total_loss += loss.item()
            n += 1

        return total_loss / max(n, 1)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pipeline 2: Emotional scores ↔ Story"
    )
    parser.add_argument("--mode", required=True,
                        choices=["generate", "train", "extract", "full"],
                        help=(
                            "generate = make training pairs | "
                            "train = train extraction model | "
                            "extract = run model on story | "
                            "full = S1 → story → S2 end to end"
                        ))

    # Generate mode
    parser.add_argument("--groq-key", help="Groq API key (defaults to .env keys if not provided)")
    parser.add_argument("--sequences-json", default=os.path.join(INPUT_DIR, "analysis_results.json"),
                        help="JSON file containing list of emotional sequences")
    parser.add_argument("--n-stories", type=int, default=500)
    parser.add_argument("--out-dir", default=TRAINING_DIR)
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Seconds between Groq API calls")
    parser.add_argument("--llm-model", default="llama-3.1-8b-instant",
                        help="Groq model to use. Cheaper option: llama3-8b-8192")

    # Train mode
    parser.add_argument("--training-dir", default=TRAINING_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out-model", default=MODEL_PATH)

    # Extract mode
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--story", default=os.path.join(OUTPUT_DIR, "story.txt"), help="Path to story .txt file")
    parser.add_argument("--out-json", default=os.path.join(OUTPUT_DIR, "s2.json"))

    # Full mode
    parser.add_argument("--s1", default=os.path.join(INPUT_DIR, "emotional_sequence.json"), help="Path to emotional_sequence.json")
    parser.add_argument("--setting", default="war")
    parser.add_argument("--relationship", default="rival nations")
    parser.add_argument("--outcome", default="make the winner feel like one")
    parser.add_argument("--out-story", default=os.path.join(OUTPUT_DIR, "story.txt"))
    parser.add_argument("--out-s2", default=os.path.join(OUTPUT_DIR, "s2.json"))

    args = parser.parse_args()

    # ── GENERATE ──────────────────────────────────────────────────────────────
    if args.mode == "generate":
        if not args.groq_key and not os.environ.get("GROQ_API_KEYS") and not os.environ.get("GROQ_API_KEY"):
            print("ERROR: --groq-key or GROQ_API_KEYS in .env required for generate mode")
            exit(1)
        if not args.sequences_json:
            print("ERROR: --sequences-json required for generate mode")
            exit(1)
        if not os.path.exists(args.sequences_json):
            print(f"ERROR: File not found: {args.sequences_json}")
            exit(1)

        with open(args.sequences_json, encoding="utf-8") as f:
            data = json.load(f)

        # Handle both single sequence and list of sequences
        if isinstance(data, list) and len(data) > 0:
            if isinstance(data[0], dict) and "white_confidence" in data[0]:
                # Single emotional sequence
                sequences = [data]
                print(f"Loaded 1 emotional sequence ({len(data)} states).")
            elif isinstance(data[0], list):
                # List of sequences
                sequences = data
                print(f"Loaded {len(sequences)} emotional sequences.")
            else:
                sequences = [data]
        else:
            sequences = [data]

        key_mgr = GroqKeyManager([args.groq_key]) if args.groq_key else GroqKeyManager()
        gen = TrainingDataGenerator(
            groq_api_key_or_manager=key_mgr,
            out_dir=args.out_dir,
            llm_model=args.llm_model,
        )
        gen.generate_from_emotional_sequences(
            sequences=sequences,
            n_stories=args.n_stories,
            delay=args.delay,
        )

    # ── TRAIN ─────────────────────────────────────────────────────────────────
    elif args.mode == "train":
        if not os.path.exists(args.training_dir):
            print(f"ERROR: Training directory not found: {args.training_dir}")
            exit(1)

        model = ExtractionModel()
        trainer = Trainer(model, out_model=args.out_model, lr=args.lr)
        trainer.train(
            data_dir=args.training_dir,
            epochs=args.epochs,
            val_split=args.val_split,
            max_pairs=args.max_pairs,
        )

    # ── EXTRACT ───────────────────────────────────────────────────────────────
    elif args.mode == "extract":
        if not os.path.exists(args.model):
            print(f"ERROR: Model not found: {args.model}")
            exit(1)
        if not args.story:
            print("ERROR: --story required for extract mode")
            exit(1)
        if not os.path.exists(args.story):
            print(f"ERROR: Story file not found: {args.story}")
            exit(1)

        with open(args.story, encoding="utf-8") as f:
            story_text = f.read()

        model = ExtractionModel()
        model.load(args.model)
        s2 = model.extract(story_text)

        # Format as proper state dicts
        s2_states = []
        keys = ["white_confidence", "black_confidence",
                "white_anxiety", "black_anxiety",
                "white_aggression", "black_aggression"]
        for i, vec in enumerate(s2):
            state = {"state_index": i}
            for k, v in zip(keys, vec):
                state[k] = round(v, 4)
            s2_states.append(state)

        with open(args.out_json, "w") as f:
            json.dump(s2_states, f, indent=2)

        print(f"Extracted {len(s2_states)} states from story.")
        print(f"Saved S2 to: {args.out_json}")

    # ── FULL ──────────────────────────────────────────────────────────────────
    elif args.mode == "full":
        if not args.groq_key and not os.environ.get("GROQ_API_KEYS") and not os.environ.get("GROQ_API_KEY"):
            print("ERROR: --groq-key or GROQ_API_KEYS in .env required for full mode")
            exit(1)
        if not args.s1:
            print("ERROR: --s1 required for full mode")
            exit(1)
        if not os.path.exists(args.model):
            print(f"ERROR: Model not found: {args.model}")
            exit(1)

        with open(args.s1, encoding="utf-8") as f:
            s1 = json.load(f)

        # Generate story
        print("Generating story from S1...")
        key_mgr = GroqKeyManager([args.groq_key]) if args.groq_key else GroqKeyManager()
        gen = StoryGenerator(key_mgr, model=args.llm_model)
        story = gen.generate(
            emotional_sequence=s1,
            setting=args.setting,
            relationship=args.relationship,
            outcome_tone=args.outcome,
        )
        print(f"Story generated ({len(story.split())} words).\n")
        print("─" * 60)
        print(story)
        print("─" * 60 + "\n")

        with open(args.out_story, "w", encoding="utf-8") as f:
            f.write(story)
        print(f"Story saved: {args.out_story}")

        # Extract S2
        print("\nExtracting emotional sequence from story...")
        model = ExtractionModel()
        model.load(args.model)
        s2_raw = model.extract(story)

        keys = ["white_confidence", "black_confidence",
                "white_anxiety", "black_anxiety",
                "white_aggression", "black_aggression"]
        s2_states = []
        for i, vec in enumerate(s2_raw):
            state = {"state_index": i}
            for k, v in zip(keys, vec):
                state[k] = round(v, 4)
            s2_states.append(state)

        with open(args.out_s2, "w") as f:
            json.dump(s2_states, f, indent=2)

        print(f"Extracted {len(s2_states)} states.")
        print(f"S2 saved: {args.out_s2}")

        # Quick DTW(S1, S2) check
        s1_vecs = [
            [s["white_confidence"], s["black_confidence"],
             s["white_anxiety"],    s["black_anxiety"],
             s["white_aggression"], s["black_aggression"]]
            for s in s1
        ]
        s2_vecs = [
            [s["white_confidence"], s["black_confidence"],
             s["white_anxiety"],    s["black_anxiety"],
             s["white_aggression"], s["black_aggression"]]
            for s in s2_states
        ]

        # Pure Python DTW for quick check (no torch needed)
        def py_dtw(a, b):
            n, m = len(a), len(b)
            INF = float("inf")
            dp = [[INF]*(m+1) for _ in range(n+1)]
            dp[0][0] = 0
            weights = EMOTION_WEIGHTS
            for i in range(1, n+1):
                for j in range(1, m+1):
                    cost = sum(w*abs(x-y) for w,x,y in zip(weights, a[i-1], b[j-1]))
                    dp[i][j] = cost + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
            return round(dp[n][m], 4)

        score = py_dtw(s1_vecs, s2_vecs)
        print(f"\nDTW(S1, S2) = {score}")
        print(f"Per-state   = {score/max(len(s1_vecs), len(s2_vecs)):.4f}")
        print("\nNext: feed s2.json into Pipeline 3 to get reconstructed_game.pgn")
        print("Then: run pipeline1 on reconstructed_game.pgn to get s3.json")
        print("Then: run evaluate.py to get DTW(S1, S3)")
