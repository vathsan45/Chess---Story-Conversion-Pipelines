# Chess Emotional Back-Translation Roundtrip

An experimental pipeline that translates chess games into emotional narrative arcs, converts those arcs into human-written narrative fiction, extracts the emotional arc back from the text, and searches for a legally connected chess game matching the extracted emotions.

This project implements a complete back-translation and evaluation cycle:

```
[ Chess Game (G1) ]
       │
       ▼  (Pipeline 1: Deterministic evaluation & heuristics)
[ Emotional Sequence (S1) ]
       │
       ▼  (Pipeline 2a: LLM Translation via Llama 3.3)
[ Narrative Story ]
       │
       ▼  (Pipeline 2b: PyTorch MLP extraction head)
[ Extracted Sequence (S2) ]
       │
       ▼  (Pipeline 3: Vector DB + Beam search over legal moves)
[ Reconstructed Game (G2) ]
       │
       ▼  (Pipeline 1: Evaluation)
[ Reconstructed Arc (S3) ]
       │
       ▼  (Evaluate: Dynamic Time Warping alignment)
[ Round-trip Fidelity: DTW(S1, S3) ]
```

---

##  Key Features

* **Pipeline 1 (Chess $\rightarrow$ Emotions)**: Extracts engine evaluations (using Stockfish) and game states to produce a deterministic 6-dimensional emotional sequence (Confidence, Anxiety, and Aggression for both White and Black) along with tension indexes.
* **Pipeline 2 (Emotions $\leftrightarrow$ Story)**: Translates vectors into descriptive prompts for Llama 3.3. Uses a frozen Sentence Transformer (`all-MiniLM-L6-v2`) and a trainable PyTorch MLP head to extract emotional trajectories from the written sentences. Handles **Groq rate limits dynamically** using key-rotation.
* **Pipeline 3 (Emotions $\rightarrow$ Chess)**: Performs continuity-aware search using legal moves on the board. Employs ChromaDB as a vector cache of scored positions to quickly assemble a legally playable game ($G_2$) matching the target emotional arc.
* **Evaluation Framework**: Utilizes Dynamic Time Warping (DTW) to calculate alignment cost between the original game ($G_1$) and the reconstructed game ($G_2$), measuring how well the emotional tension survived the translation.
* **Interactive Dashboard**: A Flask-based web application with Chart.js visualization to run and display the full roundtrip pipeline in real-time.

---

##  Repository Structure

* `chess_emo_app.py`: Flask dashboard hosting the UI locally.
* `src/`: Core Python modules and implementation scripts.
  * `utils.py`: Dynamics settings, folders, and key rotation (`GroqKeyManager`).
  * `pipeline1.py`: Deterministic chess feature extractor (Stockfish + heuristics) and DTW calculation engine.
  * `pipeline2.py`: Story generator (Groq API wrapper) and the PyTorch extraction model (MLP + dataset loaders).
  * `pipeline3.py`: ChromaDB-accelerated beam search generator for legal game reconstruction.
  * `evaluate.py`: Standalone evaluation script showing a per-dimension breakdown of the roundtrip discrepancy.
  * `retrain.py`: Training wrappers with exponential backoff for LLM rate limits and resume support.
* `models/`: Trained model checkpoints (`extraction_model.pt`, `extraction_model_v2.pt`).
* `db/`: ChromaDB persistent caching database (`position_db`).
* `data/`: Inputs and outputs.
  * `input/`: Source JSON and PGN databases (e.g. `analysis_results.json`, `emotional_sequence.json`).
  * `output/`: Reconstructed PGN, s2/s3 emotional curves, and story files.
  * `training_data/` / `retrain_data/`: Generated training pairs for Pipeline 2.
* `logs/`: CSV and log files for training runs.
* `research/`: Sandbox files and deprecated backups.
* `requirements.txt`: Python package requirements.
* `.env.example`: Sane defaults for local configuration.

---

##  Installation & Setup

### **1. Prerequisites**
* Python 3.9+
* PyTorch (CPU or CUDA enabled)
* Stockfish engine binary (download the version suitable for your CPU from [stockfishchess.org](https://stockfishchess.org/download/)).

### **2. Dependencies & Environment**
Install the required packages using `pip`:
```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:
```bash
cp .env.example .env
```
Open `.env` and fill in:
* `STOCKFISH_PATH`: Absolute path to your Stockfish executable.
* `GROQ_API_KEYS`: A comma-separated list of Groq API keys. (Pipeline 2 will automatically rotate keys to bypass rate limits).

---

##  CLI Usage Guide

All CLI commands are designed to run from the root directory.

### **Step 1: Build the Vector Database**
To accelerate game reconstruction, parse and index a large dataset of games (e.g., Lichess `.zst` PGN archive) into ChromaDB:
```bash
python src/pipeline3.py --mode build --pgn-zst "data/input/lichess_db_standard_rated.pgn.zst" --max-games 50000
```

### **Step 2: Generate Training Data**
Export emotional sequences from your games and call Llama 3.3 to build corresponding stories for your dataset:
```bash
python src/pipeline2.py --mode generate --sequences-json "data/input/analysis_results.json" --n-stories 500 --out-dir "data/training_data"
```

### **Step 3: Train the Extraction Model**
Train the MLP head on top of the sentence encoder using DTW Loss:
```bash
python src/pipeline2.py --mode train --training-dir "data/training_data" --epochs 20 --out-model "models/extraction_model.pt"
```

### **Step 4: Run a Full Manual Pipeline**
Generate a story and extract the emotional vectors end-to-end:
```bash
python src/pipeline2.py --mode full --model "models/extraction_model.pt" --s1 "data/input/emotional_sequence.json" --setting "chess tournament" --relationship "two grandmasters" --out-story "data/output/story.txt" --out-s2 "data/output/s2.json"
```

Then, reconstruct the game using beam search:
```bash
python src/pipeline3.py --mode search --emotional-sequence "data/output/s2.json" --beam-width 5 --search-depth 2 --out-pgn "data/output/reconstructed_game.pgn"
```

Extract the reconstructed emotional vectors:
```bash
python src/pipeline1.py --pgn "data/output/reconstructed_game.pgn" --out-emotional "data/output/s3.json"
```

Evaluate the round-trip distance:
```bash
python src/evaluate.py
```

---

##  Web Dashboard

Run the local web-app to interact with a graphical UI:
```bash
python chess_emo_app.py
```
Open `http://localhost:5001` in your browser. Paste a PGN, and track:
1. The generated narrative text.
2. S1, S2, and S3 emotional tables.
3. Chart.js visual overlays of the Confidence and Anxiety curves.

---

##  Formulation details

### **Emotional Heuristics**
* **Confidence ($[0,10]$)**:
  $$C_w = 5 + 5 \times \tanh\left(\frac{\text{evaluation}_{cp}}{400}\right)$$
  $$C_b = 10 - C_w$$
* **Anxiety ($[0,10]$)**:
  $$A = \min\left(10, \text{KingDanger} \times 1.5 + \max\left(0, \frac{\text{deficit}_{cp}}{150}\right)\right)$$
* **Aggression ($[0,10]$)**:
  $$\text{Aggr} = \min\left(10, \frac{\text{OwnMobility}}{\text{OwnMobility} + \text{OpponentMobility}} \times 12\right)$$

---

##  License

This project is licensed under the MIT License - see the LICENSE file for details.
