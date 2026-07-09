"""
pipeline1.py
------------
Pipeline 1: Chess Game → Emotional Score Sequence

Takes any chess game (PGN string, PGN file, or move list) and produces
a clean emotional score sequence — one record per game state.

This is the ground truth generator for the entire back-translation system.
Nothing here is learned. Everything is deterministic and interpretable.

OUTPUT SCHEMA (one dict per position):
---------------------------------------
  state_index       int     — position in game (0 = start)
  move_number       int     — move number (0 = start)
  san               str     — move in standard algebraic notation
  side              str     — "White" | "Black" | "-"
  fen               str     — full FEN of position after move

  # Raw chess features (Stockfish + python-chess)
  centipawn_eval    int     — engine evaluation from White's perspective
  cp_loss           float   — centipawns lost vs best move (mover's perspective)
  material_balance  float   — White material minus Black material (pawns = 1)
  white_mobility    int     — legal moves available to White
  black_mobility    int     — legal moves available to Black
  white_space_pct   float   — % of space squares controlled by White
  black_space_pct   float   — % of space squares controlled by Black
  white_king_danger int     — attacker proximity score for White king
  black_king_danger int     — attacker proximity score for Black king
  white_pawn_struct float   — pawn structure soundness [0-10]
  black_pawn_struct float   — pawn structure soundness [0-10]

  # Emotional dimensions [0-10] — hardcoded formulas, interpretable by design
  white_confidence  float   — sigmoid over CP eval from White's perspective
  black_confidence  float   — sigmoid over CP eval from Black's perspective
  white_anxiety     float   — king danger + being behind combined
  black_anxiety     float   — king danger + being behind combined
  white_aggression  float   — relative mobility (active pressure)
  black_aggression  float   — relative mobility (active pressure)

  # Derived scores
  clarity           float   — move quality [0-10], 10 = engine best
  clarity_label     str     — "Perfect" | "High" | "Medium" | "Low" | "Very Low"
  tension_level     str     — "Low" | "Medium" | "High" | "Very High" |
                              "Critical" | "Decisive" | "Terminal"
  initiative        float   — who controls the pace [0-10], 10 = White fully

  # Natural language labels (derived from emotional dimensions)
  white_emotion     str     — e.g. "Calm supremacy", "Desperate counterplay"
  black_emotion     str     — e.g. "Struggling to hold", "Complete desperation"

USAGE:
------
  from pipeline1 import Pipeline1

  # From PGN file
  p1 = Pipeline1(stockfish_path="path/to/stockfish")
  states = p1.analyse_pgn_file("game.pgn")

  # From PGN string
  states = p1.analyse_pgn_string(pgn_text)

  # From move list (SAN strings)
  states = p1.analyse_moves(["e4", "e5", "Nf3", ...])

  # Save to JSON
  p1.save_json(states, "analysis_results.json")

  # Get just the emotional sequence (for DTW loss computation)
  emotional_sequence = p1.emotional_sequence(states)
  # Returns list of dicts with only the 6 emotional dimensions + tension + labels
"""

import chess
import chess.pgn
import chess.engine
import json
import math
import os
import sys
import io
from typing import Optional

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import STOCKFISH_PATH, INPUT_DIR, OUTPUT_DIR



# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

# Space control squares — centre + extended centre
SPACE_SQUARES = [
    chess.D4, chess.D5, chess.E4, chess.E5,
    chess.C4, chess.C5, chess.F4, chess.F5,
]

DEFAULT_DEPTH = 16


# ─────────────────────────────────────────────────────────────────────────────
# Raw chess feature extractors
# These are pure functions of the board state — no learning, no parameters
# ─────────────────────────────────────────────────────────────────────────────

def _material_balance(board: chess.Board) -> float:
    """White material minus Black material. Pawns = 1."""
    score = 0
    for piece_type, value in PIECE_VALUES.items():
        score += len(board.pieces(piece_type, chess.WHITE)) * value
        score -= len(board.pieces(piece_type, chess.BLACK)) * value
    return round(score, 2)


def _mobility(board: chess.Board) -> tuple[int, int]:
    """Legal moves available to each side regardless of whose turn it is."""
    bc = board.copy()
    bc.turn = chess.WHITE
    w = sum(1 for _ in bc.generate_legal_moves())
    bc.turn = chess.BLACK
    b = sum(1 for _ in bc.generate_legal_moves())
    return w, b


def _space_control(board: chess.Board) -> tuple[float, float]:
    """Percentage of space squares controlled by each side."""
    w_adv = sum(
        1 for sq in board.pieces(chess.PAWN, chess.WHITE)
        if chess.square_rank(sq) >= 4
    )
    b_adv = sum(
        1 for sq in board.pieces(chess.PAWN, chess.BLACK)
        if chess.square_rank(sq) <= 3
    )
    w_ctr = sum(1 for sq in SPACE_SQUARES if board.is_attacked_by(chess.WHITE, sq))
    b_ctr = sum(1 for sq in SPACE_SQUARES if board.is_attacked_by(chess.BLACK, sq))
    w_raw = w_adv * 2 + w_ctr
    b_raw = b_adv * 2 + b_ctr
    total = max(w_raw + b_raw, 1)
    return round(w_raw / total * 100, 1), round(b_raw / total * 100, 1)


def _king_danger(board: chess.Board, color: chess.Color) -> int:
    """
    Attacker proximity score for the king of the given color.
    Counts how many squares adjacent to the king are attacked by the opponent,
    plus a bonus if the king square itself is attacked.
    """
    king_sq = board.king(color)
    if king_sq is None:
        return 0
    opp = not color
    danger = sum(
        1 for sq in chess.SquareSet(chess.BB_KING_ATTACKS[king_sq])
        if board.is_attacked_by(opp, sq)
    )
    if board.is_attacked_by(opp, king_sq):
        danger += 3
    return danger


def _pawn_structure_score(board: chess.Board, color: chess.Color) -> float:
    """
    Pawn structure soundness [0-10].
    Penalises doubled and isolated pawns.
    10 = perfect structure, lower = more weaknesses.
    """
    pawns = board.pieces(chess.PAWN, color)
    files = [chess.square_file(sq) for sq in pawns]
    doubled = sum(files.count(f) - 1 for f in set(files) if files.count(f) > 1)
    isolated = sum(
        1 for f in set(files)
        if (f - 1) not in files and (f + 1) not in files
    )
    return round(max(0.0, 10.0 - doubled * 1.5 - isolated * 1.0), 2)


# ─────────────────────────────────────────────────────────────────────────────
# Emotional dimension transformations
# These are the hardcoded formulas — interpretable by design.
# Layer 2 of the pipeline. Never made learnable.
# ─────────────────────────────────────────────────────────────────────────────

def _cp_to_confidence(cp: Optional[int]) -> float:
    """
    Sigmoid transformation of centipawn score → confidence [0-10].

    Interpretation: the degree to which a side believes it controls the outcome.
    - 10.0 = completely winning (cp >> 0 from that side's perspective)
    - 5.0  = equal position
    - 0.0  = completely losing

    Formula: 5 + 5 * tanh(cp / 400)
    The 400 divisor makes the curve sensitive in the -600 to +600 cp range
    which covers most practical positions. Mate scores are capped.
    """
    if cp is None:
        return 5.0
    capped = max(-1500, min(1500, cp))
    return round(5 + 5 * (2 / (1 + math.exp(-capped / 200)) - 1), 2)


def _compute_anxiety(king_danger: int, cp_behind: float) -> float:
    """
    Anxiety [0-10] = king exposure + degree of being behind.

    Interpretation: the degree to which a side is operating under
    unresolvable immediate threat.
    - High king danger + losing position = maximum anxiety
    - Safe king + winning = near zero anxiety

    cp_behind should be positive when the side IS behind (losing cp value).
    """
    return round(min(10.0, king_danger * 1.5 + max(0, cp_behind / 150)), 2)


def _compute_aggression(own_mobility: int, total_mobility: int) -> float:
    """
    Aggression [0-10] = relative mobility (active pressure applied).

    Interpretation: the intensity of pressure being exerted regardless
    of whether the position is winning or losing.
    - A side with 80% of legal moves is highly aggressive
    - Equal mobility = 6.0 (slight bias toward action)

    Formula: (own / total) * 12, capped at 10
    """
    if total_mobility == 0:
        return 5.0
    return round(min(10.0, (own_mobility / total_mobility) * 12), 2)


def _cp_loss_to_clarity(cp_loss: Optional[float]) -> float:
    """
    Move quality [0-10]. 10 = engine best move played.
    Decays linearly with centipawn loss, floor at 0.
    """
    if cp_loss is None:
        return 5.0
    return round(max(0.0, 10.0 - max(0, cp_loss) / 30.0), 2)


def _clarity_label(cp_loss: Optional[float]) -> str:
    if cp_loss is None:  return "Unknown"
    if cp_loss <= 5:     return "Perfect"
    if cp_loss <= 20:    return "High"
    if cp_loss <= 50:    return "Medium"
    if cp_loss <= 120:   return "Low"
    return "Very Low"


def _tension_label(w_danger: int, b_danger: int, cp_abs: float) -> str:
    """
    Game tension derived from king danger and evaluation magnitude.
    Represents the stakes of the current position — how much is on the line.
    """
    total = w_danger + b_danger
    if cp_abs > 500:                 return "Terminal"
    if cp_abs > 300 or total >= 10:  return "Decisive"
    if cp_abs > 150 or total >= 7:   return "Critical"
    if cp_abs > 80  or total >= 5:   return "Very High"
    if cp_abs > 40  or total >= 3:   return "High"
    if cp_abs > 15  or total >= 1:   return "Medium"
    return "Low"


def _emotion_label(confidence: float, anxiety: float, aggression: float) -> str:
    """
    Natural language emotional state derived from the three dimensions.
    These labels are the human-readable summary of the emotional vector.
    Used by the LLM for story generation context.
    """
    if confidence >= 8.5:
        return "Crushing dominance" if aggression >= 7 else "Calm supremacy"
    if confidence >= 7.0:
        if aggression >= 7:  return "Relentless pressure"
        if anxiety <= 2:     return "Confident control"
        return "Focused tension"
    if confidence >= 5.5:
        if anxiety >= 6:     return "Nervous resistance"
        if aggression >= 6:  return "Desperate counterplay"
        return "Uneasy balance"
    if confidence >= 4.0:
        if anxiety >= 7:     return "Fear and doubt"
        return "Struggling to hold"
    if confidence >= 2.5:
        if anxiety >= 8:     return "Panic setting in"
        return "Positional collapse"
    if anxiety >= 9:         return "Complete desperation"
    return "Resignation"


# ─────────────────────────────────────────────────────────────────────────────
# Position record builder
# Assembles all raw features + emotional dimensions into one state dict
# ─────────────────────────────────────────────────────────────────────────────

def _build_state(
    board: chess.Board,
    cp_after: int,
    cp_loss: float,
    state_index: int,
    move_number: int,
    san: str,
    side_str: str,
) -> dict:
    """Build a complete state record for one position."""

    w_mob, b_mob = _mobility(board)
    w_sp, b_sp = _space_control(board)
    w_dk = _king_danger(board, chess.WHITE)
    b_dk = _king_danger(board, chess.BLACK)
    mat = _material_balance(board)
    w_pawn = _pawn_structure_score(board, chess.WHITE)
    b_pawn = _pawn_structure_score(board, chess.BLACK)

    # Emotional dimensions
    w_conf = _cp_to_confidence(cp_after)
    b_conf = _cp_to_confidence(-cp_after)

    # Anxiety: king danger + penalty for being behind
    # cp_after > 0 means White is ahead, so Black is behind (positive cp_behind for Black)
    w_anx = _compute_anxiety(w_dk, max(0, -cp_after))   # White anxious if cp_after negative
    b_anx = _compute_anxiety(b_dk, max(0,  cp_after))   # Black anxious if cp_after positive

    total_mob = max(w_mob + b_mob, 1)
    w_aggr = _compute_aggression(w_mob, total_mob)
    b_aggr = _compute_aggression(b_mob, total_mob)

    clarity_val = _cp_loss_to_clarity(cp_loss)
    initiative = round(min(10.0, max(0.0, 5 + cp_after / 100)), 2)
    tension = _tension_label(w_dk, b_dk, abs(cp_after))

    return {
        # Identity
        "state_index":        state_index,
        "move_number":        move_number,
        "san":                san,
        "side":               side_str,
        "fen":                board.fen(),

        # Raw chess features
        "centipawn_eval":     cp_after,
        "cp_loss":            round(cp_loss, 1),
        "material_balance":   mat,
        "white_mobility":     w_mob,
        "black_mobility":     b_mob,
        "white_space_pct":    w_sp,
        "black_space_pct":    b_sp,
        "white_king_danger":  w_dk,
        "black_king_danger":  b_dk,
        "white_pawn_struct":  w_pawn,
        "black_pawn_struct":  b_pawn,

        # Emotional dimensions [0-10]
        "white_confidence":   w_conf,
        "black_confidence":   b_conf,
        "white_anxiety":      w_anx,
        "black_anxiety":      b_anx,
        "white_aggression":   w_aggr,
        "black_aggression":   b_aggr,

        # Derived scores
        "clarity":            round(clarity_val, 2),
        "clarity_label":      _clarity_label(cp_loss),
        "tension_level":      tension,
        "initiative":         initiative,

        # Natural language labels
        "white_emotion":      _emotion_label(w_conf, w_anx, w_aggr),
        "black_emotion":      _emotion_label(b_conf, b_anx, b_aggr),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline 1 — main class
# ─────────────────────────────────────────────────────────────────────────────

class Pipeline1:
    """
    Chess game → emotional score sequence.

    All analysis is deterministic. No weights. No training.
    This class is the ground truth generator for the back-translation system.
    """

    def __init__(self, stockfish_path: Optional[str] = None, depth: int = DEFAULT_DEPTH):
        if not stockfish_path:
            stockfish_path = STOCKFISH_PATH
        if not stockfish_path or not os.path.exists(stockfish_path):
            raise FileNotFoundError(
                f"Stockfish not found at: {stockfish_path}\n"
                "Please configure STOCKFISH_PATH in your .env file or download it from https://stockfishchess.org/download/"
            )
        self.stockfish_path = stockfish_path
        self.depth = depth

    # ── Internal Stockfish helpers ────────────────────────────────────────────

    def _eval_position(self, engine, board: chess.Board) -> int:
        """Get centipawn evaluation from White's perspective."""
        info = engine.analyse(board, chess.engine.Limit(depth=self.depth))
        return info["score"].white().score(mate_score=10000) or 0

    def _cp_loss(
        self,
        engine,
        board: chess.Board,
        move: chess.Move,
        side: chess.Color,
    ) -> float:
        """
        Compute centipawn loss for playing `move` vs engine best move.
        Returns loss from the perspective of the side that moved.
        """
        # Best move eval before playing
        info_list = engine.analyse(
            board, chess.engine.Limit(depth=self.depth), multipv=1
        )
        info_before = info_list[0] if isinstance(info_list, list) else info_list
        best_move = info_before.get("pv", [None])[0]

        if best_move and best_move in board.legal_moves:
            board_best = board.copy()
            board_best.push(best_move)
            cp_best = self._eval_position(engine, board_best)
        else:
            return 0.0

        # Play actual move and get eval
        board_actual = board.copy()
        board_actual.push(move)
        cp_actual = self._eval_position(engine, board_actual)

        # Loss from mover's perspective
        if side == chess.WHITE:
            return max(0.0, cp_best - cp_actual)
        else:
            return max(0.0, cp_actual - cp_best)

    # ── Core analyser ─────────────────────────────────────────────────────────

    def _analyse_board_sequence(
        self, board_sequence: list[tuple[chess.Board, chess.Move, str, str]]
    ) -> list[dict]:
        """
        Internal method. Takes a prepared sequence of (board_after_move, move, san, side_str)
        and runs Stockfish analysis over all positions.

        board_sequence[0] should be the starting position with move=None.
        """
        results = []

        with chess.engine.SimpleEngine.popen_uci(self.stockfish_path) as engine:
            print(f"Stockfish connected. Analysing {len(board_sequence)} positions...\n")

            for idx, (board, move, san, side_str) in enumerate(board_sequence):

                if idx == 0:
                    # Starting position
                    cp = self._eval_position(engine, board)
                    state = _build_state(board, cp, 0.0, 0, 0, "Start", "-")
                    state["white_emotion"] = "Calm readiness"
                    state["black_emotion"] = "Calm readiness"
                    state["clarity_label"] = "Perfect"
                    results.append(state)
                    print(f"  State {idx:3d}: {'Start':8s} | "
                          f"eval {cp:+6d}cp | "
                          f"W_conf {state['white_confidence']:.2f}  "
                          f"B_conf {state['black_confidence']:.2f}  "
                          f"tension {state['tension_level']}")
                    continue

                # Determine side that moved
                side = chess.WHITE if side_str == "White" else chess.BLACK

                # Get cp loss
                # We need the board BEFORE the move — reconstruct from sequence
                board_before = board_sequence[idx - 1][0]
                loss = self._cp_loss(engine, board_before, move, side)

                # Eval after move
                cp_after = self._eval_position(engine, board)

                move_number = (idx + 1) // 2 if side == chess.WHITE else idx // 2 + 1
                state = _build_state(
                    board, cp_after, loss, idx, move_number, san, side_str
                )
                results.append(state)

                print(f"  State {idx:3d}: {san:8s} | "
                      f"eval {cp_after:+6d}cp | "
                      f"cp_loss {loss:5.0f} | "
                      f"W_conf {state['white_confidence']:.2f}  "
                      f"B_conf {state['black_confidence']:.2f}  "
                      f"tension {state['tension_level']}")

        return results

    # ── Public interface ──────────────────────────────────────────────────────

    def analyse_pgn_file(self, pgn_path: str) -> list[dict]:
        """
        Analyse a chess game from a PGN file.
        Reads the first game found in the file.
        """
        if not os.path.exists(pgn_path):
            raise FileNotFoundError(f"PGN file not found: {pgn_path}")

        with open(pgn_path) as f:
            game = chess.pgn.read_game(f)

        if game is None:
            raise ValueError(f"No valid game found in: {pgn_path}")

        return self._analyse_game_object(game)

    def analyse_pgn_string(self, pgn_text: str) -> list[dict]:
        """
        Analyse a chess game from a PGN string.
        """
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None:
            raise ValueError("No valid game found in PGN string.")
        return self._analyse_game_object(game)

    def analyse_moves(self, san_moves: list[str]) -> list[dict]:
        """
        Analyse a chess game from a list of SAN move strings.
        Example: ["e4", "e5", "Nf3", "Nc6", ...]
        """
        board = chess.Board()
        sequence = [(board.copy(), None, "Start", "-")]

        for san in san_moves:
            try:
                move = board.parse_san(san)
            except Exception as e:
                raise ValueError(
                    f"Cannot parse move '{san}' at position:\n{board.fen()}\n{e}"
                )
            side_str = "White" if board.turn == chess.WHITE else "Black"
            board.push(move)
            sequence.append((board.copy(), move, san, side_str))

        return self._analyse_board_sequence(sequence)

    def _analyse_game_object(self, game: chess.pgn.Game) -> list[dict]:
        """Internal: analyse a python-chess Game object."""
        board = game.board()
        sequence = [(board.copy(), None, "Start", "-")]

        for node in game.mainline():
            move = node.move
            side_str = "White" if board.turn == chess.WHITE else "Black"
            san = board.san(move)
            board.push(move)
            sequence.append((board.copy(), move, san, side_str))

        return self._analyse_board_sequence(sequence)

    # ── Output methods ────────────────────────────────────────────────────────

    def save_json(self, states: list[dict], path: str = "analysis_results.json"):
        """Save full state sequence to JSON."""
        with open(path, "w") as f:
            json.dump(states, f, indent=2)
        print(f"\nSaved {len(states)} states to {path}")

    def emotional_sequence(self, states: list[dict]) -> list[dict]:
        """
        Extract just the emotional score sequence from full states.
        This is the S1 output — what gets fed into the LLM pipeline
        and used for DTW loss computation.

        Returns a lean list of dicts with only:
        - state_index, move_number, san, side
        - white_confidence, black_confidence
        - white_anxiety, black_anxiety
        - white_aggression, black_aggression
        - tension_level
        - white_emotion, black_emotion
        """
        keys = [
            "state_index", "move_number", "san", "side",
            "white_confidence", "black_confidence",
            "white_anxiety", "black_anxiety",
            "white_aggression", "black_aggression",
            "tension_level",
            "white_emotion", "black_emotion",
        ]
        return [{k: s[k] for k in keys} for s in states]

    def emotional_vectors_only(self, states: list[dict]) -> list[list[float]]:
        """
        Extract emotional scores as raw float vectors.
        Shape: [N_states x 6]
        Order: [W_conf, B_conf, W_anx, B_anx, W_aggr, B_aggr]

        This is the format used directly for DTW computation.
        """
        return [
            [
                s["white_confidence"],
                s["black_confidence"],
                s["white_anxiety"],
                s["black_anxiety"],
                s["white_aggression"],
                s["black_aggression"],
            ]
            for s in states
        ]

    def save_emotional_sequence(
        self, states: list[dict], path: str = "emotional_sequence.json"
    ):
        """Save only the emotional sequence to JSON. Lean output for pipeline use."""
        seq = self.emotional_sequence(states)
        with open(path, "w") as f:
            json.dump(seq, f, indent=2)
        print(f"Saved emotional sequence ({len(seq)} states) to {path}")


# ─────────────────────────────────────────────────────────────────────────────
# DTW utility
# Included here so Pipeline 1 is self-contained for evaluation purposes.
# Used to compute DTW(S1, S3) in full system evaluation.
# ─────────────────────────────────────────────────────────────────────────────

def dtw_distance(
    seq1: list[list[float]],
    seq2: list[list[float]],
    weights: Optional[list[float]] = None,
) -> float:
    """
    Dynamic Time Warping distance between two emotional score sequences.

    Each element of seq1/seq2 is a 6-dimensional vector:
    [W_conf, B_conf, W_anx, B_anx, W_aggr, B_aggr]

    weights: optional per-dimension weights (default: [0.25, 0.25, 0.15, 0.15, 0.10, 0.10])
    Confidence weighted highest — it is the dominant signal for position character.

    Returns: DTW distance (lower = more similar arcs)
    """
    if weights is None:
        weights = [0.25, 0.25, 0.15, 0.15, 0.10, 0.10]

    n, m = len(seq1), len(seq2)
    INF = float("inf")

    # DTW matrix
    dtw = [[INF] * (m + 1) for _ in range(n + 1)]
    dtw[0][0] = 0.0

    def point_dist(a, b):
        return sum(w * abs(x - y) for w, x, y in zip(weights, a, b))

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = point_dist(seq1[i - 1], seq2[j - 1])
            dtw[i][j] = cost + min(
                dtw[i - 1][j],      # insertion
                dtw[i][j - 1],      # deletion
                dtw[i - 1][j - 1],  # match
            )

    return round(dtw[n][m], 4)


# ─────────────────────────────────────────────────────────────────────────────
# CLI — run directly to analyse a game
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Pipeline 1: Chess game → emotional score sequence"
    )
    parser.add_argument(
        "--stockfish", default=STOCKFISH_PATH,
        help="Path to Stockfish executable (defaults to .env value)"
    )
    parser.add_argument(
        "--pgn", default=None,
        help="Path to PGN file (analyses first game)"
    )
    parser.add_argument(
        "--depth", type=int, default=DEFAULT_DEPTH,
        help=f"Stockfish analysis depth (default: {DEFAULT_DEPTH})"
    )
    parser.add_argument(
        "--out-full", default=os.path.join(INPUT_DIR, "analysis_results.json"),
        help="Output path for full state JSON"
    )
    parser.add_argument(
        "--out-emotional", default=os.path.join(INPUT_DIR, "emotional_sequence.json"),
        help="Output path for lean emotional sequence JSON"
    )
    args = parser.parse_args()

    print("=" * 62)
    print("Pipeline 1 — Chess Game → Emotional Score Sequence")
    print("=" * 62 + "\n")

    p1 = Pipeline1(stockfish_path=args.stockfish, depth=args.depth)

    if args.pgn:
        print(f"Analysing PGN: {args.pgn}\n")
        states = p1.analyse_pgn_file(args.pgn)
    else:
        # Default: Deep Blue vs Kasparov Game 6, 1997
        print("No PGN provided. Running default: Deep Blue vs Kasparov, Game 6 (1997)\n")
        DEFAULT_MOVES = [
            "e4","d6","d4","Nf6","Nc3","g6","Be3","Bg7",
            "Qd2","c6","f3","b5","Nge2","Nbd7","Bh6","Bxh6",
            "Qxh6","Bb7","a3","e5","O-O-O","Qe7","Kb1","a6",
            "Nc1","O-O-O","Nb3","exd4","Rxd4","c5","Rd1","Nb6",
            "g3","Kb8","Na5","Ba8","Bh3","d5","Qf4+","Ka7",
            "Rhe1","d4","Nd5","Nbxd5","exd5","Qd6","Rxd4","cxd4",
            "Re7+","Kb6","Qxd4+","Kxa5","b4+","Ka4","Qc3","Qxd5",
            "Ra7","Bb7","Rxb7","Qc4","Qxf6","Kxa3","Qxa6+","Kxb4",
            "c3+","Kxc3","Qa1+","Kd2","Qb2+","Kd3","Bf1+","Ke3",
            "Re7+","Kxf3","Qg2+","Kg4","h3+","Kg5","Re5+","f5",
            "h4+","Kh6","Qd2+","Kg7","Re7+","Kf6","Qg5#",
        ]
        states = p1.analyse_moves(DEFAULT_MOVES)

    # Save outputs
    p1.save_json(states, args.out_full)
    p1.save_emotional_sequence(states, args.out_emotional)

    # Print summary
    seq = p1.emotional_sequence(states)
    vectors = p1.emotional_vectors_only(states)

    print(f"\n{'─'*62}")
    print(f"Total states analysed : {len(states)}")
    print(f"Full output saved to  : {args.out_full}")
    print(f"Emotional seq saved to: {args.out_emotional}")
    print(f"{'─'*62}")
    print(f"\nEmotional sequence preview (first 5 states):")
    print(f"{'State':>6}  {'W_conf':>7}  {'B_conf':>7}  {'W_anx':>6}  {'B_anx':>6}  {'W_aggr':>7}  {'B_aggr':>7}  {'Tension':<12}  White Emotion → Black Emotion")
    print("─" * 110)
    for s in seq[:5]:
        print(
            f"{s['state_index']:>6}  "
            f"{s['white_confidence']:>7.2f}  "
            f"{s['black_confidence']:>7.2f}  "
            f"{s['white_anxiety']:>6.2f}  "
            f"{s['black_anxiety']:>6.2f}  "
            f"{s['white_aggression']:>7.2f}  "
            f"{s['black_aggression']:>7.2f}  "
            f"{s['tension_level']:<12}  "
            f"{s['white_emotion']} → {s['black_emotion']}"
        )
    print("\nDone. Feed emotional_sequence.json into Pipeline 2.")
