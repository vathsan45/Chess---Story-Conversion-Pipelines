"""
pipeline3.py
------------
Pipeline 3: Emotional Score Sequence → Chess Game

SEARCH problem. No weights. No training. No gradients.

KEY FIX vs previous version:
  The search is now CONTINUITY-AWARE. Legal move generation
  produces candidates — not the database. The database is used
  only to accelerate emotional scoring of those candidates.
  This guarantees every position in the output path is legally
  reachable from the previous one. No gaps. No assembly fallbacks.

TWO MODES:
----------
  MODE A — build_database()
      Read Lichess .zst PGN, score positions emotionally,
      store in ChromaDB. Run once. Takes hours.

  MODE B — search()
      Takes emotional score sequence S1/S2, finds a legally
      connected chess game matching the arc. Returns PGN.

USAGE:
------
  from pipeline3 import Pipeline3

  p3 = Pipeline3(stockfish_path="path/to/stockfish")

  # Build once
  p3.build_database("lichess_db_standard_rated_2017-03.pgn.zst", max_games=50000)

  # Search
  import json
  with open("emotional_sequence.json") as f:
      seq = json.load(f)

  pgn = p3.search(seq, beam_width=5, search_depth=2)
  p3.save_pgn(pgn, "reconstructed_game.pgn")
"""

import chess
import chess.pgn
import chess.engine
import chromadb
import json
import io
import os
import math
import time
from typing import Optional

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import STOCKFISH_PATH, DB_PATH, OUTPUT_DIR, INPUT_DIR

from collections import deque


# -----------------------------------------------------------------------------
# Emotional scoring
# Same formulas as Pipeline 1. No Stockfish needed for fast scoring.
# -----------------------------------------------------------------------------

EMOTION_WEIGHTS = [0.25, 0.25, 0.15, 0.15, 0.10, 0.10]


def _emotional_distance(v1, v2):
    return sum(w * abs(a - b) for w, a, b in zip(EMOTION_WEIGHTS, v1, v2))


def _vector_from_state(state):
    return [
        state["white_confidence"],
        state["black_confidence"],
        state["white_anxiety"],
        state["black_anxiety"],
        state["white_aggression"],
        state["black_aggression"],
    ]


def _fast_emotional_vector(board, cp):
    capped = max(-1500, min(1500, cp))
    w_conf = round(5 + 5 * (2 / (1 + math.exp(-capped / 200)) - 1), 2)
    b_conf = round(10 - w_conf, 2)

    def king_danger(color):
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

    w_dk = king_danger(chess.WHITE)
    b_dk = king_danger(chess.BLACK)
    w_anx = round(min(10.0, w_dk * 1.5 + max(0, -cp / 150)), 2)
    b_anx = round(min(10.0, b_dk * 1.5 + max(0,  cp / 150)), 2)

    bc = board.copy()
    bc.turn = chess.WHITE
    w_mob = sum(1 for _ in bc.generate_legal_moves())
    bc.turn = chess.BLACK
    b_mob = sum(1 for _ in bc.generate_legal_moves())
    total_mob = max(w_mob + b_mob, 1)
    w_aggr = round(min(10.0, (w_mob / total_mob) * 12), 2)
    b_aggr = round(min(10.0, (b_mob / total_mob) * 12), 2)

    return [w_conf, b_conf, w_anx, b_anx, w_aggr, b_aggr]


def _game_phase(move_number):
    if move_number <= 10:  return "opening"
    if move_number <= 30:  return "middlegame"
    return "endgame"


# -----------------------------------------------------------------------------
# Pipeline 3
# -----------------------------------------------------------------------------

class Pipeline3:

    def __init__(self, stockfish_path=None, db_path=None, analysis_depth=12):
        if not stockfish_path:
            stockfish_path = STOCKFISH_PATH
        if not stockfish_path or not os.path.exists(stockfish_path):
            raise FileNotFoundError(f"Stockfish not found: {stockfish_path}")
        if not db_path:
            db_path = DB_PATH

        self.stockfish_path = stockfish_path
        self.db_path = db_path
        self.analysis_depth = analysis_depth

        self.client = chromadb.PersistentClient(path=self.db_path)
        self.collection = self.client.get_or_create_collection(
            name="positions",
            metadata={"hnsw:space": "l2"},
        )
        print(f"Position database : {db_path}")
        print(f"Positions in DB   : {self.collection.count():,}\n")

    # -------------------------------------------------------------------------
    # MODE A — Database builder
    # -------------------------------------------------------------------------

    def build_database(
        self,
        pgn_zst_path,
        max_games=50000,
        positions_per_game=10,
        min_elo=1500,
        skip_openings=5,
        batch_size=500,
        resume=True,
    ):
        try:
            import zstandard as zstd
        except ImportError:
            raise ImportError("pip install zstandard")

        if not os.path.exists(pgn_zst_path):
            raise FileNotFoundError(f"Not found: {pgn_zst_path}")

        print("=" * 62)
        print("Building Position Database")
        print(f"Source  : {pgn_zst_path}")
        print(f"Target  : {max_games} games x {positions_per_game} positions")
        print(f"Min Elo : {min_elo}")
        print("=" * 62 + "\n")

        games_processed = 0
        positions_added = 0
        games_skipped = 0
        batch_ids, batch_emb, batch_meta = [], [], []
        start = time.time()

        with chess.engine.SimpleEngine.popen_uci(self.stockfish_path) as engine:
            dctx = zstd.ZstdDecompressor()
            with open(pgn_zst_path, "rb") as fh:
                stream = dctx.stream_reader(fh)
                text_stream = io.TextIOWrapper(stream, encoding="utf-8", errors="replace")

                while games_processed < max_games:
                    game = chess.pgn.read_game(text_stream)
                    if game is None:
                        print("Reached end of database.")
                        break

                    try:
                        w_elo = int(game.headers.get("WhiteElo", 0))
                        b_elo = int(game.headers.get("BlackElo", 0))
                    except (ValueError, TypeError):
                        w_elo = b_elo = 0

                    if w_elo < min_elo or b_elo < min_elo:
                        games_skipped += 1
                        continue

                    board = game.board()
                    all_positions = []
                    move_num = 0

                    for node in game.mainline():
                        board.push(node.move)
                        move_num += 1
                        if move_num <= skip_openings:
                            continue
                        if len(board.piece_map()) < 8:
                            continue
                        all_positions.append((board.copy(), move_num))

                    if not all_positions:
                        continue

                    if len(all_positions) <= positions_per_game:
                        sampled = all_positions
                    else:
                        step = len(all_positions) / positions_per_game
                        sampled = [all_positions[int(i * step)] for i in range(positions_per_game)]

                    for board_pos, mv_num in sampled:
                        fen = board_pos.fen()

                        if resume:
                            try:
                                existing = self.collection.get(ids=[fen])
                                if existing["ids"]:
                                    continue
                            except Exception:
                                pass

                        try:
                            info = engine.analyse(
                                board_pos, chess.engine.Limit(depth=self.analysis_depth)
                            )
                            cp = info["score"].white().score(mate_score=10000) or 0
                        except Exception:
                            continue

                        vector = _fast_emotional_vector(board_pos, cp)
                        batch_ids.append(fen)
                        batch_emb.append(vector)
                        batch_meta.append({
                            "fen":         fen,
                            "cp":          cp,
                            "move_number": mv_num,
                            "game_phase":  _game_phase(mv_num),
                            "w_elo":       w_elo,
                            "b_elo":       b_elo,
                            "w_conf":      vector[0],
                            "b_conf":      vector[1],
                            "w_anx":       vector[2],
                            "b_anx":       vector[3],
                            "w_aggr":      vector[4],
                            "b_aggr":      vector[5],
                        })
                        positions_added += 1

                        if len(batch_ids) >= batch_size:
                            self._flush_batch(batch_ids, batch_emb, batch_meta)
                            batch_ids, batch_emb, batch_meta = [], [], []

                    games_processed += 1

                    if games_processed % 1000 == 0:
                        elapsed = time.time() - start
                        rate = games_processed / elapsed
                        eta = (max_games - games_processed) / rate
                        print(
                            f"  Games: {games_processed:6d}/{max_games} | "
                            f"Added: {positions_added:8,} | "
                            f"Skipped: {games_skipped:6,} | "
                            f"ETA: {eta/60:.1f}m"
                        )

        if batch_ids:
            self._flush_batch(batch_ids, batch_emb, batch_meta)

        elapsed = time.time() - start
        print(f"\n{'='*62}")
        print(f"Database build complete.")
        print(f"Games processed : {games_processed:,}")
        print(f"Positions added : {positions_added:,}")
        print(f"Total in DB     : {self.collection.count():,}")
        print(f"Time elapsed    : {elapsed/60:.1f} minutes")
        print(f"{'='*62}\n")

    def _flush_batch(self, ids, embeddings, metadatas):
        seen = set()
        u_ids, u_emb, u_meta = [], [], []
        for id_, emb, meta in zip(ids, embeddings, metadatas):
            if id_ not in seen:
                seen.add(id_)
                u_ids.append(id_)
                u_emb.append(emb)
                u_meta.append(meta)
        try:
            self.collection.upsert(ids=u_ids, embeddings=u_emb, metadatas=u_meta)
        except Exception as e:
            print(f"  Warning: batch insert error — {e}")

    # -------------------------------------------------------------------------
    # MODE B — Continuity-aware beam search
    #
    # CANDIDATES come from LEGAL MOVES off the current board.
    # DATABASE used only to look up pre-computed scores (cache hit = fast).
    # Every step in the output path is legally connected. No gaps.
    # -------------------------------------------------------------------------

    def search(
        self,
        emotional_sequence,
        beam_width=5,
        search_depth=2,
        stockfish_scoring=False,
    ):
        """
        Find a chess game whose emotional arc matches emotional_sequence.

        Parameters
        ----------
        emotional_sequence  List of state dicts with 6 emotional score fields.
        beam_width          Parallel paths. Higher = better quality, slower.
        search_depth        Legal move lookahead per state transition.
                            2 = ~400 positions (recommended).
                            3 = ~8000 positions (slow).
        stockfish_scoring   Use Stockfish to score each continuation.
                            More accurate but much slower.
                            Default False: uses fast formula with cp=0.

        Returns
        -------
        PGN string of reconstructed game G2.
        All moves are legally connected — no gaps.
        """
        db_size = self.collection.count()
        if db_size == 0:
            raise RuntimeError("Database empty. Run build_database() first.")

        targets = [_vector_from_state(s) for s in emotional_sequence]
        n_states = len(targets)

        print(f"Searching {n_states} states | DB: {db_size:,} | "
              f"Beam: {beam_width} | Depth: {search_depth}")
        if stockfish_scoring:
            print("Stockfish scoring: ON (slower but more accurate)")
        else:
            print("Stockfish scoring: OFF (fast approximation)")
        print()

        # Each beam: (board_copy, flat_move_list, cumulative_cost)
        initial_board = chess.Board()
        start_vec = _fast_emotional_vector(initial_board, 0)
        start_cost = _emotional_distance(start_vec, targets[0])
        beams = [(initial_board.copy(), [], start_cost)]

        engine_ctx = None
        if stockfish_scoring:
            engine_ctx = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)

        try:
            for state_idx in range(1, n_states):
                target = targets[state_idx]
                next_beams = []

                for board, move_list, cost in beams:
                    # Generate ALL legally connected continuations
                    continuations = self._legal_continuations_with_moves(
                        board, search_depth
                    )

                    for move_seq, result_board in continuations:
                        vec = self._score_position(result_board, engine_ctx)
                        dist = _emotional_distance(vec, target)
                        next_beams.append((
                            result_board,
                            move_list + move_seq,
                            cost + dist
                        ))

                if not next_beams:
                    print(f"  Warning: no continuations at state {state_idx}, keeping previous.")
                    continue

                next_beams.sort(key=lambda x: x[2])
                beams = next_beams[:beam_width]

                if state_idx % 5 == 0 or state_idx == n_states - 1:
                    print(f"  State {state_idx:3d}/{n_states-1} | "
                          f"Best cost: {beams[0][2]:.4f} | "
                          f"Beams alive: {len(beams)}")

        finally:
            if engine_ctx:
                engine_ctx.close()

        best_board, best_moves, best_cost = beams[0]

        print(f"\nSearch complete.")
        print(f"Total moves     : {len(best_moves)}")
        print(f"Total cost      : {best_cost:.4f}")
        print(f"Per-state avg   : {best_cost / n_states:.4f}")
        print(f"Assembling PGN...")

        pgn = self._assemble_pgn_from_moves(best_moves)
        return pgn

    def _legal_continuations_with_moves(self, board, depth):
        """
        All (move_sequence, resulting_board) pairs reachable within depth moves.
        Every result is legally reachable from board. This is the guarantee.
        """
        results = []

        def recurse(b, move_seq, remaining):
            if remaining == 0:
                results.append((list(move_seq), b.copy()))
                return
            for move in b.legal_moves:
                b.push(move)
                move_seq.append(move)
                results.append((list(move_seq), b.copy()))
                if remaining > 1:
                    recurse(b, move_seq, remaining - 1)
                move_seq.pop()
                b.pop()

        recurse(board, [], depth)
        return results

    def _score_position(self, board, engine=None):
        """
        Get emotional vector for board.
        1. DB cache hit (fast)
        2. Stockfish eval (if engine provided)
        3. Fast formula with cp=0 approximation
        """
        fen = board.fen()

        try:
            result = self.collection.get(ids=[fen], include=["embeddings"])
            if result["ids"]:
                return result["embeddings"][0]
        except Exception:
            pass

        if engine:
            try:
                info = engine.analyse(board, chess.engine.Limit(depth=8))
                cp = info["score"].white().score(mate_score=10000) or 0
                return _fast_emotional_vector(board, cp)
            except Exception:
                pass

        return _fast_emotional_vector(board, 0)

    def _assemble_pgn_from_moves(self, moves):
        """
        Convert list of chess.Move objects to PGN string.
        All moves are legally connected — no gap handling needed.
        """
        game = chess.pgn.Game()
        game.headers["Event"] = "Pipeline 3 Reconstruction"
        game.headers["White"] = "Emotional Arc Search"
        game.headers["Black"] = "Emotional Arc Search"

        node = game
        board = chess.Board()

        for move in moves:
            if move in board.legal_moves:
                node = node.add_variation(move)
                board.push(move)
            else:
                print(f"  Unexpected illegal move {move} — stopping assembly.")
                break

        pgn_string = io.StringIO()
        exporter = chess.pgn.FileExporter(pgn_string)
        game.accept(exporter)
        return pgn_string.getvalue()

    # -------------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------------

    def database_stats(self):
        total = self.collection.count()
        print(f"\nPosition Database")
        print(f"{'─'*40}")
        print(f"Total positions : {total:,}")
        print(f"Storage path    : {self.db_path}")
        if total > 0:
            sample = self.collection.get(limit=min(1000, total), include=["metadatas"])
            phases = {}
            for meta in sample["metadatas"]:
                p = meta.get("game_phase", "unknown")
                phases[p] = phases.get(p, 0) + 1
            print(f"\nPhase distribution (sample of {len(sample['ids'])}):")
            for phase, count in sorted(phases.items()):
                print(f"  {phase:<12}: {count:5d}")
        print()

    def save_pgn(self, pgn_string, path=os.path.join(OUTPUT_DIR, "reconstructed_game.pgn")):
        with open(path, "w") as f:
            f.write(pgn_string)
        print(f"Saved: {path}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Pipeline 3: Emotional score sequence to chess game"
    )
    parser.add_argument("--stockfish", default=STOCKFISH_PATH)
    parser.add_argument("--db-path", default=DB_PATH)
    parser.add_argument("--mode", required=True, choices=["build", "search", "stats"])

    parser.add_argument("--pgn-zst")
    parser.add_argument("--max-games", type=int, default=50000)
    parser.add_argument("--positions-per-game", type=int, default=10)
    parser.add_argument("--min-elo", type=int, default=1500)

    parser.add_argument("--emotional-sequence", default=os.path.join(OUTPUT_DIR, "s2.json"))
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--search-depth", type=int, default=2)
    parser.add_argument("--stockfish-scoring", action="store_true")
    parser.add_argument("--out-pgn", default=os.path.join(OUTPUT_DIR, "reconstructed_game.pgn"))

    args = parser.parse_args()

    p3 = Pipeline3(stockfish_path=args.stockfish, db_path=args.db_path)

    if args.mode == "stats":
        p3.database_stats()

    elif args.mode == "build":
        if not args.pgn_zst:
            print("ERROR: --pgn-zst required")
            exit(1)
        p3.build_database(
            pgn_zst_path=args.pgn_zst,
            max_games=args.max_games,
            positions_per_game=args.positions_per_game,
            min_elo=args.min_elo,
        )

    elif args.mode == "search":
        if not args.emotional_sequence:
            print("ERROR: --emotional-sequence required")
            exit(1)
        if not os.path.exists(args.emotional_sequence):
            print(f"ERROR: File not found: {args.emotional_sequence}")
            exit(1)

        with open(args.emotional_sequence) as f:
            seq = json.load(f)

        pgn = p3.search(
            seq,
            beam_width=args.beam_width,
            search_depth=args.search_depth,
            stockfish_scoring=args.stockfish_scoring,
        )

        p3.save_pgn(pgn, args.out_pgn)
        print(f"\nDone. Now run:")
        print(f"  python pipeline1.py --stockfish ... --pgn reconstructed_game.pgn --out-emotional s3.json")
        print(f"  python evaluate.py")