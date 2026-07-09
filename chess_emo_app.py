"""
app.py — Chess Emotional Back-Translation Roundtrip
Run: python app.py
Open: http://localhost:5000
"""

import os, sys, json, uuid, threading
from flask import Flask, request, jsonify, render_template_string

# ── Path config dynamically resolved from src/utils.py ─────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from utils import (
    MODEL_PATH, DB_PATH, STOCKFISH_PATH, LLM_MODEL, GroqKeyManager, PORT
)
from pipeline1 import Pipeline1, dtw_distance
from pipeline2 import StoryGenerator, ExtractionModel
from pipeline3 import Pipeline3

app = Flask(__name__)

# ── In-memory job store ────────────────────────────────────────────────────────
jobs = {}   # job_id → dict with status + results

# ── Load models once at startup ───────────────────────────────────────────────
print("Loading Pipeline 1...")
p1 = Pipeline1(stockfish_path=STOCKFISH_PATH)

print("Loading Story Generator...")
key_mgr = GroqKeyManager()
story_gen = StoryGenerator(groq_api_key_or_manager=key_mgr, model=LLM_MODEL)

print("Loading Extraction Model...")
ext_model = ExtractionModel()
ext_model.load(MODEL_PATH)

print("Loading Pipeline 3 (ChromaDB)...")
p3 = Pipeline3(stockfish_path=STOCKFISH_PATH, db_path=DB_PATH)

print("All models loaded. Starting server...\n")


# ── Helper: build S2 state dicts from raw extraction ─────────────────────────
def build_s2_states(s2_raw):
    keys = ["white_confidence","black_confidence",
            "white_anxiety","black_anxiety",
            "white_aggression","black_aggression"]
    out = []
    for i, vec in enumerate(s2_raw):
        s = {"state_index": i}
        for k, v in zip(keys, vec):
            s[k] = round(v, 4)
        out.append(s)
    return out


def emotional_vectors(states):
    return [
        [s["white_confidence"], s["black_confidence"],
         s["white_anxiety"],    s["black_anxiety"],
         s["white_aggression"], s["black_aggression"]]
        for s in states
    ]


# ── Background worker ─────────────────────────────────────────────────────────
def run_job(job_id, pgn_text):
    job = jobs[job_id]

    try:
        # ── Phase 1: Pipeline 1 → S1 ──────────────────────────────────────────
        job["phase"] = "pipeline1"
        states_full = p1.analyse_pgn_string(pgn_text)
        s1_seq      = p1.emotional_sequence(states_full)
        s1_vecs     = p1.emotional_vectors_only(states_full)

        # ── Phase 2a: Story generation ────────────────────────────────────────
        job["phase"] = "story"
        story = story_gen.generate(
            emotional_sequence=s1_seq,
            setting="chess tournament",
            relationship="two grandmasters",
            outcome_tone="make the winner feel like one",
        )

        # ── Phase 2b: Extraction → S2 ─────────────────────────────────────────
        job["phase"] = "extraction"
        s2_raw    = ext_model.extract(story)
        s2_states = build_s2_states(s2_raw)
        s2_vecs   = emotional_vectors(s2_states)

        dtw_s1_s2 = dtw_distance(s1_vecs, s2_vecs)

        # Publish phase-1 results immediately
        job["phase1_done"] = True
        job["story"]       = story
        job["s1"]          = s1_seq
        job["s2"]          = s2_states
        job["dtw_s1_s2"]   = dtw_s1_s2
        job["n_states_s1"] = len(s1_vecs)
        job["n_states_s2"] = len(s2_vecs)

        # ── Phase 3: S2 → PGN → S3 ───────────────────────────────────────────
        job["phase"] = "pipeline3"
        pgn_g2 = p3.search(s2_states, beam_width=5, search_depth=2)

        job["phase"] = "pipeline3_eval"
        states_g2  = p1.analyse_pgn_string(pgn_g2)
        s3_seq     = p1.emotional_sequence(states_g2)
        s3_vecs    = p1.emotional_vectors_only(states_g2)

        dtw_s1_s3  = dtw_distance(s1_vecs, s3_vecs)
        dtw_s2_s3  = dtw_distance(s2_vecs, s3_vecs)

        job["phase2_done"] = True
        job["s3"]          = s3_seq
        job["pgn_g2"]      = pgn_g2
        job["dtw_s1_s3"]   = dtw_s1_s3
        job["dtw_s2_s3"]   = dtw_s2_s3
        job["n_states_s3"] = len(s3_vecs)
        job["phase"]       = "done"

    except Exception as e:
        import traceback
        job["error"] = str(e)
        job["traceback"] = traceback.format_exc()
        job["phase"] = "error"


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/submit", methods=["POST"])
def submit():
    pgn_text = request.json.get("pgn", "").strip()
    if not pgn_text:
        return jsonify({"error": "No PGN provided"}), 400
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"phase": "queued", "phase1_done": False, "phase2_done": False}
    t = threading.Thread(target=run_job, args=(job_id, pgn_text), daemon=True)
    t.start()
    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>")
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Unknown job"}), 404
    return jsonify(job)


# ── HTML/CSS/JS ───────────────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Chess → Emotion → Story → Chess</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Fira+Code:wght@400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
  --bg:         #07080b;
  --bg-gradient: radial-gradient(circle at 50% 0%, #16122c 0%, #07080b 100%);
  --panel-bg:   rgba(18, 20, 29, 0.65);
  --border:     rgba(255, 255, 255, 0.07);
  --border-hover: rgba(138, 112, 244, 0.3);
  --text:       #f1f3f7;
  --muted:      #8a90a0;
  --purple:     #8a70f4;
  --purple-glow: rgba(138, 112, 244, 0.35);
  --teal:       #2fdba2;
  --amber:      #ffb830;
  --coral:      #ff7051;
  --red:        #ff4f5e;
  --green:      #2bc275;
  --blue:       #4fa2ff;
  --radius-lg:  16px;
  --radius-md:  12px;
  --radius-sm:  8px;
  --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

body {
  font-family: 'Outfit', system-ui, sans-serif;
  background: var(--bg);
  background-image: var(--bg-gradient);
  color: var(--text);
  min-height: 100vh;
  font-size: 14px;
  line-height: 1.6;
  overflow-x: hidden;
}

header {
  padding: 20px 40px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  gap: 16px;
  background: rgba(18, 20, 29, 0.8);
  backdrop-filter: blur(12px);
  box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
}
header h1 {
  font-size: 22px;
  font-weight: 600;
  background: linear-gradient(135deg, #ffffff, var(--purple));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
header span {
  font-size: 12px;
  color: var(--muted);
  letter-spacing: 0.05em;
  text-transform: uppercase;
}

.upload-zone {
  max-width: 800px;
  margin: 40px auto;
  padding: 0 24px;
  animation: fadeIn 0.6s ease-out;
}
@keyframes fadeIn {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}

.upload-zone h2 {
  font-size: 12px;
  font-weight: 600;
  color: var(--purple);
  margin-bottom: 12px;
  letter-spacing: .08em;
  text-transform: uppercase;
}
textarea {
  width: 100%;
  height: 160px;
  background: rgba(8, 9, 12, 0.65);
  backdrop-filter: blur(8px);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  color: var(--text);
  font-family: 'Fira Code', monospace;
  font-size: 12.5px;
  padding: 18px;
  resize: vertical;
  outline: none;
  transition: var(--transition);
  box-shadow: inset 0 2px 8px rgba(0, 0, 0, 0.5);
}
textarea:focus {
  border-color: var(--purple);
  box-shadow: 0 0 0 3px var(--purple-glow), inset 0 2px 8px rgba(0, 0, 0, 0.5);
}

.btn {
  margin-top: 16px;
  padding: 12px 32px;
  background: linear-gradient(135deg, var(--purple), #634fd6);
  color: #fff;
  border: none;
  border-radius: var(--radius-md);
  font-family: 'Outfit', sans-serif;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  box-shadow: 0 4px 15px var(--purple-glow);
  transition: var(--transition);
}
.btn:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 20px rgba(138, 112, 244, 0.55);
}
.btn:active {
  transform: translateY(1px);
}
.btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
  transform: none;
  box-shadow: none;
}

#results {
  display: none;
  padding: 24px 40px;
  gap: 30px;
  max-width: 1600px;
  margin: 0 auto;
  animation: fadeIn 0.8s ease-out;
}
#results.visible { display: grid; grid-template-columns: 1.1fr 0.9fr; }

.panel {
  background: var(--panel-bg);
  backdrop-filter: blur(16px);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  box-shadow: 0 10px 40px rgba(0, 0, 0, 0.35);
  overflow: hidden;
  transition: var(--transition);
}
.panel:hover {
  border-color: var(--border-hover);
  box-shadow: 0 12px 48px rgba(0, 0, 0, 0.45);
}
.panel-header {
  padding: 16px 24px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  background: rgba(255, 255, 255, 0.01);
}
.panel-header h2 { font-size: 14px; font-weight: 600; letter-spacing: 0.02em; color: #fff; }
.panel-body { padding: 24px; }

.badge {
  padding: 3px 12px;
  border-radius: 30px;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: .04em;
  text-transform: uppercase;
}
.badge-loading { background: rgba(255,255,255,0.06); color: var(--muted); border: 1px solid var(--border); }
.badge-done    { background: rgba(43, 194, 117, 0.15); color: var(--green); border: 1px solid rgba(43, 194, 117, 0.3); }
.badge-error   { background: rgba(255, 79, 94, 0.15); color: var(--red); border: 1px solid rgba(255, 79, 94, 0.3); }

.story-text {
  font-size: 14.5px;
  line-height: 1.9;
  color: #d1d5db;
  white-space: pre-wrap;
}

.dtw-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 14px 0;
  border-bottom: 1px solid var(--border);
}
.dtw-row:last-child { border-bottom: none; }
.dtw-label { font-size: 12px; font-weight: 500; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.dtw-value { font-size: 24px; font-weight: 700; font-variant-numeric: tabular-nums; font-family: 'Fira Code', monospace; }
.dtw-sub   { font-size: 11px; color: var(--muted); margin-top: 2px; }

.chart-wrap {
  position: relative;
  height: 220px;
  margin-top: 14px;
  background: rgba(0,0,0,0.15);
  border-radius: var(--radius-sm);
  padding: 10px;
  border: 1px solid var(--border);
}

.spinner {
  display: inline-block;
  width: 12px; height: 12px;
  border: 2px solid rgba(255,255,255,0.1);
  border-top-color: var(--purple);
  border-radius: 50%;
  animation: spin .7s linear infinite;
  margin-right: 6px;
}
@keyframes spin { to { transform: rotate(360deg); } }

.phases { display: flex; flex-direction: column; gap: 12px; }
.phase-item {
  display: flex; align-items: center; gap: 14px;
  font-size: 13px; color: var(--muted);
  transition: var(--transition);
}
.phase-dot {
  width: 10px; height: 10px; border-radius: 50%;
  background: rgba(255,255,255,0.1); flex-shrink: 0;
  transition: var(--transition);
}
.phase-dot.active  {
  background: var(--amber);
  box-shadow: 0 0 12px var(--amber);
  animation: pulse 1.5s infinite alternate;
}
@keyframes pulse {
  0% { box-shadow: 0 0 4px var(--amber); }
  100% { box-shadow: 0 0 12px var(--amber); }
}
.phase-dot.done    { background: var(--green); box-shadow: 0 0 8px rgba(43,194,117,0.4); }
.phase-dot.error   { background: var(--red); box-shadow: 0 0 8px rgba(255,79,94,0.4); }

.seq-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  margin-top: 12px;
}
.seq-table th {
  color: var(--muted);
  font-weight: 600;
  padding: 8px 12px;
  text-align: right;
  border-bottom: 1px solid var(--border);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}
.seq-table th:first-child { text-align: left; }
.seq-table td {
  padding: 8px 12px;
  text-align: right;
  border-bottom: 1px solid rgba(255,255,255,0.02);
}
.seq-table td:first-child { text-align: left; color: var(--muted); font-weight: 500; }
.seq-table tr:hover td { background: rgba(255,255,255,0.03); }

.pgn-box {
  background: rgba(0, 0, 0, 0.35);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 14px;
  font-family: 'Fira Code', monospace;
  font-size: 11.5px;
  color: var(--muted);
  max-height: 180px;
  overflow-y: auto;
  word-break: break-all;
  box-shadow: inset 0 2px 8px rgba(0,0,0,0.5);
}

.section-title {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: .08em;
  color: var(--purple);
  font-weight: 600;
  margin: 20px 0 10px;
}

.error-box {
  background: rgba(255, 79, 94, 0.08);
  border: 1px solid var(--red);
  border-radius: var(--radius-md);
  padding: 16px;
  font-family: 'Fira Code', monospace;
  font-size: 12px;
  color: #ff9ca3;
  white-space: pre-wrap;
}
</style>
</head>
<body>

<header>
  <div>
    <h1>Chess ↔ Emotion ↔ Story</h1>
    <span>Emotional back-translation roundtrip</span>
  </div>
</header>

<div class="upload-zone" id="upload-zone">
  <h2>Paste your PGN</h2>
  <textarea id="pgn-input" placeholder="[Event &quot;...&quot;]&#10;[White &quot;...&quot;]&#10;...&#10;1. e4 e5 2. Nf3 ..."></textarea>
  <br>
  <button class="btn" id="run-btn" onclick="submitJob()">Run Full Roundtrip</button>
</div>

<div id="results">

  <!-- LEFT: Phase 1 results -->
  <div style="display:flex;flex-direction:column;gap:20px;">

    <!-- Story panel -->
    <div class="panel" id="story-panel">
      <div class="panel-header">
        <h2>Generated Story</h2>
        <span class="badge badge-loading" id="story-badge"><span class="spinner"></span> Generating…</span>
      </div>
      <div class="panel-body">
        <div class="story-text" id="story-text" style="color:var(--muted);font-style:italic;">Running Pipeline 1 + 2…</div>
      </div>
    </div>

    <!-- DTW scores panel -->
    <div class="panel" id="dtw-panel">
      <div class="panel-header">
        <h2>DTW Scores</h2>
        <span class="badge badge-loading" id="dtw-badge"><span class="spinner"></span> Waiting…</span>
      </div>
      <div class="panel-body">
        <div class="dtw-row">
          <div>
            <div class="dtw-label">DTW(S1, S2)</div>
            <div class="dtw-sub" id="dtw12-sub">chess→story→extracted</div>
          </div>
          <div style="text-align:right">
            <div class="dtw-value" id="dtw-s1s2" style="color:var(--muted)">—</div>
          </div>
        </div>
        <div class="dtw-row">
          <div>
            <div class="dtw-label">DTW(S1, S3)</div>
            <div class="dtw-sub" id="dtw13-sub">full roundtrip fidelity</div>
          </div>
          <div style="text-align:right">
            <div class="dtw-value" id="dtw-s1s3" style="color:var(--muted)">—</div>
          </div>
        </div>
        <div class="dtw-row">
          <div>
            <div class="dtw-label">DTW(S2, S3)</div>
            <div class="dtw-sub">story→reconstruction fidelity</div>
          </div>
          <div style="text-align:right">
            <div class="dtw-value" id="dtw-s2s3" style="color:var(--muted)">—</div>
          </div>
        </div>

        <div class="section-title" style="margin-top:20px;">Confidence arcs — S1 vs S2 vs S3</div>
        <div class="chart-wrap">
          <canvas id="conf-chart"></canvas>
        </div>
        <div class="section-title" style="margin-top:16px;">Anxiety arcs</div>
        <div class="chart-wrap">
          <canvas id="anx-chart"></canvas>
        </div>
      </div>
    </div>

  </div>

  <!-- RIGHT: Phase 2 + pipeline tracker -->
  <div style="display:flex;flex-direction:column;gap:20px;">

    <!-- Pipeline status -->
    <div class="panel">
      <div class="panel-header">
        <h2>Pipeline Status</h2>
        <span class="badge badge-loading" id="status-badge"><span class="spinner"></span> Running…</span>
      </div>
      <div class="panel-body">
        <div class="phases">
          <div class="phase-item"><div class="phase-dot" id="dot-p1"></div>Pipeline 1 — chess → S1 (Stockfish)</div>
          <div class="phase-item"><div class="phase-dot" id="dot-story"></div>Pipeline 2a — S1 → story (Groq / Llama)</div>
          <div class="phase-item"><div class="phase-dot" id="dot-extract"></div>Pipeline 2b — story → S2 (MiniLM + MLP)</div>
          <div class="phase-item"><div class="phase-dot" id="dot-p3"></div>Pipeline 3 — S2 → chess beam search</div>
          <div class="phase-item"><div class="phase-dot" id="dot-eval"></div>Evaluation — P1 on G2 → S3 → DTW(S1,S3)</div>
        </div>
      </div>
    </div>

    <!-- S1 sequence table -->
    <div class="panel">
      <div class="panel-header">
        <h2>S1 — Emotional Sequence (original game)</h2>
        <span class="badge badge-loading" id="s1-badge"><span class="spinner"></span> Waiting…</span>
      </div>
      <div class="panel-body" id="s1-body">
        <div style="color:var(--muted);font-size:12px;">Awaiting Pipeline 1…</div>
      </div>
    </div>

    <!-- S2 sequence table -->
    <div class="panel">
      <div class="panel-header">
        <h2>S2 — Extracted from Story</h2>
        <span class="badge badge-loading" id="s2-badge"><span class="spinner"></span> Waiting…</span>
      </div>
      <div class="panel-body" id="s2-body">
        <div style="color:var(--muted);font-size:12px;">Awaiting Pipeline 2…</div>
      </div>
    </div>

    <!-- S3 + G2 PGN -->
    <div class="panel">
      <div class="panel-header">
        <h2>S3 — Reconstructed Game Emotions + G2 PGN</h2>
        <span class="badge badge-loading" id="s3-badge"><span class="spinner"></span> Running Pipeline 3…</span>
      </div>
      <div class="panel-body" id="s3-body">
        <div style="color:var(--muted);font-size:12px;">Pipeline 3 (beam search) running — this takes a few minutes…</div>
      </div>
    </div>

  </div>
</div>

<script>
let jobId = null;
let pollTimer = null;
let confChart = null;
let anxChart = null;
let chartData = { s1: null, s2: null, s3: null };

function submitJob() {
  const pgn = document.getElementById('pgn-input').value.trim();
  if (!pgn) { alert('Please paste a PGN first.'); return; }

  document.getElementById('run-btn').disabled = true;
  document.getElementById('upload-zone').style.opacity = '.5';
  document.getElementById('results').classList.add('visible');

  fetch('/api/submit', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ pgn })
  })
  .then(r => r.json())
  .then(d => {
    jobId = d.job_id;
    pollTimer = setInterval(poll, 2000);
  })
  .catch(e => alert('Submit failed: ' + e));
}

const PHASE_ORDER = ['pipeline1','story','extraction','pipeline3','pipeline3_eval','done'];

function setDot(id, state) {
  const el = document.getElementById('dot-' + id);
  if (!el) return;
  el.className = 'phase-dot ' + state;
}

function updateDots(phase) {
  const map = {
    'queued':          [],
    'pipeline1':       ['p1'],
    'story':           ['p1','story'],
    'extraction':      ['p1','story','extract'],
    'pipeline3':       ['p1','story','extract','p3'],
    'pipeline3_eval':  ['p1','story','extract','p3','eval'],
    'done':            ['p1','story','extract','p3','eval'],
    'error':           [],
  };
  const allDots = ['p1','story','extract','p3','eval'];
  const active = map[phase] || [];
  allDots.forEach(d => {
    if (active.includes(d)) {
      const isDone = phase === 'done' || PHASE_ORDER.indexOf(phase) > PHASE_ORDER.indexOf(dotPhase(d));
      setDot(d, isDone ? 'done' : 'active');
    } else {
      setDot(d, '');
    }
  });
}

function dotPhase(dot) {
  return { p1:'pipeline1', story:'story', extract:'extraction', p3:'pipeline3', eval:'pipeline3_eval' }[dot] || '';
}

function setBadge(id, state, text) {
  const el = document.getElementById(id);
  if (!el) return;
  el.className = 'badge badge-' + state;
  el.innerHTML = state === 'loading'
    ? `<span class="spinner"></span> ${text}`
    : text;
}

function seqTable(seq, cap) {
  const show = seq.slice(0, cap || 999);
  let html = `<table class="seq-table">
    <thead><tr>
      <th>#</th><th>W.conf</th><th>B.conf</th><th>W.anx</th><th>B.anx</th><th>W.aggr</th><th>B.aggr</th>
    </tr></thead><tbody>`;
  show.forEach(s => {
    const idx = s.state_index !== undefined ? s.state_index : s.move_number || 0;
    const san = s.san ? `<span style="color:var(--text)">${s.san}</span>` : '';
    html += `<tr>
      <td>${idx} ${san}</td>
      <td>${fmt(s.white_confidence)}</td><td>${fmt(s.black_confidence)}</td>
      <td>${fmt(s.white_anxiety)}</td><td>${fmt(s.black_anxiety)}</td>
      <td>${fmt(s.white_aggression)}</td><td>${fmt(s.black_aggression)}</td>
    </tr>`;
  });
  if (seq.length > (cap || 999)) {
    html += `<tr><td colspan="7" style="color:var(--muted);text-align:center;">… ${seq.length - cap} more states</td></tr>`;
  }
  html += '</tbody></table>';
  return html;
}

function fmt(v) {
  if (v === undefined || v === null) return '—';
  const n = parseFloat(v);
  const col = n >= 7 ? 'var(--green)' : n <= 3 ? 'var(--coral)' : 'var(--text)';
  return `<span style="color:${col}">${n.toFixed(2)}</span>`;
}

function dtwColor(v) {
  if (v < 20) return 'var(--green)';
  if (v < 50) return 'var(--amber)';
  return 'var(--coral)';
}

function makeChartData(seq) {
  return seq.map(s => s.white_confidence);
}

function initCharts() {
  const chartOpts = (label, color) => ({
    type: 'line',
    data: { labels: [], datasets: [] },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#7a7f8e', font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: '#7a7f8e', maxTicksLimit: 12 }, grid: { color: '#2a2d35' } },
        y: { min: 0, max: 10, ticks: { color: '#7a7f8e' }, grid: { color: '#2a2d35' } }
      }
    }
  });
  const ctx1 = document.getElementById('conf-chart').getContext('2d');
  const ctx2 = document.getElementById('anx-chart').getContext('2d');
  confChart = new Chart(ctx1, chartOpts());
  anxChart  = new Chart(ctx2, chartOpts());
}

function updateCharts() {
  const { s1, s2, s3 } = chartData;
  if (!s1) return;

  const labels = s1.map((_, i) => i);
  const datasets = [];

  const buildDs = (seq, label, color) => ({
    label,
    data: seq.map(s => s.white_confidence),
    borderColor: color, backgroundColor: color + '22',
    borderWidth: 1.5, pointRadius: 0, tension: 0.3, fill: false
  });
  const buildDsAnx = (seq, label, color) => ({
    label, data: seq.map(s => s.white_anxiety),
    borderColor: color, backgroundColor: color + '22',
    borderWidth: 1.5, pointRadius: 0, tension: 0.3, fill: false
  });

  confChart.data.labels = labels;
  confChart.data.datasets = [
    buildDs(s1, 'S1 W.conf', '#9b87f5'),
    ...(s2 ? [buildDs(s2.map(x => ({white_confidence: x.white_confidence})), 'S2 W.conf', '#3ecfb2')] : []),
    ...(s3 ? [buildDs(s3, 'S3 W.conf', '#f5a623')] : []),
  ];
  confChart.update();

  anxChart.data.labels = labels;
  anxChart.data.datasets = [
    buildDsAnx(s1, 'S1 W.anx', '#9b87f5'),
    ...(s2 ? [buildDsAnx(s2.map(x => ({white_anxiety: x.white_anxiety})), 'S2 W.anx', '#3ecfb2')] : []),
    ...(s3 ? [buildDsAnx(s3, 'S3 W.anx', '#f5a623')] : []),
  ];
  anxChart.update();
}

function poll() {
  if (!jobId) return;
  fetch('/api/status/' + jobId)
    .then(r => r.json())
    .then(job => {
      const phase = job.phase || 'queued';
      updateDots(phase);

      if (phase === 'error') {
        clearInterval(pollTimer);
        setBadge('status-badge', 'error', 'Error');
        setBadge('story-badge', 'error', 'Error');
        document.getElementById('story-text').innerHTML =
          `<div class="error-box">${job.error}\n\n${job.traceback || ''}</div>`;
        return;
      }

      // Phase 1 results available
      if (job.phase1_done) {
        setBadge('story-badge', 'done', 'Done');
        setBadge('s1-badge', 'done', `${job.n_states_s1} states`);
        setBadge('s2-badge', 'done', `${job.n_states_s2} states`);
        setBadge('dtw-badge', 'loading', 'Partial');

        document.getElementById('story-text').textContent = job.story || '';

        if (!chartData.s1) {
          chartData.s1 = job.s1;
          chartData.s2 = job.s2;
          updateCharts();
        }

        // DTW S1↔S2
        const v12 = job.dtw_s1_s2;
        const el12 = document.getElementById('dtw-s1s2');
        el12.textContent = v12.toFixed(3);
        el12.style.color = dtwColor(v12);
        document.getElementById('dtw12-sub').textContent =
          `per-state: ${(v12 / Math.max(job.n_states_s1, job.n_states_s2)).toFixed(3)}`;

        // S1 table
        document.getElementById('s1-body').innerHTML = seqTable(job.s1, 30);
        // S2 table
        document.getElementById('s2-body').innerHTML = seqTable(job.s2, 30);
      }

      // Phase 2 results available
      if (job.phase2_done) {
        clearInterval(pollTimer);
        setBadge('status-badge', 'done', 'Complete');
        setBadge('dtw-badge', 'done', 'All done');
        setBadge('s3-badge', 'done', `${job.n_states_s3} states`);

        const v13 = job.dtw_s1_s3, v23 = job.dtw_s2_s3;
        const el13 = document.getElementById('dtw-s1s3');
        el13.textContent = v13.toFixed(3);
        el13.style.color = dtwColor(v13);
        document.getElementById('dtw13-sub').textContent =
          `per-state: ${(v13 / Math.max(job.n_states_s1, job.n_states_s3)).toFixed(3)}`;

        const el23 = document.getElementById('dtw-s2s3');
        el23.textContent = v23.toFixed(3);
        el23.style.color = dtwColor(v23);

        // S3 table
        let s3html = seqTable(job.s3, 30);
        s3html += `<div class="section-title" style="margin-top:16px;">Reconstructed PGN (G2)</div>
          <div class="pgn-box">${job.pgn_g2}</div>`;
        document.getElementById('s3-body').innerHTML = s3html;

        chartData.s3 = job.s3;
        updateCharts();
      }
    })
    .catch(e => console.error('Poll error:', e));
}

// Init charts on load
initCharts();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(debug=False, port=PORT, host='0.0.0.0', threaded=True)
