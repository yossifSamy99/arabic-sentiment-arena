"""
Arabic Sentiment Arena — Gradio App (v4)
تحسينات على الكود الشغّال:
  1. Radio بدل Checkbox (وضوح بصري)
  2. Latency chart: linear scale + اسم النموذج على البار
  3. Scatter: نقاط أكبر + tooltip كامل
  4. UX: زرار اختبار منفصل في Tab 3 + تشغيل على CPU بلا حدود يومية
"""

import os
import json
import tempfile
from functools import lru_cache

import pandas as pd
import plotly.graph_objects as go
import gradio as gr
import torch
import spaces
from transformers import AutoTokenizer, AutoModel

from core.config import (
    REPO_ID,
    BASE_CAMELBERT_MODEL,
    MODEL_OPTIONS,
    MAX_BATCH_PREDICT_ROWS,
    TRAINER_MIN_ROWS,
    TRAINER_MAX_ROWS,
)
from core.wrappers import TfidfWrapper, FastTextWrapper, BiLstmWrapper, CamelBertWrapper
from core.live_trainer import GuardrailError, train_dual_custom_models, predict_custom_tweet

_HERE = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_FILE_PATH = os.path.join(_HERE, "artifacts", "benchmark_results.json")

# ══════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@700;800&family=IBM+Plex+Sans+Arabic:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    --bg:      #101820;
    --surface: rgba(255,255,255,.035);
    --surface2:rgba(255,255,255,.06);
    --border:  rgba(192,210,221,.13);
    --accent:  #4dd4bf;
    --pos:     #34d399;
    --neg:     #ff6b6b;
    --neu:     #4dd4bf;
    --gold:    #ffbd69;
    --tp:      #e8edf2;
    --tm:      #9aa8b5;
}

*, *::before, *::after { box-sizing: border-box; }
body, .gradio-container {
    font-family: 'IBM Plex Sans Arabic', 'Segoe UI', sans-serif !important;
    color: var(--tp) !important;
    direction: rtl;
    background:
        radial-gradient(900px 480px at 90% -8%, rgba(77,212,191,.12), transparent 62%),
        radial-gradient(800px 460px at 0% 12%, rgba(255,189,105,.08), transparent 60%),
        linear-gradient(160deg, #101820 0%, #111923 55%, #11151d 100%) !important;
}
body { background: #101820 !important; }
.gradio-container { max-width: 1400px !important; margin: 0 auto !important; padding: 0 1.5rem 3rem !important; }
footer { display: none !important; }

/* ── Hero ── */
.hero-wrap {
    background: linear-gradient(120deg, rgba(28,48,57,.94), rgba(25,34,43,.86));
    border: 1px solid var(--border); border-radius: 22px;
    padding: 1.9rem 2.2rem; margin-bottom: 1.5rem;
    position: relative; overflow: hidden;
    box-shadow: 0 24px 70px rgba(0,0,0,.2);
}
.hero-wrap::before {
    content:''; position:absolute; top:-70px; right:-70px;
    width:240px; height:240px;
    background: radial-gradient(circle, rgba(77,212,191,.12) 0%, transparent 70%);
    pointer-events:none;
}
.hero-title {
    font-family: 'Cairo', 'IBM Plex Sans Arabic', sans-serif;
    font-size:2rem; font-weight:800; color:var(--tp); margin:0 0 .4rem; line-height:1.3;
    letter-spacing:-0.01em;
}
.hero-title span { color:var(--gold); }
.hero-sub { font-size:.92rem; color:var(--tm); margin:0 0 1rem; line-height:1.8; }
.hero-badges { display:flex; gap:.5rem; flex-wrap:wrap; }
.hbadge {
    background:rgba(255,255,255,.035); border:1px solid var(--border);
    border-radius:20px; padding:.25rem .8rem;
    font-size:.74rem; color:var(--tm); font-family:'Space Grotesk','IBM Plex Mono',monospace;
    letter-spacing:.03em;
}

/* ── Info cards (تحت الهيرو) ── */
.info-row { display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-bottom:1.5rem; }
.info-card {
    padding:1rem 1.2rem; border:1px solid var(--border); border-radius:15px;
    background:rgba(255,255,255,.035); line-height:1.8; font-size:.86rem; color:var(--tm);
}
.info-card strong { color:var(--accent); display:block; font-size:1rem; margin-bottom:.15rem; }

/* ── KPI Cards ── */
.kpi-row { display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-bottom:1.5rem; }
.kpi-card {
    background:rgba(255,255,255,.035); border:1px solid var(--border);
    border-radius:15px; padding:1.2rem 1.4rem;
    position:relative; overflow:hidden;
}
.kpi-card::after {
    content:''; position:absolute; bottom:0; left:0; right:0;
    height:3px; border-radius:0 0 15px 15px;
}
.kpi-card.gold::after  { background:var(--gold); }
.kpi-card.green::after { background:var(--pos); }
.kpi-card.blue::after  { background:var(--accent); }
.kpi-label { font-size:.78rem; color:var(--tm); margin-bottom:.35rem; }
.kpi-value { font-size:1.8rem; font-weight:700; color:var(--tp); font-family:'IBM Plex Mono',monospace; line-height:1; }
.kpi-sub   { font-size:.76rem; color:var(--tm); margin-top:.3rem; }

/* ── Gradio overrides ── */
.gr-box, .gr-form, .gr-panel, .gr-padded,
div.svelte-1gfkfd6, div.svelte-10ogue4 {
    background:rgba(255,255,255,.035) !important;
    border-color:var(--border) !important;
    border-radius:15px !important;
}
button.gr-button-primary, button[variant="primary"] {
    background:linear-gradient(100deg, var(--accent), #9fe2b5) !important; border:none !important;
    color:#14201f !important; font-family:'IBM Plex Sans Arabic',sans-serif !important;
    font-weight:700 !important; border-radius:10px !important;
    box-shadow: 0 10px 28px rgba(77,212,191,.15);
    transition: filter .15s, transform .1s !important;
}
button.gr-button-primary:hover, button[variant="primary"]:hover {
    filter:brightness(1.07) !important; transform:translateY(-1px) !important;
}
button.gr-button-secondary, button[variant="secondary"] {
    background:rgba(255,255,255,.035) !important; border:1px solid var(--border) !important;
    color:var(--tp) !important; font-family:'IBM Plex Sans Arabic',sans-serif !important;
    border-radius:10px !important;
}
input, textarea, select, .gr-input, .gr-textarea {
    background:rgba(255,255,255,.035) !important; border:1px solid var(--border) !important;
    border-radius:10px !important; color:var(--tp) !important;
    font-family:'IBM Plex Sans Arabic',sans-serif !important;
}
input:focus, textarea:focus {
    border-color:var(--accent) !important;
    box-shadow:0 0 0 3px rgba(77,212,191,.12) !important; outline:none !important;
}
label, .gr-label { color:var(--tm) !important; font-size:.82rem !important; }
.gr-markdown h1,.gr-markdown h2,.gr-markdown h3 { color:var(--tp) !important; }
.gr-markdown p,.gr-markdown li { color:var(--tm) !important; }

/* ── RTL: كل نصوص الإدخال والقوائم تتماشى مع العربي ── */
.gradio-container textarea,
.gradio-container input[type="text"],
.gradio-container input[type="search"] {
    direction: rtl !important; text-align: right !important;
}
.gradio-container [data-testid="dropdown"] input,
.gradio-container .gr-dropdown input,
.gradio-container ul.options, .gradio-container ul.options li {
    direction: rtl !important; text-align: right !important;
}
/* أي رقم أو نص إنجليزي داخل محتوى عربي يفضل متماسك مع بعضه (مش بيتقلب) */
.ltr-num { unicode-bidi: isolate; direction: ltr; }
.gradio-container .tab-nav button {
    font-family: 'IBM Plex Sans Arabic', sans-serif !important;
    font-weight: 600 !important;
}
/* عناوين الأكورديون والفايل بولدر RTL */
.gradio-container .label-wrap, .gradio-container .file-wrap,
.gradio-container .wrap-inner { direction: rtl; }

/* ── Radio "وضع التحليل" ── */
.mode-radio label {
    display: inline-flex !important; align-items: center !important; gap: .4rem !important;
    cursor: pointer !important; padding: .5rem 1.1rem !important;
    border: 1px solid var(--border) !important; border-radius: 10px !important;
    background: rgba(255,255,255,.035) !important; color: var(--tm) !important;
    font-size: .875rem !important; font-weight: 500 !important;
    transition: all .15s !important; margin-left: .4rem !important;
}
.mode-radio label:has(input:checked) {
    background: rgba(77,212,191,.1) !important;
    border-color: var(--accent) !important; color: var(--tp) !important;
}
.mode-radio input[type=radio] { accent-color: var(--accent); }
.mode-radio .wrap { display:flex; flex-direction:row; flex-wrap:wrap; gap:.4rem; }

/* ── Result Cards ── */
.result-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:1rem; margin-top:1rem; }
.result-card {
    background:rgba(255,255,255,.035); border:1px solid var(--border);
    border-radius:15px; padding:1.2rem 1.4rem; transition:border-color .2s, transform .15s;
}
.result-card:hover { border-color:var(--accent); transform:translateY(-2px); }
.result-card.winner { border-color:var(--gold) !important; }
.rc-name { font-size:.74rem; color:var(--tm); margin-bottom:.5rem; font-family:'IBM Plex Mono',monospace; }
.rc-label-pos { font-size:1.25rem; font-weight:700; color:var(--pos); }
.rc-label-neg { font-size:1.25rem; font-weight:700; color:var(--neg); }
.rc-label-neu { font-size:1.25rem; font-weight:700; color:var(--neu); }
.rc-bar-wrap { background:var(--surface2); border-radius:6px; height:5px; margin:.55rem 0; overflow:hidden; }
.rc-bar { height:100%; border-radius:6px; }
.rc-meta { display:flex; justify-content:space-between; font-size:.73rem; color:var(--tm); font-family:'IBM Plex Mono',monospace; }
.winner-badge { font-size:.68rem; color:var(--gold); }

/* ── Section ── */
.sec-title { font-size:.98rem; font-weight:700; color:var(--tp); margin:.5rem 0 .9rem; display:flex; align-items:center; gap:.4rem; }
.divider { border:none; border-top:1px solid var(--border); margin:1.2rem 0; }

/* ── Bench Table ── */
.bench-table { width:100%; border-collapse:collapse; font-size:.855rem; }
.bench-table th {
    background:rgba(255,255,255,.04); color:var(--tm); font-weight:500;
    padding:.6rem 1rem; text-align:right; border-bottom:1px solid var(--border);
    font-size:.76rem; font-family:'IBM Plex Mono',monospace;
}
.bench-table td { padding:.65rem 1rem; border-bottom:1px solid var(--border); color:var(--tp); vertical-align:middle; }
.bench-table tr:last-child td { border-bottom:none; }
.bench-table tr:hover td { background:rgba(255,255,255,.025); }
.rank { display:inline-flex; align-items:center; justify-content:center; width:22px; height:22px; border-radius:50%; font-size:.7rem; font-weight:700; background:rgba(255,255,255,.06); color:var(--tm); }
.rank.r1 { background:var(--gold); color:#14201f; }
.rank.r2 { background:#b9c4cc; color:#14201f; }
.rank.r3 { background:#d19a6a; color:#14201f; }
.bar-cell { display:flex; align-items:center; gap:.45rem; }
.mini-bar-wrap { flex:1; background:rgba(255,255,255,.06); border-radius:4px; height:4px; overflow:hidden; min-width:60px; }
.mini-bar { height:100%; border-radius:4px; }

/* ── Status boxes ── */
.stat-box { padding:.75rem 1.1rem; border-radius:12px; font-size:.875rem; margin:.6rem 0; display:flex; align-items:center; gap:.5rem; font-weight:500; }
.stat-success { background:rgba(52,211,153,.12);  border:1px solid rgba(52,211,153,.4);  color:var(--pos); }
.stat-error   { background:rgba(255,107,107,.12); border:1px solid rgba(255,107,107,.4); color:var(--neg); }
.stat-info    { background:rgba(77,212,191,.12);  border:1px solid rgba(77,212,191,.4);  color:var(--accent); }

/* ── CMP table ── */
.cmp-table { width:100%; border-collapse:collapse; font-size:.855rem; margin-top:.5rem; }
.cmp-table th { background:rgba(255,255,255,.04); color:var(--tm); font-weight:500; padding:.6rem 1rem; text-align:right; border-bottom:1px solid var(--border); font-size:.76rem; }
.cmp-table td { padding:.65rem 1rem; border-bottom:1px solid var(--border); color:var(--tp); }
.cmp-table tr:last-child td { border-bottom:none; }

/* ── Dropdown: منع تداخل السهم مع النص ── */
.gradio-container select,
.gradio-container [data-testid="dropdown"] input,
.gradio-container .gr-dropdown input {
    padding-left: 2.2rem !important;
    padding-right: .75rem !important;
    text-overflow: ellipsis !important;
}
/* السهم على اليسار (RTL) */
.gradio-container [data-testid="dropdown"] svg,
.gradio-container .gr-dropdown svg {
    left: .6rem !important;
    right: auto !important;
    pointer-events: none;
    flex-shrink: 0;
}
/* wrapper الـ dropdown — منع التزاحم */
.gradio-container [data-testid="dropdown"],
.gradio-container .gr-dropdown {
    position: relative;
    overflow: visible !important;
}
.gradio-container .tab-nav button { font-family: 'IBM Plex Sans Arabic', sans-serif; }
"""

# ══════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════
MODEL_COLORS = {
    "tfidf":     "#4dd4bf",
    "fasttext":  "#c9a0ff",
    "bilstm":    "#7fd8ff",
    "camelbert": "#34d399",
}
MODEL_SHORT = {
    "tfidf":     "TF-IDF",
    "fasttext":  "FastText",
    "bilstm":    "Bi-LSTM",
    "camelbert": "CAMeLBERT",
}

PLOT_CFG = dict(
    plot_bgcolor="#101820", paper_bgcolor="#101820",
    font=dict(family="IBM Plex Mono, monospace", color="#9aa8b5"),
)
GRID = "rgba(192,210,221,.13)"

MODEL_CHOICES = [(v, k) for k, v in MODEL_OPTIONS.items()]

SAMPLE_TWEETS = {
    "— اختر مثالاً جاهزاً —": "",
    "إيجابي — عامية مصرية 😍":    "الخدمة النهاردة كانت فوق الممتاز بجد والتعامل راقي جداً 😍👏",
    "سلبي — أداة نفي 😡":         "للأسف التجربة مش حلوة خالص والتوصيل اتأخر ومش هكررها تاني 😡",
    "ساركازم — لهجة مختلطة 🙄":   "يعني بعد انتظار ساعتين الأكل يوصل بارد! شابوه بجد على الاحترافية 🙄",
}

# ══════════════════════════════════════════════════════════════
# Model loaders
# ══════════════════════════════════════════════════════════════
@lru_cache(maxsize=2)
def get_model(key: str):
    if key == "tfidf":     return TfidfWrapper(repo_id=REPO_ID)
    if key == "fasttext":  return FastTextWrapper(repo_id=REPO_ID)
    if key == "bilstm":    return BiLstmWrapper(repo_id=REPO_ID)
    if key == "camelbert": return CamelBertWrapper(repo_id=REPO_ID)
    raise ValueError(key)

@lru_cache(maxsize=1)
def get_encoder():
    tok = AutoTokenizer.from_pretrained(BASE_CAMELBERT_MODEL)
    enc = AutoModel.from_pretrained(BASE_CAMELBERT_MODEL)
    enc.to(torch.device("cpu"))
    enc.eval()
    return tok, enc

# دالة top-level متزينة بـ @spaces.GPU عشان ZeroGPU يقدر يكتشفها
# وقت الـ startup scan (ما كانتش متكشفة وهي متعرّفة جوه with-block).
@spaces.GPU
def _zerogpu_hook():
    return ""

# ══════════════════════════════════════════════════════════════
# HTML helpers
# ══════════════════════════════════════════════════════════════
def label_cls(label: str) -> str:
    lbl = str(label).lower()
    if lbl in {"pos", "positive", "إيجابي", "1"}: return "pos"
    if lbl in {"neg", "negative", "سلبي", "0"}:   return "neg"
    return "neu"

def label_ar(label: str) -> str:
    return {"pos": "إيجابي ✦", "neg": "سلبي ✦"}.get(label_cls(label), label + " ✦")

def result_cards_html(results: list, keys: list) -> str:
    if not results:
        return ""
    best = max(r["confidence"] for r in results)
    cards = '<div class="result-grid">'
    for res, key in zip(results, keys):
        cls    = label_cls(res["label"])
        winner = res["confidence"] == best and len(results) > 1
        conf   = res["confidence"] * 100
        bclr   = {"pos": "#34d399", "neg": "#ff6b6b", "neu": "#4dd4bf"}[cls]
        color  = MODEL_COLORS.get(key, "#4dd4bf")
        wbadge = '<div class="winner-badge">🏆 الأعلى ثقةً</div>' if winner else ""
        wcls   = "winner" if winner else ""
        lbl_ar = label_ar(res["label"])
        cards += (
            f'<div class="result-card {wcls}">'
            f'<div class="rc-name" style="color:{color};">{MODEL_SHORT.get(key, key)}</div>'
            f'{wbadge}'
            f'<div class="rc-label-{cls}">{lbl_ar}</div>'
            f'<div class="rc-bar-wrap"><div class="rc-bar" style="width:{conf:.1f}%;background:{bclr};"></div></div>'
            f'<div class="rc-meta"><span>ثقة <span class="ltr-num">{conf:.1f}%</span></span>'
            f'<span class="ltr-num">{res["latency_ms"]} ms</span></div>'
            f'</div>'
        )
    cards += "</div>"
    return cards

def bench_table_html(bench_df: pd.DataFrame) -> str:
    df = bench_df.sort_values("accuracy", ascending=False).reset_index(drop=True)
    max_acc = df["accuracy"].max()
    max_lat = df["avg_latency_ms"].max()
    ranks = ["r1", "r2", "r3", ""]
    rows = ""
    for i, row in df.iterrows():
        rc  = ranks[i] if i < 4 else ""
        bw  = (row["accuracy"] / max_acc) * 100
        lc  = "#34d399" if row["avg_latency_ms"] < 5 else ("#ffbd69" if row["avg_latency_ms"] < 20 else "#ff6b6b")
        lbw = (row["avg_latency_ms"] / max_lat) * 100
        rows += (
            f'<tr>'
            f'<td><span class="rank {rc}">{i+1}</span></td>'
            f'<td style="font-weight:600;">{row["model_name"]}</td>'
            f'<td><div class="bar-cell">'
            f'<div class="mini-bar-wrap"><div class="mini-bar" style="width:{bw:.0f}%;background:#4dd4bf;"></div></div>'
            f'<span class="ltr-num" style="font-family:\'IBM Plex Mono\',monospace;font-size:.8rem;">{row["accuracy"]*100:.2f}%</span>'
            f'</div></td>'
            f'<td class="ltr-num" style="font-family:\'IBM Plex Mono\',monospace;font-size:.8rem;">{row["macro_f1"]*100:.2f}%</td>'
            f'<td><div class="bar-cell">'
            f'<div class="mini-bar-wrap"><div class="mini-bar" style="width:{lbw:.0f}%;background:{lc};"></div></div>'
            f'<span class="ltr-num" style="font-family:\'IBM Plex Mono\',monospace;font-size:.8rem;color:{lc};">{row["avg_latency_ms"]} ms</span>'
            f'</div></td>'
            f'</tr>'
        )
    return (
        '<table class="bench-table">'
        '<thead><tr><th style="width:50px;">#</th>'
        '<th>النموذج</th><th>Accuracy</th><th>Macro F1</th><th>CPU Latency</th>'
        '</tr></thead>'
        f'<tbody>{rows}</tbody></table>'
    )

# ══════════════════════════════════════════════════════════════
# Benchmark data
# ══════════════════════════════════════════════════════════════
def load_bench():
    if not os.path.exists(BENCHMARK_FILE_PATH):
        return None
    with open(BENCHMARK_FILE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame.from_dict(data, orient="index").reset_index(drop=True)

bench_df_global = load_bench()

def kpi_html() -> str:
    if bench_df_global is None:
        return ""
    b_acc = bench_df_global.loc[bench_df_global["accuracy"].idxmax()]
    b_f1  = bench_df_global.loc[bench_df_global["macro_f1"].idxmax()]
    fast  = bench_df_global.loc[bench_df_global["avg_latency_ms"].idxmin()]
    return (
        '<div class="kpi-row">'
        f'<div class="kpi-card gold"><div class="kpi-label">🏆 أعلى دقة (Accuracy)</div>'
        f'<div class="kpi-value">{b_acc["accuracy"]*100:.2f}<span style="font-size:1rem;">%</span></div>'
        f'<div class="kpi-sub">{b_acc["model_name"]}</div></div>'
        f'<div class="kpi-card green"><div class="kpi-label">🎯 أعلى Macro F1</div>'
        f'<div class="kpi-value">{b_f1["macro_f1"]*100:.2f}<span style="font-size:1rem;">%</span></div>'
        f'<div class="kpi-sub">{b_f1["model_name"]}</div></div>'
        f'<div class="kpi-card blue"><div class="kpi-label">⚡ أسرع استجابة (CPU)</div>'
        f'<div class="kpi-value">{fast["avg_latency_ms"]}<span style="font-size:1rem;"> ms</span></div>'
        f'<div class="kpi-sub">{fast["model_name"]}</div></div>'
        '</div>'
    )

# ══════════════════════════════════════════════════════════════
# Charts
# ══════════════════════════════════════════════════════════════
def _short(name: str) -> str:
    return (name.replace("CAMeLBERT-Mix (Fine-tuned)", "CAMeLBERT")
                .replace("FastText + Logistic Regression", "FastText")
                .replace("TF-IDF + Logistic Regression", "TF-IDF")
                .replace("Bi-LSTM (PyTorch)", "Bi-LSTM"))

def make_acc_chart(df: pd.DataFrame):
    df_s = df.sort_values("accuracy")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Accuracy", y=df_s["model_name"], x=df_s["accuracy"],
        orientation="h", marker_color="#4dd4bf", marker_line_width=0,
        text=[f"{v*100:.1f}%" for v in df_s["accuracy"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono,monospace", size=11, color="#e8edf2"),
    ))
    fig.add_trace(go.Bar(
        name="Macro F1", y=df_s["model_name"], x=df_s["macro_f1"],
        orientation="h", marker_color="#34d399", marker_line_width=0,
        text=[f"{v*100:.1f}%" for v in df_s["macro_f1"]],
        textposition="outside", opacity=0.75,
        textfont=dict(family="IBM Plex Mono,monospace", size=11, color="#e8edf2"),
    ))
    fig.update_layout(
        **PLOT_CFG,
        height=270,
        margin=dict(l=0, r=70, t=36, b=0),
        barmode="group", bargap=0.3, bargroupgap=0.08,
        title=dict(text="Accuracy & Macro F1", font=dict(size=13, color="#e8edf2"), x=0),
        xaxis=dict(range=[0, 1.18], showgrid=True, gridcolor=GRID,
                   zeroline=False, tickformat=".0%", tickfont=dict(size=10)),
        yaxis=dict(showgrid=False, tickfont=dict(size=11, color="#e8edf2")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
    )
    return fig

def make_lat_chart(df: pd.DataFrame):
    df_s = df.sort_values("avg_latency_ms")
    short_names = [_short(n) for n in df_s["model_name"]]
    colors = ["#34d399" if v < 5 else ("#ffbd69" if v < 20 else "#ff6b6b")
              for v in df_s["avg_latency_ms"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=short_names, x=df_s["avg_latency_ms"],
        orientation="h", marker_color=colors, marker_line_width=0,
        text=[f"{v:.2f} ms" for v in df_s["avg_latency_ms"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono,monospace", size=12, color="#e8edf2"),
        customdata=df_s["model_name"],
        hovertemplate="<b>%{customdata}</b><br>Latency: %{x:.3f} ms<extra></extra>",
    ))
    fig.add_vline(
        x=10, line_dash="dash", line_color="rgba(255,255,255,.18)", line_width=1,
        annotation_text=" 10 ms", annotation_position="top right",
        annotation_font_size=10, annotation_font_color="#9aa8b5",
    )
    fig.update_layout(
        **PLOT_CFG,
        height=270,
        margin=dict(l=0, r=100, t=36, b=0),
        title=dict(text="CPU Latency (ms/tweet) — الأقل أسرع", font=dict(size=13, color="#e8edf2"), x=0),
        showlegend=False,
        xaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False,
                   ticksuffix=" ms", tickfont=dict(size=10)),
        yaxis=dict(showgrid=False, tickfont=dict(size=12, color="#e8edf2")),
    )
    return fig

def make_scatter_chart(df: pd.DataFrame):
    # لون كل نقطة بيتحدد من اسم الموديل نفسه مش من ترتيب الصف، عشان
    # ما يحصلش لبس لو ترتيب df اتغيّر.
    name_to_key = {
        "tfidf": "tfidf", "fasttext": "fasttext",
        "bilstm": "bilstm", "camelbert": "camelbert",
    }
    def _key_for(model_name: str) -> str:
        n = model_name.lower()
        for k in name_to_key:
            if k in n.replace("-", "").replace(" ", "").replace("_", ""):
                return k
        return "tfidf"

    x_vals = df["avg_latency_ms"].tolist()
    x_span = max(x_vals) - min(x_vals) or 1.0
    close_thresh = x_span * 0.12  # نقط قريبة من بعضها في الـ X

    # رتّب الصفوف حسب X عشان نقدر نبدّل فوق/تحت للنقط المتلاصقة بس
    order = sorted(range(len(df)), key=lambda i: x_vals[i])
    text_positions = [None] * len(df)
    for rank, idx in enumerate(order):
        if rank == 0:
            text_positions[idx] = "top center"
            continue
        prev_idx = order[rank - 1]
        if abs(x_vals[idx] - x_vals[prev_idx]) < close_thresh:
            # نقلب الاتجاه عن اللي قبلها عشان النصوص متتداخلش
            prev_pos = text_positions[prev_idx]
            text_positions[idx] = "bottom center" if prev_pos == "top center" else "top center"
        else:
            text_positions[idx] = "top center"

    fig = go.Figure()
    for i, (_, row) in enumerate(df.iterrows()):
        key   = _key_for(row["model_name"])
        c     = MODEL_COLORS.get(key, "#4dd4bf")
        short = _short(row["model_name"])
        fig.add_trace(go.Scatter(
            x=[row["avg_latency_ms"]], y=[row["accuracy"]],
            mode="markers+text",
            marker=dict(size=16, color=c, line=dict(width=2, color="rgba(16,24,32,.6)")),
            text=[short], textposition=text_positions[i],
            textfont=dict(size=11, color="#e8edf2", family="IBM Plex Mono,monospace"),
            cliponaxis=False,
            name=row["model_name"],
            hovertemplate=(
                "<b>" + row["model_name"] + "</b><br>"
                "Accuracy: " + f"{row['accuracy']*100:.2f}%" + "<br>"
                "Latency: " + f"{row['avg_latency_ms']} ms" + "<extra></extra>"
            ),
            showlegend=False,
        ))
    x_pad = max(x_span * 0.22, 1.0)
    fig.update_layout(
        **PLOT_CFG,
        height=340,
        margin=dict(l=50, r=30, t=40, b=50),
        title=dict(text="دقة مقابل سرعة — كل نقطة = نموذج", font=dict(size=13, color="#e8edf2"), x=0),
        xaxis=dict(title=dict(text="CPU Latency (ms)", font=dict(size=11)),
                   range=[min(x_vals) - x_pad, max(x_vals) + x_pad],
                   showgrid=True, gridcolor=GRID, zeroline=False, tickfont=dict(size=10)),
        yaxis=dict(title=dict(text="Accuracy", font=dict(size=11)),
                   range=[0.65, 1.04], showgrid=True, gridcolor=GRID,
                   zeroline=False, tickformat=".0%", tickfont=dict(size=10)),
    )
    return fig

def make_cmp_chart(tfidf_r, camel_r):
    fig = go.Figure()
    metrics = ["Accuracy", "Macro F1"]
    tv = [tfidf_r["accuracy"], tfidf_r["macro_f1"]]
    cv = [camel_r["accuracy"], camel_r["macro_f1"]]
    fig.add_trace(go.Bar(
        name="TF-IDF", x=metrics, y=tv,
        marker_color="#4dd4bf", marker_line_width=0,
        text=[f"{v*100:.1f}%" for v in tv], textposition="outside",
        textfont=dict(family="IBM Plex Mono,monospace", size=11, color="#e8edf2"),
    ))
    fig.add_trace(go.Bar(
        name="CAMeLBERT Emb", x=metrics, y=cv,
        marker_color="#34d399", marker_line_width=0,
        text=[f"{v*100:.1f}%" for v in cv], textposition="outside",
        textfont=dict(family="IBM Plex Mono,monospace", size=11, color="#e8edf2"),
    ))
    fig.update_layout(
        **PLOT_CFG,
        height=240,
        margin=dict(l=0, r=50, t=36, b=0),
        barmode="group", bargap=0.4, bargroupgap=0.1,
        xaxis=dict(showgrid=False, tickfont=dict(size=12, color="#e8edf2")),
        yaxis=dict(range=[0, 1.18], showgrid=True, gridcolor=GRID,
                   tickformat=".0%", zeroline=False, tickfont=dict(size=10)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
    )
    return fig

# ══════════════════════════════════════════════════════════════
# Logic
# ══════════════════════════════════════════════════════════════
def on_example_select(key: str) -> str:
    return SAMPLE_TWEETS.get(key, "")

def on_mode_change(mode: str):
    return gr.update(visible=(mode == "نموذج واحد"))

def run_analysis(tweet: str, mode: str, single_key: str):
    if not tweet or not tweet.strip():
        return '<div class="stat-box stat-error">⚠️ من فضلك اكتب نص التويتة أولاً.</div>', ""
    keys = list(MODEL_OPTIONS.keys()) if mode == "مقارنة الأربعة" else [single_key]
    results = []
    for key in keys:
        results.append(get_model(key).predict(tweet))
    cards = result_cards_html(results, keys)
    mono = "font-family:'IBM Plex Mono',monospace;"
    rows_list = []
    for r in results:
        rows_list.append(
            f"<tr><td>{r['model_name']}</td>"
            f"<td>{r['label']}</td>"
            f"<td class='ltr-num' style='{mono}'>{r['confidence']*100:.1f}%</td>"
            f"<td class='ltr-num' style='{mono}'>{r['latency_ms']} ms</td></tr>"
        )
    rows = "".join(rows_list)
    detail = (
        '<hr class="divider" style="margin-top:1.2rem;">'
        '<div class="sec-title">تفاصيل النتائج</div>'
        '<table class="bench-table">'
        '<thead><tr><th>النموذج</th><th>التصنيف</th><th>الثقة</th><th>الزمن</th></tr></thead>'
        f'<tbody>{rows}</tbody></table>'
    )
    return cards, detail

def inspect_batch(file):
    if file is None:
        return gr.Dropdown(choices=[], value=None), ""
    df = pd.read_csv(file.name, nrows=5)
    cols = list(df.columns)
    return gr.Dropdown(choices=cols, value=cols[0] if cols else None), \
           '<div class="stat-box stat-info">📄 تم التحميل — اختر عمود النصوص</div>'

def run_batch(file, text_col: str, model_key: str):
    if file is None or not text_col:
        return '<div class="stat-box stat-error">⚠️ ارفع ملف واختر عمود النصوص أولاً.</div>', None
    df = pd.read_csv(file.name, nrows=MAX_BATCH_PREDICT_ROWS)
    texts = df[text_col].fillna("").astype(str).tolist()
    preds = get_model(model_key).predict_batch(texts)
    df["predicted_label"] = [p["label"] for p in preds]
    df["confidence"]      = [p["confidence"] for p in preds]
    out = os.path.join(tempfile.gettempdir(), f"preds_{model_key}.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    return f'<div class="stat-box stat-success">✅ تم التنبؤ على {len(df)} صف</div>', out

def inspect_trainer(file):
    if file is None:
        return gr.Dropdown(choices=[], value=None), gr.Dropdown(choices=[], value=None)
    df = pd.read_csv(file.name, nrows=5)
    cols = list(df.columns)
    t = cols[0] if cols else None
    l = cols[1] if len(cols) > 1 else t
    return gr.Dropdown(choices=cols, value=t), gr.Dropdown(choices=cols, value=l)

def run_training(file, text_col: str, label_col: str):
    if file is None:
        return '<div class="stat-box stat-error">⚠️ ارفع ملف CSV أولاً.</div>', None, None, None, None
    try:
        df = pd.read_csv(file.name)
        tok, enc = get_encoder()
        bundle = train_dual_custom_models(df, text_col, label_col, tok, enc)
        t, c   = bundle["tfidf"], bundle["camelbert_emb"]
        t_win  = t["accuracy"] >= c["accuracy"]
        def _h(v, w):
            clr = "#34d399" if w else "var(--tp)"
            return f'<b style="color:{clr};">{v*100:.2f}%</b>'
        cmp = (
            '<table class="cmp-table"><thead><tr>'
            '<th>النموذج</th><th>Accuracy</th><th>Macro F1</th><th>وقت التدريب</th><th>Latency</th>'
            '</tr></thead><tbody>'
            f'<tr><td style="color:#4dd4bf;font-weight:600;">{t["model_name"]}</td>'
            f'<td class="ltr-num">{_h(t["accuracy"], t_win)}</td>'
            f'<td class="ltr-num" style="font-family:\'IBM Plex Mono\',monospace;">{t["macro_f1"]*100:.2f}%</td>'
            f'<td class="ltr-num" style="font-family:\'IBM Plex Mono\',monospace;">{t["train_time_sec"]} ث</td>'
            f'<td class="ltr-num" style="font-family:\'IBM Plex Mono\',monospace;">{t["avg_latency_ms"]} ms</td></tr>'
            f'<tr><td style="color:#34d399;font-weight:600;">{c["model_name"]}</td>'
            f'<td class="ltr-num">{_h(c["accuracy"], not t_win)}</td>'
            f'<td class="ltr-num" style="font-family:\'IBM Plex Mono\',monospace;">{c["macro_f1"]*100:.2f}%</td>'
            f'<td class="ltr-num" style="font-family:\'IBM Plex Mono\',monospace;">{c["train_time_sec"]} ث</td>'
            f'<td class="ltr-num" style="font-family:\'IBM Plex Mono\',monospace;">{c["avg_latency_ms"]} ms</td></tr>'
            '</tbody></table>'
        )
        status = (f'<div class="stat-box stat-success">'
                  f'✅ تدريب على <span class="ltr-num">{bundle["dataset_info"]["train_rows"]}</span> صف'
                  f' | تقييم على <span class="ltr-num">{bundle["dataset_info"]["val_rows"]}</span> صف</div>')
        return status, cmp, make_cmp_chart(t, c), bundle, \
               '<div class="stat-box stat-info">💡 اكتب جملة أدناه لاختبار النموذجين</div>'
    except GuardrailError as ge:
        return f'<div class="stat-box stat-error">⚠️ {ge}</div>', None, None, None, None
    except Exception as ex:
        return f'<div class="stat-box stat-error">❌ خطأ: {ex}</div>', None, None, None, None

def run_custom_predict(text: str, bundle):
    if bundle is None:
        return '<div class="stat-box stat-error">⚠️ درّب النماذج أولاً.</div>'
    if not text or not text.strip():
        return ""
    tok, enc = get_encoder()
    preds = predict_custom_tweet(text, bundle, tok, enc)
    return result_cards_html(preds, ["tfidf", "camelbert"])

def inspect_custom_batch(file):
    if file is None:
        return gr.Dropdown(choices=[], value=None), ""
    df = pd.read_csv(file.name, nrows=3)
    cols = list(df.columns)
    return (gr.Dropdown(choices=cols, value=cols[0] if cols else None),
            '<div class="stat-box stat-info">📄 تم التحميل — اختر عمود النصوص</div>')

def run_custom_batch(file, text_col: str, model_choice: str, bundle):
    if bundle is None:
        return '<div class="stat-box stat-error">⚠️ درّب النماذج أولاً.</div>', None
    if file is None or not text_col:
        return '<div class="stat-box stat-error">⚠️ ارفع ملف واختر عمود النصوص.</div>', None

    df = pd.read_csv(file.name, nrows=MAX_BATCH_PREDICT_ROWS)
    texts = df[text_col].fillna("").astype(str).tolist()
    tok, enc = get_encoder()

    results_list = []
    if model_choice in ("كلا النموذجين", "TF-IDF"):
        pipe = bundle["tfidf"]["pipeline"]
        from core.preprocessing import clean_classical
        import numpy as np
        cleaned = [clean_classical(t) for t in texts]
        probs = pipe.predict_proba(cleaned)
        preds = pipe.predict(cleaned)
        results_list.append(("tfidf", preds, [p[i] for p, i in zip(probs, [list(pipe.classes_).index(pr) for pr in preds])]))

    if model_choice in ("كلا النموذجين", "CAMeLBERT Emb"):
        from core.live_trainer import extract_camelbert_embeddings
        clf = bundle["camelbert_emb"]["classifier"]
        embs = extract_camelbert_embeddings(texts, tok, enc)
        probs = clf.predict_proba(embs)
        preds = clf.predict(embs)
        results_list.append(("camelbert", preds, [p[i] for p, i in zip(probs, [list(clf.classes_).index(pr) for pr in preds])]))

    for key, preds, confs in results_list:
        short = MODEL_SHORT.get(key, key)
        df[f"label_{short}"]      = preds
        df[f"confidence_{short}"] = [round(float(c), 4) for c in confs]

    out = os.path.join(tempfile.gettempdir(), "custom_batch_preds.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    return f'<div class="stat-box stat-success">✅ تم التنبؤ على {len(df)} صف</div>', out

# ══════════════════════════════════════════════════════════════
# Gradio UI
# ══════════════════════════════════════════════════════════════
with gr.Blocks(css=CUSTOM_CSS, title="Arabic Sentiment Arena") as demo:

    gr.HTML("""
    <div class="hero-wrap">
        <div style="color:var(--accent);font:600 .76rem 'IBM Plex Mono',monospace;letter-spacing:.16em;margin-bottom:.4rem;">ARABIC SENTIMENT ANALYSIS</div>
        <div class="hero-title">Arabic Sentiment <span>Arena</span> 🎯</div>
        <p class="hero-sub">منصة مقارنة وتحليل المشاعر العربية — 4 مدارس من تعلم الآلة والتعلم العميق والـ Transformers</p>
        <div class="hero-badges">
            <span class="hbadge">TF-IDF + LR</span>
            <span class="hbadge">FastText + LR</span>
            <span class="hbadge">Bi-LSTM PyTorch</span>
            <span class="hbadge">CAMeLBERT-Mix ✦</span>
            <span class="hbadge">58K tweets</span>
        </div>
    </div>""")

    gr.HTML("""
    <div class="info-row">
        <div class="info-card"><strong>4 نماذج</strong>كلاسيكي وتعلم عميق وTransformers جنباً إلى جنب</div>
        <div class="info-card"><strong>عربي بالكامل</strong>مصري وخليجي وفصحى في نفس المحرك</div>
        <div class="info-card"><strong>مقارنة مباشرة</strong>ثقة وزمن استجابة لكل نموذج فور الإدخال</div>
    </div>""")

    gr.HTML(kpi_html())

    with gr.Tabs():

        # ── TAB 1 ─────────────────────────────────────────────
        with gr.Tab("⚔️  Live Arena"):
            with gr.Row():
                with gr.Column(scale=3):
                    gr.HTML('<div class="sec-title">📝 أدخل التويتة</div>')
                    example_dd = gr.Dropdown(
                        choices=list(SAMPLE_TWEETS.keys()),
                        value="— اختر مثالاً جاهزاً —",
                        show_label=False,
                    )
                    tweet_box = gr.Textbox(
                        lines=4, show_label=False, rtl=True,
                        placeholder="اكتب أي جملة أو تويتة باللهجة المصرية أو الخليجية أو الفصحى...",
                    )
                with gr.Column(scale=2):
                    gr.HTML('<div class="sec-title">⚙️ إعدادات التحليل</div>')
                    mode_radio = gr.Radio(
                        choices=["مقارنة الأربعة", "نموذج واحد"],
                        value="مقارنة الأربعة",
                        label="وضع التحليل",
                        elem_classes="mode-radio",
                    )
                    single_dd = gr.Dropdown(
                        choices=MODEL_CHOICES, value="camelbert",
                        label="اختر النموذج", visible=False,
                    )
                    analyze_btn = gr.Button("تحليل المشاعر ◀", variant="primary")

            result_cards  = gr.HTML()
            result_detail = gr.HTML()
            gr.HTML('<hr class="divider">')

            with gr.Accordion("📂 تحليل ملف CSV كامل (Batch)", open=False):
                batch_file = gr.File(label="ارفع ملف CSV", file_types=[".csv"])
                batch_info = gr.HTML()
                with gr.Row():
                    batch_col_dd   = gr.Dropdown(label="عمود النصوص", choices=[])
                    batch_model_dd = gr.Dropdown(choices=MODEL_CHOICES, value="camelbert", label="النموذج")
                batch_btn    = gr.Button("▶ تشغيل التنبؤ على الملف")
                batch_status = gr.HTML()
                batch_dl     = gr.File(label="⬇️ تحميل النتائج")

            example_dd.change(on_example_select, example_dd, tweet_box)
            mode_radio.change(on_mode_change, mode_radio, single_dd)
            analyze_btn.click(run_analysis, [tweet_box, mode_radio, single_dd], [result_cards, result_detail])
            batch_file.change(inspect_batch, batch_file, [batch_col_dd, batch_info])
            batch_btn.click(run_batch, [batch_file, batch_col_dd, batch_model_dd], [batch_status, batch_dl])

        # ── TAB 2 ─────────────────────────────────────────────
        with gr.Tab("📊  Benchmark"):
            if bench_df_global is not None:
                gr.HTML('<div class="sec-title">📊 نتائج التقييم الموحد على 11,520 تويتة</div>')
                gr.HTML(bench_table_html(bench_df_global))
                gr.HTML('<hr class="divider">')
                with gr.Row():
                    with gr.Column():
                        gr.Plot(make_acc_chart(bench_df_global))
                    with gr.Column():
                        gr.Plot(make_lat_chart(bench_df_global))
                gr.HTML('<hr class="divider">')
                gr.Plot(make_scatter_chart(bench_df_global))
            else:
                gr.HTML(f'<div class="stat-box stat-error">⚠️ ملف النتائج غير موجود: <code>{BENCHMARK_FILE_PATH}</code></div>')

        # ── TAB 3 ─────────────────────────────────────────────
        with gr.Tab("⚡  Custom Trainer"):
            gr.HTML(f"""
            <div class="stat-box stat-info">
                📌 ارفع ملف CSV عربي بين <b>{TRAINER_MIN_ROWS}</b> و <b>{TRAINER_MAX_ROWS}</b> صف،
                يحتوي على عمود نص وعمود تصنيف بفئتين على الأقل.
            </div>""")
            trainer_file = gr.File(label="ارفع ملف التدريب (CSV)", file_types=[".csv"])
            with gr.Row():
                tr_text_dd  = gr.Dropdown(label="عمود النص",    choices=[])
                tr_label_dd = gr.Dropdown(label="عمود التصنيف", choices=[])
            train_btn    = gr.Button("🚀 ابدأ التدريب اللحظي والمقارنة", variant="primary")
            train_status = gr.HTML()
            train_cmp    = gr.HTML()
            train_fig    = gr.Plot()
            bundle_state = gr.State(value=None)
            test_hint    = gr.HTML()

            gr.HTML('<hr class="divider"><div class="sec-title">🧪 اختبر نموذجك الجديد</div>')
            with gr.Row():
                test_input = gr.Textbox(
                    show_label=False, rtl=True, scale=4,
                    placeholder="اكتب جملة واضغط Enter أو زرار الاختبار...",
                )
                test_btn = gr.Button("اختبار ◀", variant="secondary", scale=1)
            test_result = gr.HTML()

            gr.HTML('<hr class="divider"><div class="sec-title">📂 تنبؤ جماعي على ملف CSV (بالنماذج المتدربة)</div>')
            with gr.Accordion("Batch Prediction على بياناتك", open=False):
                with gr.Row():
                    cb_file   = gr.File(label="ارفع ملف CSV", file_types=[".csv"])
                    cb_col_dd = gr.Dropdown(label="عمود النصوص", choices=[])
                cb_info       = gr.HTML()
                cb_model_dd   = gr.Dropdown(
                    choices=["كلا النموذجين", "TF-IDF", "CAMeLBERT Emb"],
                    value="كلا النموذجين",
                    label="النموذج المستخدم للتنبؤ",
                )
                cb_btn        = gr.Button("▶ تشغيل Batch على نموذجي المتدرب", variant="secondary")
                cb_status     = gr.HTML()
                cb_dl         = gr.File(label="⬇️ تحميل النتائج")

            trainer_file.change(inspect_trainer, trainer_file, [tr_text_dd, tr_label_dd])
            train_btn.click(run_training, [trainer_file, tr_text_dd, tr_label_dd],
                            [train_status, train_cmp, train_fig, bundle_state, test_hint])
            test_btn.click(run_custom_predict, [test_input, bundle_state], test_result)
            test_input.submit(run_custom_predict, [test_input, bundle_state], test_result)
            cb_file.change(inspect_custom_batch, cb_file, [cb_col_dd, cb_info])
            cb_btn.click(run_custom_batch, [cb_file, cb_col_dd, cb_model_dd, bundle_state], [cb_status, cb_dl])

        _hidden = gr.Button(visible=False)
        _hidden.click(_zerogpu_hook, outputs=gr.Textbox(visible=False))

if __name__ == "__main__":
    demo.launch()