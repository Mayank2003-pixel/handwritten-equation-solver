import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import sys
import os
import re
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.preprocess import preprocess_image
from utils.segment import segment_symbols
from utils.segment_advanced import segment_symbols_advanced
from utils.predict import predict_symbol, model, class_map
from sympy import sympify

# ── PAGE CONFIG ───────────────────────────────────────────────
st.set_page_config(
    page_title="Handwritten Equation Solver",
    page_icon="✎",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
[data-testid="collapsedControl"] { display: none !important; }
[data-testid="stSidebar"] { min-width: 280px !important; transform: none !important; }
</style>
""", unsafe_allow_html=True)

# ── STYLING ───────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Outfit:wght@300;400;500;600&display=swap');

:root {
    --bg:       #0a0a0f;
    --surface:  #13131a;
    --surface2: #1c1c26;
    --border:   #25253a;
    --accent:   #7c6af7;
    --accent2:  #c8f135;
    --text:     #e2e2f0;
    --muted:    #5a5a7a;
    --success:  #34d399;
    --warn:     #fbbf24;
    --error:    #f87171;
}

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}
.stApp { background-color: var(--bg) !important; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem !important; max-width: 1300px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }
[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'JetBrains Mono', monospace !important;
    color: var(--accent2) !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    margin-bottom: 0.8rem !important;
}

/* ── Hero ── */
.hero {
    padding: 1.5rem 0 2rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.hero-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--accent);
    background: rgba(124,106,247,0.12);
    border: 1px solid rgba(124,106,247,0.25);
    border-radius: 20px;
    padding: 4px 12px;
    margin-bottom: 0.8rem;
}
.hero-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    line-height: 1.1;
    margin: 0 0 0.5rem;
    letter-spacing: -1.5px;
}
.hero-title span { color: var(--accent2); }
.hero-sub {
    color: var(--muted);
    font-size: 1rem;
    font-weight: 300;
    max-width: 520px;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-radius: 12px !important;
    padding: 5px !important;
    border: 1px solid var(--border) !important;
    gap: 4px !important;
    width: fit-content !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: var(--muted) !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    padding: 8px 20px !important;
    transition: color 0.15s !important;
}
.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: #fff !important;
    font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.5rem !important; }

/* ── Upload widget ── */
[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: 16px !important;
    transition: border-color 0.2s !important;
}
[data-testid="stFileUploader"]:hover { border-color: var(--accent) !important; }
[data-testid="stFileUploader"] * { color: var(--muted) !important; }
[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: 16px !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: var(--surface) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] p {
    color: var(--text) !important;
    font-weight: 500 !important;
    opacity: 1 !important;
}
[data-testid="stFileUploaderDropzone"] svg {
    fill: var(--accent) !important;
    opacity: 0.8 !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}

/* ── Pipeline steps ── */
.pipeline-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 10px;
}
.pipeline-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}
.step {
    display: flex;
    align-items: flex-start;
    gap: 14px;
    padding: 1rem 1.2rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 10px;
    position: relative;
    transition: border-color 0.2s;
}
.step.active { border-color: var(--accent); }
.step.done   { border-color: rgba(52,211,153,0.3); }
.step-icon {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1rem;
    flex-shrink: 0;
    background: var(--surface2);
    border: 1px solid var(--border);
}
.step-icon.done { background: rgba(52,211,153,0.1); border-color: rgba(52,211,153,0.3); }
.step-body { flex: 1; min-width: 0; }
.step-title {
    font-weight: 600;
    font-size: 0.88rem;
    color: var(--text);
    margin-bottom: 2px;
}
.step-detail {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--muted);
}
.step-detail.highlight { color: var(--accent2); }
.step-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    padding: 2px 8px;
    border-radius: 6px;
    background: rgba(52,211,153,0.1);
    color: var(--success);
    border: 1px solid rgba(52,211,153,0.2);
    align-self: center;
    white-space: nowrap;
}

/* ── Symbol chips ── */
.sym-grid {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 0.4rem;
}
.sym-chip {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
}
.sym-char {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.3rem;
    font-weight: 700;
    background: var(--surface2);
    border: 1.5px solid var(--border);
    border-radius: 10px;
    width: 44px;
    height: 44px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--accent);
    transition: border-color 0.2s;
}
.sym-char:hover { border-color: var(--accent); }
.sym-conf {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.58rem;
    color: var(--muted);
}
.sym-conf.hi { color: var(--success); }
.sym-conf.lo { color: var(--warn); }
.sym-conf.bad { color: var(--error); }

/* ── Result card ── */
.result-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    margin-top: 1.5rem;
    position: relative;
    overflow: hidden;
}
.result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
}
.result-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.8rem;
}
.result-expr {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.5rem;
    color: var(--text);
    margin-bottom: 0.5rem;
    padding: 0.8rem 1rem;
    background: var(--surface2);
    border-radius: 10px;
    border: 1px solid var(--border);
    display: inline-block;
}
.result-arrow {
    color: var(--muted);
    font-size: 1.2rem;
    margin: 0.5rem 0;
}
.result-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 4rem;
    font-weight: 700;
    line-height: 1;
    background: linear-gradient(135deg, var(--accent2) 0%, var(--accent) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* ── Error card ── */
.error-card {
    background: rgba(248,113,113,0.06);
    border: 1px solid rgba(248,113,113,0.2);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-top: 1.5rem;
}
.error-title {
    color: var(--error);
    font-weight: 600;
    font-size: 0.88rem;
    margin-bottom: 4px;
}
.error-detail {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: rgba(248,113,113,0.7);
}

/* ── Debug section ── */
.debug-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 1.5rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 10px;
}
.debug-header::after { content:''; flex:1; height:1px; background:var(--border); }

.sym-debug {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.8rem;
    text-align: center;
}
.sym-debug img { border-radius: 6px; }
.sym-debug-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    font-weight: 700;
    margin-top: 6px;
}
.conf-track {
    background: var(--surface2);
    border-radius: 3px;
    height: 3px;
    margin-top: 5px;
    overflow: hidden;
}
.conf-fill { height: 3px; border-radius: 3px; }

/* ── Misc ── */
div[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid var(--border);
}
.stButton > button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 0.6rem 1.6rem !important;
    transition: opacity 0.15s, transform 0.1s !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}
.stSpinner > div { border-top-color: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)


# ── SIDEBAR ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙ Settings")
    conf_threshold = st.slider("Confidence threshold", 0.3, 0.95, 0.75, 0.05,
        help="Minimum confidence to accept a prediction. Lower = more guesses, Higher = stricter.")
    show_debug = st.toggle("Show debug view", value=True,
        help="Show segmentation overlay and per-symbol patches")
    show_thresh = st.toggle("Show preprocessed image", value=False,
        help="Show the thresholded binary image sent to the segmenter")

    st.markdown("---")
    st.markdown("### 📊 Model Info")
    st.markdown("""
    <div style='font-size:0.82rem; color: #5a5a7a; line-height:1.8'>
    <b style='color:#e2e2f0'>Architecture</b><br>CNN · 3 conv blocks<br><br>
    <b style='color:#e2e2f0'>Classes</b><br>14 · digits 0–9, + − × ÷<br><br>
    <b style='color:#e2e2f0'>Input</b><br>28 × 28 grayscale<br><br>
    <b style='color:#e2e2f0'>Training data</b><br>MNIST + custom samples
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 💡 Tips")
    st.markdown("""
    <div style='font-size:0.82rem; color: #5a5a7a; line-height:1.8'>
    • Write symbols clearly with space between them<br>
    • Works best on high-contrast images<br>
    • Dark background or white paper both work<br>
    • Supported: + − × ÷ and digits 0–9
    </div>
    """, unsafe_allow_html=True)


# ── HELPERS ───────────────────────────────────────────────────
# preprocess_array is now imported from utils.preprocess (keeps logic in one place)
from utils.preprocess import preprocess_array


def run_pipeline(img_array, conf_thresh):
    r = {}
    thresh, r['thresh_mode'] = preprocess_array(img_array)
    r['thresh'] = thresh

    sym_basic = segment_symbols(thresh)
    sym_adv   = segment_symbols_advanced(thresh)
    if len(sym_adv) > len(sym_basic):
        symbols, r['seg_method'] = sym_adv, 'advanced'
    else:
        symbols, r['seg_method'] = sym_basic, 'basic'
    r['symbols'] = symbols

    # Annotated segmentation overlay
    dbg = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    idx = 0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 20 and h > 20:
            cv2.rectangle(dbg, (x, y), (x+w, y+h), (124, 106, 247), 2)
            cv2.putText(dbg, str(idx), (x, max(y-6, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 241, 53), 2)
            idx += 1
    r['seg_img'] = dbg

    # Predict
    tokens, confs = [], []
    for sym in symbols:
        img_n = sym / 255.0
        img_n = img_n.reshape(1, 28, 28, 1)
        pred  = model.predict(img_n, verbose=0)
        conf  = float(np.max(pred))
        lbl   = class_map.get(int(np.argmax(pred)), '')
        tokens.append(lbl if conf >= conf_thresh else '')
        confs.append(conf)
    r['tokens'] = tokens
    r['confs']  = confs

    filtered   = [t for t in tokens if t]
    raw_expr   = "".join(filtered)
    r['raw']   = raw_expr

    expr = re.sub(r'[^0-9+\-*/]', '', raw_expr)
    expr = re.sub(r'([+\-*/])\1+', r'\1', expr)
    expr = re.sub(r'^[+*/]+', '', expr)
    expr = re.sub(r'[+\-*/]+$', '', expr)
    r['expr']  = expr

    try:
        r['result'] = str(sympify(expr))
        r['error']  = None
    except Exception as e:
        r['result'] = None
        r['error']  = str(e)

    return r


def to_pil(arr):
    if len(arr.shape) == 2:
        return Image.fromarray(arr)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def conf_color(c):
    if c >= 0.75: return "#34d399", "hi"
    if c >= 0.5:  return "#fbbf24", "lo"
    return "#f87171", "bad"


# ── HEADER ────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">✎ &nbsp; Neural OCR · Math Solver</div>
    <div class="hero-title">Handwritten<br><span>Equation Solver</span></div>
    <div class="hero-sub">Upload or capture a handwritten math equation. The pipeline segments each symbol, classifies it with a CNN, then evaluates the result.</div>
</div>
""", unsafe_allow_html=True)

# ── INPUT ─────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["  📁  Upload Image  ", "  📷  Camera  "])
img_array = None

with tab1:
    uploaded = st.file_uploader("", type=["png","jpg","jpeg"], label_visibility="collapsed")
    if uploaded:
        img_array = np.array(Image.open(uploaded).convert("RGB"))

with tab2:
    cam = st.camera_input("", label_visibility="collapsed")
    if cam:
        img_array = np.array(Image.open(cam).convert("RGB"))

# ── PROCESS ───────────────────────────────────────────────────
if img_array is not None:
    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([5, 6], gap="large")

    with col_left:
        st.markdown('<div class="pipeline-header">Input image</div>', unsafe_allow_html=True)
        st.image(img_array, use_container_width=True)

        if show_thresh:
            st.markdown('<div class="debug-header">Preprocessed (binary)</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="pipeline-header">Pipeline</div>', unsafe_allow_html=True)

        progress = st.progress(0, text="Starting…")
        r = {}

        # Step 1
        progress.progress(20, text="Preprocessing image…")
        time.sleep(0.15)

        # Step 2
        progress.progress(50, text="Segmenting symbols…")
        time.sleep(0.1)

        # Step 3
        progress.progress(75, text="Classifying with CNN…")
        r = run_pipeline(img_array, conf_threshold)

        # Step 4
        progress.progress(100, text="Done!")
        time.sleep(0.3)
        progress.empty()

        # ── Step cards ──
        st.markdown(f"""
        <div class="step done">
            <div class="step-icon done">🎨</div>
            <div class="step-body">
                <div class="step-title">Preprocessing</div>
                <div class="step-detail">{r['thresh_mode']} · Gaussian blur · Morph close</div>
            </div>
            <div class="step-badge">✓ done</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="step done">
            <div class="step-icon done">✂️</div>
            <div class="step-body">
                <div class="step-title">Segmentation &nbsp;<span style="color:var(--muted);font-size:0.75rem">({r['seg_method']})</span></div>
                <div class="step-detail highlight">{len(r['symbols'])} symbol{'s' if len(r['symbols'])!=1 else ''} detected</div>
            </div>
            <div class="step-badge">✓ done</div>
        </div>
        """, unsafe_allow_html=True)

        # Symbol chips
        chips_html = '<div class="step done"><div class="step-icon done">🧠</div><div class="step-body"><div class="step-title">CNN Classification</div><div class="sym-grid">'
        for tok, conf in zip(r['tokens'], r['confs']):
            col, cls = conf_color(conf)
            ch = tok if tok else '?'
            chips_html += f'''
            <div class="sym-chip">
                <div class="sym-char" style="color:{col};border-color:rgba(124,106,247,0.2)">{ch}</div>
                <div class="sym-conf {cls}">{conf:.0%}</div>
            </div>'''
        chips_html += '</div></div><div class="step-badge">✓ done</div></div>'
        st.markdown(chips_html, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="step done">
            <div class="step-icon done">🔢</div>
            <div class="step-body">
                <div class="step-title">Expression</div>
                <div class="step-detail highlight">{r['expr'] or '—'}</div>
            </div>
            <div class="step-badge">✓ done</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Result ──
    if r.get('result') and not r.get('error'):
        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Result</div>
            <div class="result-expr">{r['expr']}</div>
            <div class="result-arrow">↓</div>
            <div class="result-value">{r['result']}</div>
        </div>
        """, unsafe_allow_html=True)
    elif r.get('error'):
        st.markdown(f"""
        <div class="error-card">
            <div class="error-title">⚠ Could not evaluate expression</div>
            <div class="error-detail">{r['error']}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Debug ──
    if show_debug:
        st.markdown('<div class="debug-header">Debug · segmentation & patches</div>', unsafe_allow_html=True)
        dc1, dc2 = st.columns([1, 1], gap="large")

        with dc1:
            st.markdown("**Contour detection**", help="Green boxes = detected symbols")
            st.image(to_pil(r['seg_img']), use_container_width=True)

        with dc2:
            st.markdown("**Symbol patches (28×28)**", help="What the CNN actually sees")
            if r['symbols']:
                patch_cols = st.columns(min(len(r['symbols']), 7))
                for i, (sym, tok, conf) in enumerate(zip(r['symbols'], r['tokens'], r['confs'])):
                    with patch_cols[i % len(patch_cols)]:
                        big = cv2.resize(sym, (112, 112), interpolation=cv2.INTER_NEAREST)
                        st.image(to_pil(big), use_container_width=True)
                        col, cls = conf_color(conf)
                        st.markdown(f"""
                        <div style="text-align:center">
                            <div style="font-family:'JetBrains Mono',monospace;font-size:1rem;
                                        font-weight:700;color:{col}">{tok if tok else '?'}</div>
                            <div class="conf-track">
                                <div class="conf-fill" style="width:{int(conf*100)}%;background:{col}"></div>
                            </div>
                            <div style="font-family:'JetBrains Mono',monospace;font-size:0.6rem;
                                        color:{col};margin-top:3px">{conf:.0%}</div>
                        </div>
                        """, unsafe_allow_html=True)

    # Show thresh image if toggled
    if show_thresh:
        with col_left:
            st.image(to_pil(r['thresh']), use_container_width=True,
                     caption=f"Threshold mode: {r['thresh_mode']}")

else:
    # Empty state
    st.markdown("""
    <div style="text-align:center;padding:5rem 2rem;border:1.5px dashed #25253a;border-radius:20px;margin-top:1rem">
        <div style="font-size:3.5rem;margin-bottom:1rem;opacity:0.2">✎</div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:0.85rem;
                    color:#5a5a7a;letter-spacing:0.05em">
            Upload an image or use the camera to get started
        </div>
        <div style="font-size:0.8rem;color:#3a3a5a;margin-top:0.8rem">
            Supports · + &nbsp;− &nbsp;× &nbsp;÷ &nbsp;and digits 0–9
        </div>
    </div>
    """, unsafe_allow_html=True)