import os
import pickle
import pandas as pd
import streamlit as st

try:
    import altair as alt
except ImportError:
    alt = None

MODEL_COMPARISON_VALUES = {
    'Logistic Regression': {
        'Accuracy': 0.7450,
        'Precision': 0.6154,
        'Recall': 0.4000,
        'F1': 0.4848,
        'ROC-AUC': 0.7576,
        'Low Risk': {'precision': 0.78, 'recall': 0.89, 'f1': 0.83, 'support': 140},
        'High Risk': {'precision': 0.62, 'recall': 0.40, 'f1': 0.48, 'support': 60},
    },
    'Random Forest': {
        'Accuracy': 0.7500,
        'Precision': 0.6786,
        'Recall': 0.3167,
        'F1': 0.4318,
        'ROC-AUC': 0.7457,
        'Low Risk': {'precision': 0.76, 'recall': 0.94, 'f1': 0.84, 'support': 140},
        'High Risk': {'precision': 0.68, 'recall': 0.32, 'f1': 0.43, 'support': 60},
    },
}

st.set_page_config(page_title="CreditScope", layout="wide", page_icon="")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --primary: #6366f1;
    --success: #10b981;
    --danger: #ef4444;
    --bg: #f5f6fa;
    --text: #1e293b;
    --muted: #94a3b8;
    --border: #e2e8f0;
}

html, body, .stApp, .main, .block-container {
    font-family: 'Inter', sans-serif;
    background: var(--bg);
    color: var(--text);
}
.block-container {
    padding: 1.5rem 2rem 2rem;
    max-width: 1200px;
}

/* DARK SIDEBAR */
section[data-testid="stSidebar"] {
    background: #94a3b9 !important;
}
section[data-testid="stSidebar"] * {
    color: black !important;
}
section[data-testid="stSidebar"] .stRadio > div {
    gap: 2px;
}
section[data-testid="stSidebar"] .stRadio label {
    padding: 8px 12px;
    border-radius: 8px;
    transition: background 0.15s;
    font-size: 14px;
    font-weight: 500;
}
section[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] .stRadio div[data-testid="stMarkdownContainer"] p {
    font-size: 14px;
}
section[data-testid="stSidebar"] .stButton button {
    background: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #e2e8f0 !important;
    box-shadow: none !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    padding: 0.5rem 1rem !important;
}
section[data-testid="stSidebar"] .stButton button:hover {
    background: rgba(255,255,255,0.12) !important;
}

/* HERO */
.hero {
    background: linear-gradient(135deg, #6366f1 0%, #818cf8 100%);
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
}
.hero h1 {
    font-size: 22px;
    font-weight: 700;
    color: white;
    margin: 0;
}
.hero p {
    color: rgba(255,255,255,0.8);
    font-size: 13px;
    margin: 4px 0 0;
}
.hero .pill {
    background: rgba(255,255,255,0.18);
    color: white;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 600;
    display: inline-block;
    margin-bottom: 6px;
    letter-spacing: 0.04em;
}

/* SECTION HEADERS */
.section-title {
    font-size: 18px;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 0.25rem;
}
.section-sub {
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 1.25rem;
}

/* KPI ROW – NO BOXES, JUST TEXT */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.kpi-item {
    padding: 0.25rem 0;
}
.kpi-label {
    font-size: 11px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.kpi-value {
    font-size: 28px;
    font-weight: 700;
    color: var(--text);
    line-height: 1.3;
}
.kpi-sub {
    font-size: 12px;
    color: var(--muted);
    margin-top: 1px;
}

/* CONTENT SECTIONS — BORDER-BOTTOM ONLY */
.content-section {
    padding: 1.25rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0;
}
.content-section:last-child {
    border-bottom: none;
}

/* CHARTS AREA */
.chart-area {
    padding: 1rem 0;
}

/* INSIGHT ROW */
.insight-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1.5rem;
    padding: 0.5rem 0;
}
.insight-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.25rem;
    transition: box-shadow 0.2s;
}
.insight-card:hover {
    box-shadow: 0 4px 12px rgba(0,0,0,0.05);
}
.insight-num {
    font-size: 26px;
    font-weight: 800;
    color: var(--primary);
}
.insight-label {
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
    margin-top: 2px;
}
.insight-sub {
    font-size: 11px;
    color: var(--muted);
    margin-top: 1px;
}

/* FORM WRAPPER */
.form-section {
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}

/* FORM OVERRIDES */
label, .stTextInput label, .stNumberInput label, .stSelectbox label, .stSlider label {
    color: var(--text) !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}
.stSelectbox > div, .stNumberInput input, .stTextInput input {
    font-size: 14px;
    border-radius: 8px !important;
    border: 1px solid var(--border) !important;
}
.stSelectbox > div:focus-within, .stNumberInput input:focus, .stTextInput input:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,0.15) !important;
}
.stButton > button {
    border-radius: 8px !important;
    padding: 0.5rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    background: var(--primary) !important;
    color: white !important;
    border: none !important;
    transition: opacity 0.2s, transform 0.15s !important;
}
.stButton > button:hover {
    opacity: 0.9;
    transform: translateY(-1px);
}

/* STEPPER */
.stepper-row {
    display: flex;
    align-items: center;
    gap: 0;
    padding: 0.75rem 0;
    margin-bottom: 1rem;
}
.step-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #d1d5db;
    flex-shrink: 0;
    transition: all 0.2s;
}
.step-dot.active {
    background: var(--primary);
    box-shadow: 0 0 0 3px rgba(99,102,241,0.2);
}
.step-line {
    width: 40px;
    height: 2px;
    background: #d1d5db;
    flex-shrink: 0;
    transition: background 0.2s;
}
.step-line.active {
    background: var(--primary);
}
.stepper-labels {
    display: flex;
    gap: 1rem;
    align-items: center;
    margin-left: 0.5rem;
}
.step-label-item {
    font-size: 12px;
    font-weight: 500;
    color: var(--muted);
    transition: color 0.2s;
}
.step-label-item.active {
    color: var(--primary);
    font-weight: 600;
}

/* RESULT */
.result-block {
    animation: fadeUp 0.35s ease;
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}
.result-banner {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    margin-bottom: 1.25rem;
    padding-bottom: 1rem;
    border-bottom: 1px solid var(--border);
}
.result-decision {
    font-size: 24px;
    font-weight: 700;
}
.result-summary {
    font-size: 13px;
    color: var(--muted);
    margin-top: 2px;
}
.status-badge {
    padding: 4px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    color: white;
    white-space: nowrap;
}
.status-badge.approved { background: var(--success); }
.status-badge.declined { background: var(--danger); }

.result-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin-bottom: 1.25rem;
}
.stat-cell {
    padding: 0.25rem 0;
}
.stat-label {
    font-size: 11px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.stat-value {
    font-size: 22px;
    font-weight: 700;
    color: var(--text);
}

.result-bottom {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.25rem;
}

.prob-section {
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.25rem;
}
.prob-section .section-title {
    font-size: 14px;
    font-weight: 600;
    margin-bottom: 0.75rem;
}
.prob-row {
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    font-weight: 500;
    margin: 6px 0 3px;
}
.prob-bar {
    height: 6px;
    background: #f1f5f9;
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 10px;
}
.prob-bar > div {
    height: 100%;
    border-radius: 999px;
    transition: width 0.5s ease;
}

.rec-box {
    background: #0f172a;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    color: white;
}
.rec-box .rec-label {
    font-size: 10px;
    font-weight: 600;
    color: rgba(255,255,255,0.5);
    text-transform: uppercase;
    letter-spacing: 0.07em;
}
.rec-box .rec-value {
    font-size: 20px;
    font-weight: 700;
    margin-top: 2px;
}
.rec-box .rec-sub {
    font-size: 12px;
    color: rgba(255,255,255,0.6);
    margin-top: 6px;
    line-height: 1.4;
}

.reason-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
    margin-top: 1rem;
}
.reason-box {
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.25rem;
}
.reason-box .section-title {
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 0.5rem;
}
.factor-list {
    padding: 0;
    margin: 0;
}
.factor-list li {
    list-style: none;
    padding-left: 18px;
    position: relative;
    font-size: 13px;
    margin-bottom: 6px;
    color: var(--text);
}
.factor-list li::before {
    content: "";
    position: absolute;
    left: 0;
    top: 6px;
    width: 6px;
    height: 6px;
    border-radius: 50%;
}
.factor-list.green li::before { background: var(--success); }
.factor-list.red li::before { background: var(--danger); }

/* COMPARISON PAGE */
.model-pair {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
    margin-bottom: 1.25rem;
}
.model-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.25rem;
    text-align: center;
    transition: box-shadow 0.2s;
}
.model-card:hover {
    box-shadow: 0 4px 16px rgba(0,0,0,0.05);
}
.model-card .mc-label {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.model-card .mc-acc {
    font-size: 32px;
    font-weight: 800;
    color: var(--primary);
    margin: 4px 0;
}
.model-card .mc-sub {
    font-size: 12px;
    color: var(--muted);
}
.badge-row {
    display: flex;
    gap: 6px;
    justify-content: center;
    flex-wrap: wrap;
    margin-top: 0.75rem;
}
.badge {
    background: #eef2ff;
    color: var(--primary);
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
}

.comp-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}
.comp-table th {
    text-align: left;
    padding: 10px 12px;
    border-bottom: 2px solid var(--border);
    font-size: 11px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.comp-table td {
    padding: 10px 12px;
    border-bottom: 1px solid #f1f5f9;
}
.comp-table tr:last-child td {
    border-bottom: none;
}
.comp-table td:first-child { font-weight: 600; }
.comp-table tr:hover td { background: #f8fafc; }

.report-block {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem;
    font-family: 'SF Mono', 'Consolas', monospace;
    font-size: 11px;
    line-height: 1.6;
    white-space: pre;
    overflow-x: auto;
}

/* ABOUT */
.about-grid {
    display: grid;
    grid-template-columns: 1.6fr 1fr;
    gap: 1.25rem;
}
.about-section {
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.25rem;
}
.about-section ul {
    padding: 0;
    margin: 0;
}
.about-section li {
    list-style: none;
    padding-left: 18px;
    position: relative;
    font-size: 13px;
    margin-bottom: 8px;
    color: var(--text);
}
.about-section li::before {
    content: "";
    position: absolute;
    left: 0;
    top: 6px;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--primary);
}
.tech-stack {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.tech-stack span {
    background: #eef2ff;
    color: var(--primary);
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
}
.brand-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.5rem;
    text-align: center;
}
.brand-logo {
    font-size: 40px;
    font-weight: 800;
    background: linear-gradient(135deg, #6366f1, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.brand-name {
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
    margin-top: 4px;
}
.brand-version {
    font-size: 11px;
    color: var(--muted);
}

/* SCROLLBAR */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 3px; }

/* RESPONSIVE */
@media (max-width: 768px) {
    .kpi-row { grid-template-columns: repeat(2, 1fr); }
    .result-grid { grid-template-columns: repeat(2, 1fr); }
    .result-bottom { grid-template-columns: 1fr; }
    .reason-row { grid-template-columns: 1fr; }
    .model-pair { grid-template-columns: 1fr; }
    .about-grid { grid-template-columns: 1fr; }
    .insight-row { grid-template-columns: 1fr; }
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_ml_assets():
    path = os.path.join("artifacts", "credit_model.pkl")
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                assets = pickle.load(f)
            if isinstance(assets, dict) and {"model", "training_columns"}.issubset(assets.keys()):
                return assets
        except Exception as exc:
            st.warning(f"Model artifact could not be loaded: {exc}. Rebuilding it now.")
    from model import build_model_artifacts
    return build_model_artifacts(artifact_path=path)


assets = load_ml_assets()

if "step" not in st.session_state:
    st.session_state.step = 1
if "form_data" not in st.session_state:
    st.session_state.form_data = {}
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"


def reset_assessment():
    st.session_state.step = 1
    st.session_state.form_data = {}
    st.session_state.page = "New Assessment"


def build_prediction_payload(data, training_columns):
    input_df = pd.DataFrame([{
        "Age": data["Age"],
        "Job": data["Job"],
        "Credit amount": data["Credit amount"],
        "Duration": data["Duration"],
        f"Sex_{data['Sex']}": 1,
        f"Housing_{data['Housing']}": 1,
        f"Saving accounts_{data['Saving accounts']}": 1,
        f"Checking account_{data['Checking account']}": 1,
        f"Purpose_{data['Purpose']}": 1,
    }])
    full_input = pd.DataFrame(0, index=[0], columns=training_columns)
    for col in input_df.columns:
        if col in full_input.columns:
            full_input[col] = input_df[col].values[0]
    return full_input


def run_prediction(data, model_assets):
    payload = build_prediction_payload(data, model_assets["training_columns"])
    if model_assets.get("needs_scaling"):
        prepared = model_assets["scaler"].transform(payload)
    else:
        prepared = payload
    probabilities = model_assets["model"].predict_proba(prepared)[0]
    good_prob = float(probabilities[0])
    bad_prob = float(probabilities[1])
    confidence = max(good_prob, bad_prob) * 100
    if bad_prob >= 0.60:
        risk_level = "High"
    elif bad_prob >= 0.30:
        risk_level = "Medium"
    else:
        risk_level = "Low"
    decision = "Approved" if bad_prob < 0.30 else "Declined"
    recommendation = "Approve Loan" if decision == "Approved" else "Decline Loan"
    positive_factors = []
    risk_factors = []
    if data["Saving accounts"] in ["quite rich", "rich"]:
        positive_factors.append("Strong savings profile")
    elif data["Saving accounts"] == "Unknown":
        risk_factors.append("Savings profile is unclear")
    else:
        risk_factors.append("Limited savings reserve")
    if data["Duration"] <= 12:
        positive_factors.append("Short repayment horizon")
    elif data["Duration"] > 36:
        risk_factors.append("Long repayment horizon")
    if data["Job"] >= 2:
        positive_factors.append("Stable employment profile")
    else:
        risk_factors.append("Lower employment stability")
    if data["Credit amount"] >= 12000:
        risk_factors.append("High requested loan amount")
    elif data["Credit amount"] <= 2500:
        positive_factors.append("Moderate request size")
    if data["Age"] >= 35:
        positive_factors.append("Established applicant profile")
    if not positive_factors:
        positive_factors.append("Balanced applicant profile")
    if not risk_factors:
        risk_factors.append("No major risk signals identified")
    summary = "The applicant appears financially suitable for this request." if decision == "Approved" else "This profile carries elevated default risk."
    return {
        "good_prob": good_prob, "bad_prob": bad_prob, "confidence": confidence,
        "risk_level": risk_level, "decision": decision, "recommendation": recommendation,
        "summary": summary, "positive_factors": positive_factors, "risk_factors": risk_factors,
    }


# ---- SIDEBAR ----
st.sidebar.markdown("""
<div style="padding: 0.25rem 0 0.75rem;">
    <div style="display:flex;align-items:center;gap:10px;">
        <div style="width:34px;height:34px;background:linear-gradient(135deg,#6366f1,#818cf8);border-radius:9px;display:flex;align-items:center;justify-content:center;font-size:17px;font-weight:800;color:white;flex-shrink:0;"></div>
        <div>
            <div style="font-weight:700;font-size:17px;color:white;">CreditScope</div>
            <div style="font-size:10px;color:#94a3b8;">AI Credit Risk Engine</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

current_page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "New Assessment", "Model Comparison", "About"],
    index=["Dashboard", "New Assessment", "Model Comparison", "About"].index(st.session_state.page),
    key="nav_select", label_visibility="collapsed",
)
st.session_state.page = current_page

st.sidebar.markdown("<hr style='border-color:rgba(255,255,255,0.08);margin:0.75rem 0;'>", unsafe_allow_html=True)
st.sidebar.markdown('<div style="font-size:11px;font-weight:600;color:#64748b;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.5rem;">Quick Actions</div>', unsafe_allow_html=True)
st.sidebar.button("+ New Assessment", on_click=reset_assessment, use_container_width=True)

st.sidebar.markdown("<hr style='border-color:rgba(255,255,255,0.08);margin:0.75rem 0;'>", unsafe_allow_html=True)
st.sidebar.markdown("""
<div style="padding:0.75rem;background:rgba(255,255,255,0.03);border-radius:8px;border:1px solid rgba(255,255,255,0.06);">
    <div style="font-size:10px;color:#64748b;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">System Status</div>
    <div style="display:flex;align-items:center;gap:6px;margin-top:4px;">
        <span style="width:7px;height:7px;background:#10b981;border-radius:50%;display:inline-block;"></span>
        <span style="font-size:12px;font-weight:500;color:#e2e8f0;">Operational</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ---- MAIN CONTENT ----
st.markdown("""
<div class="hero">
    <div class="pill">AI-powered credit decisions</div>
    <h1>CreditScope</h1>
    <p>Machine learning risk assessment for smarter lending</p>
</div>
""", unsafe_allow_html=True)

if current_page == "Dashboard":
    st.markdown('<div class="section-title">Executive Dashboard</div><div class="section-sub">Model performance, dataset metrics, and key insights.</div>', unsafe_allow_html=True)

    try:
        dataset = pd.read_csv("german_credit_data (3).csv")
        row_count = len(dataset)
        feature_count = len(dataset.columns)
        good_count = int((dataset["Risk"] == "good").sum())
        bad_count = int((dataset["Risk"] == "bad").sum())
    except Exception:
        row_count = feature_count = good_count = bad_count = "—"

    lr_acc = MODEL_COMPARISON_VALUES['Logistic Regression']['Accuracy']
    rf_acc = MODEL_COMPARISON_VALUES['Random Forest']['Accuracy']
    champ = "Random Forest" if rf_acc >= lr_acc else "Logistic Regression"
    champ_acc = MODEL_COMPARISON_VALUES[champ]['Accuracy']

    st.markdown(f"""
    <div class="kpi-row">
        <div class="kpi-item"><div class="kpi-label">Champion Model</div><div class="kpi-value" style="font-size:22px;">{champ}</div><div class="kpi-sub">Highest accuracy</div></div>
        <div class="kpi-item"><div class="kpi-label">Champion Accuracy</div><div class="kpi-value">{champ_acc:.1%}</div><div class="kpi-sub">Validation set</div></div>
        <div class="kpi-item"><div class="kpi-label">Dataset Rows</div><div class="kpi-value">{row_count}</div><div class="kpi-sub">German credit records</div></div>
        <div class="kpi-item"><div class="kpi-label">Good / Bad</div><div class="kpi-value">{good_count}<span style="font-size:16px;color:#94a3b8;margin:0 4px;">/</span>{bad_count}</div><div class="kpi-sub">Risk distribution</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="content-section"><div class="section-title" style="font-size:15px;">Model Accuracy</div><div class="section-sub" style="margin-bottom:0.75rem;">Logistic Regression vs Random Forest</div>', unsafe_allow_html=True)
    if alt is not None:
        chart_df = pd.DataFrame([
            {"Model": "Logistic Regression", "Accuracy": lr_acc},
            {"Model": "Random Forest", "Accuracy": rf_acc},
        ])
        bars = alt.Chart(chart_df).mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, height=40).encode(
            x=alt.X('Accuracy:Q', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='.0%', tickCount=10, grid=True, title=None, labelColor='#1e293b', labelFontSize=11)),
            y=alt.Y('Model:N', sort='-x', axis=alt.Axis(labels=True, ticks=True, labelColor='#1e293b', labelFontSize=12, labelFontWeight=600), title=None),
            color=alt.Color('Model:N', scale=alt.Scale(range=['#6366f1', '#818cf8']), legend=None),
            tooltip=[alt.Tooltip('Model:N'), alt.Tooltip('Accuracy:Q', format='.1%')],
        )
        acc_text = bars.mark_text(align='right', dx=-10, fontSize=13, fontWeight=700, color='white').encode(text=alt.Text('Accuracy:Q', format='.1%'))
        st.altair_chart(alt.layer(bars, acc_text).properties(height=140, background='transparent'), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="content-section"><div class="section-title" style="font-size:15px;">Risk Distribution</div><div class="section-sub" style="margin-bottom:0.75rem;">Good vs Bad applicants</div>', unsafe_allow_html=True)
    if alt is not None and isinstance(good_count, int):
        dist_df = pd.DataFrame({"Risk": ["Low Risk (Good)", "High Risk (Bad)"], "Count": [good_count, bad_count]})
        pie = alt.Chart(dist_df).mark_arc(innerRadius=40, outerRadius=80, cornerRadius=4).encode(
            theta=alt.Theta('Count:Q'),
            color=alt.Color('Risk:N', scale=alt.Scale(range=['#10b981', '#ef4444']), legend=alt.Legend(orient='bottom', title=None, labelFontSize=12, labelColor='#1e293b')),
            tooltip=[alt.Tooltip('Risk:N'), alt.Tooltip('Count:Q')],
        ).properties(height=200, background='transparent')
        st.altair_chart(pie, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="content-section"><div class="section-title" style="font-size:15px;">Key Insights</div>', unsafe_allow_html=True)
    feat_display = feature_count if isinstance(feature_count, int) else 0
    st.markdown(f"""
    <div class="insight-row">
        <div class="insight-card"><div class="insight-num">2</div><div class="insight-label">Models Trained</div><div class="insight-sub">Logistic Regression & Random Forest</div></div>
        <div class="insight-card"><div class="insight-num" style="color:#06b6d4;">{max(lr_acc, rf_acc):.0%}</div><div class="insight-label">Best Accuracy</div><div class="insight-sub">Random Forest leads</div></div>
        <div class="insight-card"><div class="insight-num" style="color:#10b981;">{feat_display}</div><div class="insight-label">Features</div><div class="insight-sub">Demographic & financial attributes</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

elif current_page == "New Assessment":
    step_active = st.session_state.step
    steps = ["Applicant", "Loan", "Result"]
    st.markdown('<div class="content-section" style="border:none;padding-top:0;">', unsafe_allow_html=True)

    st.markdown(f"""
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.75rem;">
        <div><div style="font-size:11px;color:#94a3b8;font-weight:500;text-transform:uppercase;letter-spacing:0.05em;">Step {step_active} of 3</div><div class="section-title" style="margin:0;">Credit Assessment</div></div>
        <div class="stepper-row" style="margin:0;padding:0;">
            <div class="step-dot {'active' if step_active >= 1 else ''}"></div>
            <div class="step-line {'active' if step_active >= 2 else ''}"></div>
            <div class="step-dot {'active' if step_active >= 2 else ''}"></div>
            <div class="step-line {'active' if step_active >= 3 else ''}"></div>
            <div class="step-dot {'active' if step_active >= 3 else ''}"></div>
            <div class="stepper-labels" style="margin-left:10px;">
                {''.join(f'<div class="step-label-item {"active" if step_active >= i+1 else ""}">{s}</div>' + ('<span style="color:#d1d5db;font-size:10px;margin:0 4px;">/</span>' if i < 2 else '') for i, s in enumerate(steps))}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if step_active == 1:
        st.markdown('<div class="form-section"><div class="section-title" style="font-size:15px;">Applicant Information</div><div class="section-sub">Profile details for credit evaluation.</div>', unsafe_allow_html=True)
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        sex = st.selectbox("Sex", ["male", "female"])
        job_label = st.selectbox("Job Category", ["Unskilled", "Resident Worker", "Skilled", "Highly Skilled"], index=2)
        job_value = {"Unskilled": 0, "Resident Worker": 1, "Skilled": 2, "Highly Skilled": 3}[job_label]
        col_a, col_b = st.columns(2)
        with col_a: housing = st.selectbox("Housing Type", ["own", "rent", "free"])
        with col_b: saving = st.selectbox("Saving Account", ["little", "moderate", "quite rich", "rich", "Unknown"])
        checking = st.selectbox("Checking Account", ["little", "moderate", "rich", "Unknown"])
        st.markdown('</div>', unsafe_allow_html=True)
        if st.button("Continue to Loan", use_container_width=True):
            st.session_state.form_data.update({"Age": age, "Sex": sex, "Job": job_value, "Housing": housing, "Saving accounts": saving, "Checking account": checking})
            st.session_state.step = 2
            st.rerun()

    elif step_active == 2:
        st.markdown('<div class="form-section"><div class="section-title" style="font-size:15px;">Loan Details</div><div class="section-sub">Credit terms for review.</div>', unsafe_allow_html=True)
        credit_amount = st.number_input("Requested Amount ($)", min_value=100, max_value=20000, value=3000, step=100)
        duration = st.number_input("Duration (Months)", min_value=4, max_value=72, value=24, step=1)
        purpose = st.selectbox("Purpose", ["radio/TV", "education", "furniture/equipment", "car", "business", "repairs", "vacation/others"])
        st.markdown('</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Back", use_container_width=True):
                st.session_state.step = 1; st.rerun()
        with c2:
            if st.button("Review Result", use_container_width=True):
                st.session_state.form_data.update({"Credit amount": credit_amount, "Duration": duration, "Purpose": purpose})
                st.session_state.step = 3; st.rerun()

    elif step_active == 3:
        if assets is None:
            st.error("Model artifact not found. Run `python model.py` first.")
        else:
            data = st.session_state.form_data
            r = run_prediction(data, assets)
            st.markdown(f"""
            <div class="result-block">
                <div class="result-banner">
                    <div>
                        <div class="result-decision">{r['decision']}</div>
                        <div class="result-summary">{r['summary']}</div>
                    </div>
                    <div class="status-badge {r['decision'].lower()}">{r['decision']}</div>
                </div>
                <div class="result-grid">
                    <div class="stat-cell"><div class="stat-label">Risk Level</div><div class="stat-value">{r['risk_level']}</div></div>
                    <div class="stat-cell"><div class="stat-label">Good Credit</div><div class="stat-value">{r['good_prob']:.1%}</div></div>
                    <div class="stat-cell"><div class="stat-label">Bad Credit</div><div class="stat-value">{r['bad_prob']:.1%}</div></div>
                    <div class="stat-cell"><div class="stat-label">Confidence</div><div class="stat-value">{r['confidence']:.0f}%</div></div>
                </div>
                <div class="result-bottom">
                    <div class="prob-section">
                        <div class="section-title">Probabilities</div>
                        <div class="prob-row"><span>Good Credit</span><span>{r['good_prob']:.1%}</span></div>
                        <div class="prob-bar"><div style="width:{r['good_prob']*100:.1f}%;background:linear-gradient(90deg,#6366f1,#818cf8);"></div></div>
                        <div class="prob-row"><span>Bad Credit</span><span>{r['bad_prob']:.1%}</span></div>
                        <div class="prob-bar"><div style="width:{r['bad_prob']*100:.1f}%;background:linear-gradient(90deg,#ef4444,#f87171);"></div></div>
                    </div>
                    <div class="rec-box">
                        <div class="rec-label">Recommendation</div>
                        <div class="rec-value">{r['recommendation']}</div>
                        <div class="rec-sub">Based on Random Forest probability outputs from the trained classifier.</div>
                    </div>
                </div>
                <div class="reason-row">
                    <div class="reason-box"><div class="section-title">Positive Factors</div><ul class="factor-list green">{''.join(f'<li>{f}</li>' for f in r['positive_factors'])}</ul></div>
                    <div class="reason-box"><div class="section-title">Risk Factors</div><ul class="factor-list red">{''.join(f'<li>{f}</li>' for f in r['risk_factors'])}</ul></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        st.button("+ New Assessment", on_click=reset_assessment, use_container_width=True)

elif current_page == "Model Comparison":
    st.markdown('<div class="section-title">Model Comparison</div><div class="section-sub">Validation performance from the trained model artifact.</div>', unsafe_allow_html=True)
    lr_m = MODEL_COMPARISON_VALUES['Logistic Regression']
    rf_m = MODEL_COMPARISON_VALUES['Random Forest']
    champ = "Random Forest" if rf_m['Accuracy'] >= lr_m['Accuracy'] else "Logistic Regression"
    champ_acc = MODEL_COMPARISON_VALUES[champ]['Accuracy']
    lr_acc, rf_acc = lr_m['Accuracy'], rf_m['Accuracy']

    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:1.25rem;padding:0.75rem 1rem;background:white;border:1px solid #e2e8f0;border-radius:10px;">
        <span style="background:#eef2ff;color:#6366f1;padding:2px 10px;border-radius:999px;font-size:11px;font-weight:600;">Champion</span>
        <span style="font-weight:600;font-size:14px;">{champ}</span>
        <span style="font-size:13px;color:#64748b;">— validation accuracy {champ_acc:.2%}</span>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="model-card"><div class="mc-label">Logistic Regression</div><div class="mc-acc">{lr_acc:.1%}</div><div class="mc-sub">Validation accuracy</div><div class="badge-row"><span class="badge">ROC-AUC: {lr_m["ROC-AUC"]:.2f}</span><span class="badge">F1: {lr_m["F1"]:.2f}</span></div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="model-card"><div class="mc-label">Random Forest</div><div class="mc-acc">{rf_acc:.1%}</div><div class="mc-sub">Validation accuracy</div><div class="badge-row"><span class="badge">ROC-AUC: {rf_m["ROC-AUC"]:.2f}</span><span class="badge">F1: {rf_m["F1"]:.2f}</span></div></div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div style="background:white;border:1px solid #e2e8f0;border-radius:10px;padding:1rem 1.25rem;margin-bottom:1.25rem;">
        <div style="font-size:14px;font-weight:600;margin-bottom:0.75rem;">Detailed Metrics</div>
        <table class="comp-table">
            <thead><tr><th>Metric</th><th>Logistic Regression</th><th>Random Forest</th></tr></thead>
            <tbody>
                <tr><td>Accuracy</td><td>{lr_m['Accuracy']:.2%}</td><td>{rf_m['Accuracy']:.2%}</td></tr>
                <tr><td>F1 Score</td><td>{lr_m['F1']:.2f}</td><td>{rf_m['F1']:.2f}</td></tr>
                <tr><td>ROC-AUC</td><td>{lr_m['ROC-AUC']:.2f}</td><td>{rf_m['ROC-AUC']:.2f}</td></tr>
                <tr><td>Low Risk Precision</td><td>{lr_m['Low Risk']['precision']:.2f}</td><td>{rf_m['Low Risk']['precision']:.2f}</td></tr>
                <tr><td>High Risk Precision</td><td>{lr_m['High Risk']['precision']:.2f}</td><td>{rf_m['High Risk']['precision']:.2f}</td></tr>
                <tr><td>Low Risk Recall</td><td>{lr_m['Low Risk']['recall']:.2f}</td><td>{rf_m['Low Risk']['recall']:.2f}</td></tr>
                <tr><td>High Risk Recall</td><td>{lr_m['High Risk']['recall']:.2f}</td><td>{rf_m['High Risk']['recall']:.2f}</td></tr>
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    lr_report = """LOGISTIC REGRESSION CLASSIFICATION REPORT
              precision    recall  f1-score   support
    Low Risk       0.78      0.89      0.83       140
   High Risk       0.62      0.40      0.48        60
    accuracy                           0.74       200
   macro avg       0.70      0.65      0.66       200
weighted avg       0.73      0.74      0.73       200
"""
    rf_report = """RANDOM FOREST CLASSIFICATION REPORT
              precision    recall  f1-score   support
    Low Risk       0.76      0.94      0.84       140
   High Risk       0.68      0.32      0.43        60
    accuracy                           0.75       200
   macro avg       0.72      0.63      0.64       200
weighted avg       0.74      0.75      0.72       200
"""
    st.markdown("""
    <style>
    .report-tab-wrap {
        display: flex; gap: 1px; margin-bottom: 0.75rem; background: #e2e8f0; border-radius: 10px; overflow: hidden; border: 1px solid #e2e8f0;
    }
    .report-tab-wrap > div {
        flex: 1; text-align: center; padding: 10px 16px; font-size: 13px; font-weight: 600; cursor: default; transition: all 0.2s;
    }
    .report-tab-wrap > div.active-lr {
        background: #6366f1; color: white;
    }
    .report-tab-wrap > div.active-lr + div {
        background: white; color: #1e293b;
    }
    .report-tab-wrap > div.active-rf {
        background: #06b6d4; color: white;
    }
    .report-tab-wrap > div.active-rf + div {
        background: white; color: #1e293b;
    }
    .report-tab-wrap > div:first-child { border-right: none; }
    .report-tab-wrap > div:last-child { border-left: none; }
    .report-card-wrap {
        display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;
    }
    .report-card {
        background: white; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.04); transition: box-shadow 0.2s;
    }
    .report-card:hover {
        box-shadow: 0 4px 16px rgba(0,0,0,0.06);
    }
    .report-card-head {
        padding: 10px 16px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #f1f5f9;
    }
    .report-card-head .name {
        font-size: 14px; font-weight: 700; color: #1e293b;
    }
    .report-card-head .acc-badge {
        font-size: 11px; font-weight: 600; padding: 2px 10px; border-radius: 999px; 
    }
    .report-card-head .acc-badge.lr-badge {
        background: #eef2ff; color: #6366f1;
    }
    .report-card-head .acc-badge.rf-badge {
        background: #ecfeff; color: #06b6d4;
    }
    .report-card-body {
        padding: 12px 16px;
        font-family: 'SF Mono', 'Consolas', monospace;
        font-size: 12px;
        line-height: 1.7;
        white-space: pre;
        overflow-x: auto;
        color: #1e293b;
    }
    .report-card-body .hl-row {
        background: #f8fafc; display: block; border-radius: 3px;
    }
    </style>
    
    """, unsafe_allow_html=True)

else:
    st.markdown('<div class="section-title">About CreditScope</div><div class="section-sub">AI-powered credit risk assessment built with Streamlit and scikit-learn.</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="about-grid">
        <div>
            <div class="about-section" style="margin-bottom:1rem;">
                <div style="font-size:15px;font-weight:600;margin-bottom:0.75rem;">What's Inside</div>
                <ul>
                    <li><strong>Interactive Dashboard</strong> — KPIs, charts, and dataset overview.</li>
                    <li><strong>Guided Assessment</strong> — Three-step wizard for credit evaluation.</li>
                    <li><strong>Model Comparison</strong> — Side-by-side classifier metrics.</li>
                    <li><strong>Explainable Decisions</strong> — Probabilities with factor breakdowns.</li>
                </ul>
            </div>
            <div class="about-section">
                <div style="font-size:15px;font-weight:600;margin-bottom:0.75rem;">Tech Stack</div>
                <div class="tech-stack"><span>Python 3.10+</span><span>Streamlit</span><span>scikit-learn</span><span>pandas</span><span>Altair</span><span>Pickle</span></div>
            </div>
        </div>
        <div class="brand-card">
            <div class="brand-logo">CS</div>
            <div class="brand-name">CreditScope</div>
            <div class="brand-version">v1.0.0</div>
            <hr style="border-color:#e2e8f0;margin:0.75rem 0;">
            <div style="font-size:12px;color:#64748b;">AI Credit Risk Engine</div>
        </div>
    </div>
    """, unsafe_allow_html=True)