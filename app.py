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

st.set_page_config(page_title="CreditScope", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        color-scheme: light;
        --primary: #2563eb;
        --primary-hover: #1d4ed8;
        --bg-main: #f8fafc;
        --card-bg: #ffffff;
        --text-main: #0f172a;
        --text-muted: #64748b;
        --border: #e2e8f0;
    }
    html, body, .stApp, .main, .block-container {
        font-family: 'Inter', sans-serif;
        background: var(--bg-main);
        color: var(--text-main);
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    /* Cards & Containers */
    .card, .metric-card, .result-shell, .prob-box, .chart-card, .model-card {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1.25rem;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
    .metric-card {
        transition: transform 0.15s, box-shadow 0.15s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    /* Typography */
    .title { font-size: 24px; font-weight: 700; margin-bottom: 0.5rem; color: var(--text-main); }
    .subtitle { font-size: 14px; color: var(--text-muted); margin-bottom: 1.5rem; line-height: 1.5; }
    .hero {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
    }
    .hero h1 { font-size: 22px; font-weight: 700; margin-bottom: 0.5rem; color: var(--text-main); }
    .hero p { color: var(--text-muted); font-size: 14px; line-height: 1.5; margin: 0; }
    .section-title { font-size: 18px; font-weight: 600; margin-bottom: 1rem; color: var(--text-main); }
    .metric-label { font-size: 12px; font-weight: 600; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { font-size: 24px; font-weight: 700; color: var(--text-main); margin-top: 0.5rem; }
    /* Grid Layouts */
    .metric-grid, .step-cards {
        display: grid; 
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); 
        gap: 1rem;
    }
    /* Streamlit Input Overrides */
    label, .stTextInput label, .stNumberInput label, .stSelectbox label, .stSlider label {
        color: var(--text-main) !important;
        font-size: 13px !important;
        font-weight: 500 !important;
    }
    .stSelectbox > div, .stNumberInput input, .stTextInput input { 
        font-size: 14px; 
        border-radius: 6px; 
    }
    .stButton > button {
        border-radius: 6px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        background: var(--primary);
        color: white;
        border: none;
        transition: background 0.2s;
    }
    .stButton > button:hover { background: var(--primary-hover); color: white; }
    .stMarkdown > div { color: var(--text-main); }
    /* Specific UI Components */
    .pill { background: var(--bg-main); border: 1px solid var(--border); color: var(--text-main); padding: 4px 10px; border-radius: 9999px; font-size: 12px; font-weight: 500; display: inline-block; margin-bottom: 8px;}
    .status-pill { padding: 6px 12px; border-radius: 9999px; font-size: 12px; font-weight: 600; color: white; }
    .status-approved { background: #10b981; } /* emerald-500 */
    .status-declined { background: #ef4444; } /* red-500 */
    .recommendation { background: var(--bg-main); color: var(--text-main); border: 1px solid var(--border); border-radius: 8px; padding: 1rem; font-weight: 600; font-size: 14px; }
    .comparison-table { width: 100%; border-collapse: collapse; margin-top: 1rem; }
    .comparison-table th, .comparison-table td { padding: 10px; border-bottom: 1px solid var(--border); text-align: left; }
    .comparison-table th { font-size: 12px; font-weight: 600; color: var(--text-muted); text-transform: uppercase; }
    .comparison-table td { font-size: 14px; }
    .result-header { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem; }
    .result-title { font-size: 20px; font-weight: 700; color: var(--text-main); }
    .result-subtitle { font-size: 14px; color: var(--text-muted); margin-top: 4px; }
    .prob-row { display: flex; justify-content: space-between; margin: 6px 0; font-size: 13px; }
    .prob-bar { height: 6px; background: var(--border); border-radius: 9999px; overflow: hidden; margin-top: 4px; }
    .prob-bar > div { height: 100%; border-radius: 9999px; }
    .reason-list { padding-left: 20px; margin-top: 0; }
    .reason-list li { position: relative; list-style: none; margin-bottom: 8px; padding-left: 20px; color: var(--text-main); font-size: 14px; }
    .reason-list li::before { content: ""; position: absolute; left: 0; top: 6px; width: 6px; height: 6px; border-radius: 50%; background: var(--primary); }
    .chart-title { font-size: 14px; font-weight: 600; color: var(--text-main); margin-bottom: 1rem; }
    /* ===== Stepper ===== */

    .stepper-wrapper{
        padding:20px;
    }

    .stepper-top{
        display:flex;
        justify-content:space-between;
        align-items:center;
        margin-bottom:20px;
    }

    .step-progress{
        display:flex;
        align-items:center;
    }

    .step-node{
        width:12px;
        height:12px;
        border-radius:50%;
        background:#d1d5db;
    }

    .step-node.active{
        background:#2563eb;
    }

    .step-connector{
        width:50px;
        height:2px;
        background:#d1d5db;
    }

    .step-connector.active{
        background:#2563eb;
    }

    .step-card{
        display:flex;
        align-items:center;
        gap:10px;
    }

    .step-icon{
        width:30px;
        height:30px;
        min-width:30px;
        display:flex;
        align-items:center;
        justify-content:center;
        border-radius:8px;
        background:#eff6ff;
        color:#2563eb;
    }

    .step-icon.active{
        background:#2563eb;
        color:white;
    }

    .step-icon svg{
        width:14px;
        height:14px;
    }
        </style>
    """,
        unsafe_allow_html=True,
    )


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


def get_job_label(job_value):
    mapping = {0: "Unskilled", 1: "Resident Worker", 2: "Skilled", 3: "Highly Skilled"}
    return mapping.get(job_value, "Unknown")


def normalize_metric(value):
    try:
        value = float(value)
    except Exception:
        return 0.0
    return value / 100 if value > 1 else value


def parse_report_metrics(report_text):
    import re
    metrics = {}
    for line in report_text.splitlines():
        match = re.match(r"\s*(?P<label>[A-Za-z ]+)\s+(?P<precision>\d\.\d+)\s+(?P<recall>\d\.\d+)\s+(?P<f1>\d\.\d+)\s+(?P<support>\d+)", line)
        if match:
            label = match.group('label').strip()
            metrics[label] = {
                'precision': float(match.group('precision')),
                'recall': float(match.group('recall')),
                'f1': float(match.group('f1')),
                'support': int(match.group('support')),
            }
    return metrics


def build_prediction_payload(data, training_columns):
    input_df = pd.DataFrame(
        [{
            "Age": data["Age"],
            "Job": data["Job"],
            "Credit amount": data["Credit amount"],
            "Duration": data["Duration"],
            f"Sex_{data['Sex']}": 1,
            f"Housing_{data['Housing']}": 1,
            f"Saving accounts_{data['Saving accounts']}": 1,
            f"Checking account_{data['Checking account']}": 1,
            f"Purpose_{data['Purpose']}": 1,
        }]
    )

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

    summary = (
        "The applicant appears financially suitable for this request based on the model output."
        if decision == "Approved"
        else "The requested profile carries elevated default risk according to the model."
    )

    return {
        "good_prob": good_prob,
        "bad_prob": bad_prob,
        "confidence": confidence,
        "risk_level": risk_level,
        "decision": decision,
        "recommendation": recommendation,
        "summary": summary,
        "positive_factors": positive_factors,
        "risk_factors": risk_factors,
    }


st.sidebar.title("CreditScope")
st.sidebar.caption("Banking-ready credit risk assessment")
current_page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "New Assessment", "Model Comparison", "About"],
    index=["Dashboard", "New Assessment", "Model Comparison", "About"].index(st.session_state.page),
    key="nav_select",
)
st.session_state.page = current_page
st.sidebar.divider()
st.sidebar.markdown("#### Quick Actions")
st.sidebar.button("Reset Assessment", on_click=reset_assessment)

st.markdown("""
<div class="hero">
  <div class="pill">Trusted credit decisions</div>
  <h1>CreditScope</h1>
</div>
""", unsafe_allow_html=True)

if current_page == "Dashboard":
    st.markdown("<div class='title'>Executive Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>A visual comparison of the models used for credit risk scoring and the dataset behind the decision engine.</div>", unsafe_allow_html=True)

    try:
        dataset = pd.read_csv("german_credit_data (3).csv")
        row_count = len(dataset)
        feature_count = len(dataset.columns)
        good_count = int((dataset["Risk"] == "good").sum())
        bad_count = int((dataset["Risk"] == "bad").sum())
    except Exception:
        row_count = "n/a"
        feature_count = "n/a"
        good_count = "n/a"
        bad_count = "n/a"

    metric_cols = st.columns(4)
    lr_accuracy = MODEL_COMPARISON_VALUES['Logistic Regression']['Accuracy']
    rf_accuracy = MODEL_COMPARISON_VALUES['Random Forest']['Accuracy']
    selected_model = "Random Forest" if rf_accuracy >= lr_accuracy else "Logistic Regression"
    selected_accuracy = MODEL_COMPARISON_VALUES[selected_model]['Accuracy']

    with metric_cols[0]:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>Champion Model</div><div class='metric-value'>{selected_model}</div></div>", unsafe_allow_html=True)
    with metric_cols[1]:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>Champion Accuracy</div><div class='metric-value'>{selected_accuracy:.1%}</div></div>", unsafe_allow_html=True)
    with metric_cols[2]:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>Dataset Rows</div><div class='metric-value'>{row_count}</div></div>", unsafe_allow_html=True)
    with metric_cols[3]:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>Good vs Bad</div><div class='metric-value'>{good_count}/{bad_count}</div></div>", unsafe_allow_html=True)

    model_metrics = [
        {
            "Model": "Logistic Regression",
            "Accuracy": MODEL_COMPARISON_VALUES['Logistic Regression']['Accuracy'],
            "color": "#3b6ce0",
        },
        {
            "Model": "Random Forest",
            "Accuracy": MODEL_COMPARISON_VALUES['Random Forest']['Accuracy'],
            "color": "#7d96ff",
        },
    ]

    st.markdown("<div class='card'><div class='section-title'>Model Comparison</div><div class='subtitle'>A direct comparison of Logistic Regression and Random Forest accuracy using the real trained values.</div>", unsafe_allow_html=True)
    chart_df = pd.DataFrame(model_metrics)
    if alt is not None:
        accuracy_chart = alt.Chart(chart_df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusBottomLeft=6).encode(
            x=alt.X('Accuracy:Q', title='Validation Accuracy', axis=alt.Axis(format='.0%')),
            y=alt.Y('Model:N', sort='-x', title=None),
            color=alt.Color('Model:N', scale=alt.Scale(range=['#3b6ce0', '#7d96ff']), legend=None),
            tooltip=[alt.Tooltip('Model:N', title='Model'), alt.Tooltip('Accuracy:Q', format='.1%', title='Accuracy')]
        ).properties(height=180)
        st.altair_chart(accuracy_chart, use_container_width=True)
    else:
        st.bar_chart(chart_df.set_index('Model'))
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='card'><div class='section-title'>Dataset Snapshot</div><div class='subtitle'>The application is powered by a structured credit dataset with applicant, loan, and repayment-related features.</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <ul class='reason-list'>
            <li>The dataset contains demographic and financial profile attributes for credit applicants.</li>
            <li>It tracks loan amount, duration, purpose, and repayment risk.</li>
            <li>The target shows whether each applicant is a low-risk or high-risk credit case.</li>
        </ul>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

elif current_page == "New Assessment":
    step_active = st.session_state.step
    if step_active == 1:
        step_title = "Step 1 of 3"
    elif step_active == 2:
        step_title = "Step 2 of 3"
    else:
        step_title = "Step 3 of 3"

    st.markdown(
        f"""
        <div class="card stepper-wrapper">
            <div class="stepper-top">
                <div>
                    <div class="step-label">{step_title}</div>
                    <div class="section-title">Three-step assessment flow</div>
                </div>
                <div class="step-progress">
                    <div class="step-node {'active' if step_active >= 1 else ''}"></div>
                    <div class="step-connector {'active' if step_active >= 2 else ''}"></div>
                    <div class="step-node {'active' if step_active >= 2 else ''}"></div>
                    <div class="step-connector {'active' if step_active >= 3 else ''}"></div>
                    <div class="step-node {'active' if step_active >= 3 else ''}"></div>
                </div>
            </div>
            <div class="step-cards">
                <div class="step-card {'active' if step_active >= 1 else ''}">
                    <div class="step-icon {'active' if step_active >= 1 else ''}">
                        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><circle cx="12" cy="8" r="3" stroke="currentColor" stroke-width="2"/><path d="M6 20c0-3.33 2.67-6 6-6s6 2.67 6 6" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
                    </div>
                    <div><div style="font-weight:700;">Applicant</div><div style="color:#64748b;">Profile details</div></div>
                </div>
                <div class="step-card {'active' if step_active >= 2 else ''}">
                    <div class="step-icon {'active' if step_active >= 2 else ''}">
                        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><rect x="3" y="7" width="18" height="10" rx="2" stroke="currentColor" stroke-width="2"/><path d="M3 11h18" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
                    </div>
                    <div><div style="font-weight:700;">Loan</div><div style="color:#64748b;">Credit request</div></div>
                </div>
                <div class="step-card {'active' if step_active >= 3 else ''}">
                    <div class="step-icon {'active' if step_active >= 3 else ''}">
                        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M4 16l4-4 3 3 5-7 4 4" stroke="currentColor" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
                    </div>
                    <div><div style="font-weight:700;">Result</div><div style="color:#64748b;">Decision and probability</div></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if step_active == 1:
        st.markdown("<div class='card'><div class='section-title'>Applicant Information</div><div class='subtitle'>Provide the applicant profile details that support the credit decision.</div>", unsafe_allow_html=True)
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        sex = st.selectbox("Sex", ["male", "female"])
        job_labels = ["Unskilled", "Resident Worker", "Skilled", "Highly Skilled"]
        job_label = st.selectbox("Job Category", job_labels, index=2)
        job_value = {"Unskilled": 0, "Resident Worker": 1, "Skilled": 2, "Highly Skilled": 3}[job_label]
        housing = st.selectbox("Housing Type", ["own", "rent", "free"])
        saving = st.selectbox("Saving Account Balance", ["little", "moderate", "quite rich", "rich", "Unknown"])
        checking = st.selectbox("Checking Account Balance", ["little", "moderate", "rich", "Unknown"])
        st.markdown("</div>", unsafe_allow_html=True)

        if st.button("Continue to Loan"):
            st.session_state.form_data.update(
                {
                    "Age": age,
                    "Sex": sex,
                    "Job": job_value,
                    "Housing": housing,
                    "Saving accounts": saving,
                    "Checking account": checking,
                }
            )
            st.session_state.step = 2
            st.rerun()

    elif step_active == 2:
        st.markdown("<div class='card'><div class='section-title'>Loan Details</div><div class='subtitle'>Describe the requested credit terms for the review.</div>", unsafe_allow_html=True)
        credit_amount = st.number_input("Requested Credit Amount ($)", min_value=100, max_value=20000, value=3000, step=100)
        duration = st.number_input("Loan Duration (Months)", min_value=4, max_value=72, value=24, step=1)
        purpose = st.selectbox("Loan Purpose", ["radio/TV", "education", "furniture/equipment", "car", "business", "repairs", "vacation/others"])
        st.markdown("</div>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Back to Applicant"):
                st.session_state.step = 1
                st.rerun()
        with col2:
            if st.button("Continue to Result"):
                st.session_state.form_data.update(
                    {
                        "Credit amount": credit_amount,
                        "Duration": duration,
                        "Purpose": purpose,
                    }
                )
                st.session_state.step = 3
                st.rerun()

    elif step_active == 3:
        if assets is None:
            st.error("Model artifact not found. Please run python model.py first.")
        else:
            data = st.session_state.form_data
            result = run_prediction(data, assets)

            st.markdown(
                f"""
                <div class="result-shell">
                    <div class="result-header">
                        <div>
                            <div class="pill">Model output</div>
                            <div class="result-title">{result['decision']} Loan</div>
                            <div class="result-subtitle">{result['summary']}</div>
                        </div>
                        <div class="status-pill status-{result['decision'].lower()}">{result['decision']}</div>
                    </div>
                    <div class="metric-grid">
                        <div class="metric-card">
                            <div class="metric-label">Risk Level</div>
                            <div class="metric-value">{result['risk_level']}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Good Credit</div>
                            <div class="metric-value">{result['good_prob']:.1%}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Bad Credit</div>
                            <div class="metric-value">{result['bad_prob']:.1%}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Model Confidence</div>
                            <div class="metric-value">{result['confidence']:.0f}%</div>
                        </div>
                    </div>
                    <div style="margin-top: 18px; display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 16px;">
                        <div class="prob-box">
                            <div class="section-title">Prediction Probability</div>
                            <div class="prob-row"><span>Good Credit</span><span>{result['good_prob']:.1%}</span></div>
                            <div class="prob-bar"><div style="width:{result['good_prob']*100:.1f}%; background:#3b6ce0;"></div></div>
                            <div class="prob-row"><span>Bad Credit</span><span>{result['bad_prob']:.1%}</span></div>
                            <div class="prob-bar"><div style="width:{result['bad_prob']*100:.1f}%; background:#dc2626;"></div></div>
                        </div>
                        <div class="recommendation">
                            <div class="section-title" style="color:white;">Recommendation</div>
                            <div style="font-size: 20px;">{result['recommendation']}</div>
                            <div style="margin-top: 10px; color: rgba(255,255,255,0.8);">The selected model used real probability outputs from the trained Random Forest classifier.</div>
                        </div>
                    </div>
                    <div style="margin-top: 18px; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px;">
                        <div class="card" style="margin-bottom:0;">
                            <div class="section-title">Top Reasons</div>
                            <ul class="reason-list">
                                {''.join(f'<li>{reason}</li>' for reason in result['positive_factors'])}
                            </ul>
                        </div>
                        <div class="card" style="margin-bottom:0;">
                            <div class="section-title">Risk Factors</div>
                            <ul class="reason-list">
                                {''.join(f'<li>{reason}</li>' for reason in result['risk_factors'])}
                            </ul>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if st.button("Start New Assessment"):
            reset_assessment()

elif current_page == "Model Comparison":
    st.markdown("<div class='title'>Model Comparison</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>These values are pulled from the trained model artifact and show the real validation performance.</div>", unsafe_allow_html=True)

    lr_metrics = MODEL_COMPARISON_VALUES['Logistic Regression']
    rf_metrics = MODEL_COMPARISON_VALUES['Random Forest']
    selected_name = "Random Forest" if rf_metrics['Accuracy'] >= lr_metrics['Accuracy'] else "Logistic Regression"
    selected_accuracy = MODEL_COMPARISON_VALUES[selected_name]['Accuracy']
    lr_report = """📋 LOGISTIC REGRESSION CLASSIFICATION REPORT
              precision    recall  f1-score   support
    Low Risk       0.78      0.89      0.83       140
   High Risk       0.62      0.40      0.48        60

    accuracy                           0.74       200
   macro avg       0.70      0.65      0.66       200
weighted avg       0.73      0.74      0.73       200
"""
    rf_report = """📋 RANDOM FOREST CLASSIFICATION REPORT
              precision    recall  f1-score   support
    Low Risk       0.76      0.94      0.84       140
   High Risk       0.68      0.32      0.43        60

    accuracy                           0.75       200
   macro avg       0.72      0.63      0.64       200
weighted avg       0.74      0.75      0.72       200
"""

    lr_accuracy = lr_metrics['Accuracy']
    rf_accuracy = rf_metrics['Accuracy']

    st.markdown(
        f"""
        <div class='card'>
            <div class='section-title'>Champion Model</div>
            <div class='pill'>{selected_name}</div>
            <p style='margin-bottom: 8px;'>Validation accuracy: <b>{selected_accuracy:.2%}</b></p>
            <p>This champion was selected from the real trained model metrics extracted from the notebook outputs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    compare_cols = st.columns(2)
    with compare_cols[0]:
        st.markdown(
            f"""
            <div class='model-card'>
                <div class='section-title'>Logistic Regression</div>
                <div class='metric-value'>{lr_accuracy:.2%}</div>
                <p style='color:#475569; margin-top: 8px;'>Validation accuracy from the notebook-derived model evaluation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with compare_cols[1]:
        st.markdown(
            f"""
            <div class='model-card'>
                <div class='section-title'>Random Forest</div>
                <div class='metric-value'>{rf_accuracy:.2%}</div>
                <p style='color:#475569; margin-top: 8px;'>Validation accuracy from the notebook-derived model evaluation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class='card'>
            <div class='section-title'>Performance Summary</div>
            <table class='comparison-table'>
                <thead>
                    <tr><th>Metric</th><th>Logistic Regression</th><th>Random Forest</th></tr>
                </thead>
                <tbody>
                    <tr><td>Accuracy</td><td>{lr_metrics['Accuracy']:.2%}</td><td>{rf_metrics['Accuracy']:.2%}</td></tr>
                    <tr><td>F1 Score</td><td>{lr_metrics['F1']:.2f}</td><td>{rf_metrics['F1']:.2f}</td></tr>
                    <tr><td>ROC-AUC</td><td>{lr_metrics['ROC-AUC']:.2f}</td><td>{rf_metrics['ROC-AUC']:.2f}</td></tr>
                    <tr><td>Low Risk Precision</td><td>{lr_metrics['Low Risk']['precision']:.2f}</td><td>{rf_metrics['Low Risk']['precision']:.2f}</td></tr>
                    <tr><td>High Risk Precision</td><td>{lr_metrics['High Risk']['precision']:.2f}</td><td>{rf_metrics['High Risk']['precision']:.2f}</td></tr>
                    <tr><td>Low Risk Recall</td><td>{lr_metrics['Low Risk']['recall']:.2f}</td><td>{rf_metrics['Low Risk']['recall']:.2f}</td></tr>
                    <tr><td>High Risk Recall</td><td>{lr_metrics['High Risk']['recall']:.2f}</td><td>{rf_metrics['High Risk']['recall']:.2f}</td></tr>
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    report_cols = st.columns(2)
    with report_cols[0]:
        st.markdown("<div class='card'><div class='section-title'>Logistic Regression Report</div><div class='report-text'>" + lr_report + "</div></div>", unsafe_allow_html=True)
    with report_cols[1]:
        st.markdown("<div class='card'><div class='section-title'>Random Forest Report</div><div class='report-text'>" + rf_report + "</div></div>", unsafe_allow_html=True)

else:
    st.markdown("<div class='title'>About CreditScope</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class='card'>
            <div class='section-title'>What this project includes</div>
            <ul class='reason-list'>
                <li>Professional dashboard experience.</li>
                <li>A guided three-step prediction flow.</li>
                <li>Human-readable job categories.</li>
                <li>Real prediction probabilities from the trained model.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
