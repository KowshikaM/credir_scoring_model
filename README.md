# 🏦 CreditScope — Credit Risk Assessment Platform

CreditScope is a Streamlit-based loan underwriting application that evaluates credit applicants using a machine learning-informed scoring workflow. The app guides users through a multi-step assessment, then displays a risk decision, model comparison metrics, and a rich diagnostic summary.

## 📌 Project Description

- Built with **Streamlit** for an interactive web UI.
- Includes a **multi-step assessment wizard** for applicant profile, loan exposure, and risk diagnostics.
- Implements **custom UI styling**, dark sidebar theming, and responsive dashboard cards.
- Provides **risk decision output**, score breakdown, probability bounds, and feature-level risk/support factors.
- Uses a **model comparison section** to compare Logistic Regression and Random Forest performance values.

## 🧩 Key Features

- Multi-page navigation: Dashboard, New Assessment, Model Comparison, About
- Interactive input forms with custom styling
- Approval / decline decision logic with risk tier and certainty values
- Plotly charts for model performance and probability visualization
- Clean, modern UI with a dark sidebar and stylized content cards

## 🚀 Setup and Usage

1. Create and activate a Python virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit app:
   ```bash
   python -m streamlit run app.py
   ```

4. Open the displayed local URL in your browser.

## 🧾 Files Included

- `app.py` — main Streamlit application entrypoint and UI logic
- `model.py` — model artifact building and training logic
- `prediction.py` — credit scoring prediction helper
- `german_credit_data (3).csv` — dataset source used for dashboard metrics
- `requirements.txt` — Python package dependencies
- `artifacts/` — serialized model artifacts and supporting files

## � Folder Structure

```text
claysys_project/
├─ app.py
├─ model.py
├─ prediction.py
├─ README.md
├─ requirements.txt
├─ german_credit_data (3).csv
└─ artifacts/
   └─ credit_model.pkl  # example serialized model artifact
```

## �🛠️ Dependencies

The project depends on the following libraries:

- streamlit
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

Install all dependencies with:
```bash
pip install -r requirements.txt
```

## 💡 Solution Approach

The app is structured around a guided assessment workflow:

1. **User input collection** — applicant demographics, housing, employment, credit request, and loan duration.
2. **Risk scoring** — a decision function evaluates inputs and assigns a risk tier.
3. **Decision display** — the app renders an approval/decline summary, solvency score, default risk, and certainty.
4. **Model comparison** — compares sample validation metrics for Logistic Regression and Random Forest.
5. **User experience** — custom CSS provides consistent styling, a dark sidebar, and readable form inputs.

## ✅ Notes

- Ensure `plotly` is installed to render the interactive charts.
- The app currently uses the bundled dataset and model artifact logic for demonstration.
- If you encounter import errors, verify the virtual environment is active and dependencies are installed.
