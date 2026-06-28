import pandas as pd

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


def make_prediction(data, model_assets):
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
