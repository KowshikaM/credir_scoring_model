import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

DATA_PATH = "german_credit_data (3).csv"
ARTIFACTS_DIR = "artifacts"
ARTIFACT_PATH = os.path.join(ARTIFACTS_DIR, "credit_model.pkl")


def build_model_artifacts(data_path=DATA_PATH, artifact_path=ARTIFACT_PATH):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing {data_path}. Please make sure the dataset is in the root directory.")

    df = pd.read_csv(data_path)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    df['Saving accounts'] = df['Saving accounts'].fillna('Unknown')
    df['Checking account'] = df['Checking account'].fillna('Unknown')
    df['Risk'] = df['Risk'].map({'good': 0, 'bad': 1})

    categorical_cols = ['Sex', 'Housing', 'Saving accounts', 'Checking account', 'Purpose']
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    X = df_encoded.drop(columns=['Risk'])
    y = df_encoded['Risk']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_scaled, y_train)
    lr_preds = lr_model.predict(X_test_scaled)
    lr_accuracy = accuracy_score(y_test, lr_preds)
    lr_report = classification_report(y_test, lr_preds, target_names=['Low Risk', 'High Risk'])

    rf_model = RandomForestClassifier(n_estimators=150, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    rf_preds = rf_model.predict(X_test_scaled)
    rf_accuracy = accuracy_score(y_test, rf_preds)
    rf_report = classification_report(y_test, rf_preds, target_names=['Low Risk', 'High Risk'])

    winner_name = "Random Forest" if rf_accuracy >= lr_accuracy else "Logistic Regression"
    best_model = rf_model if winner_name == "Random Forest" else lr_model

    print(f"✅ Model Training Complete. Logistic Regression Accuracy: {lr_accuracy:.2%}, Random Forest Accuracy: {rf_accuracy:.2%}")

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    artifacts = {
        'model': best_model,
        'scaler': scaler,
        'training_columns': list(X.columns),
        'needs_scaling': True,
        'winner_name': winner_name,
        'comparison_metrics': {
            'Logistic Regression': lr_accuracy,
            'Random Forest': rf_accuracy,
        },
        'comparison_reports': {
            'Logistic Regression': lr_report,
            'Random Forest': rf_report,
        },
        'feature_importances': rf_model.feature_importances_.tolist(),
    }

    with open(artifact_path, 'wb') as f:
        pickle.dump(artifacts, f, protocol=4)

    print(f"🚀 Model binary successfully saved to: {artifact_path}")
    return artifacts


if __name__ == '__main__':
    build_model_artifacts()