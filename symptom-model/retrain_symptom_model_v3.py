# retrain_symptom_model_v3.py
#
# Adds Logistic Regression to the comparison, and — critically — a sanity
# check that directly tests an obvious low-risk profile against an obvious
# high-risk profile before saving anything. If a model gets that backwards
# (like RandomForest just did), it's rejected even if its cross-validated
# recall number looked good on paper.

from ucimlrepo import fetch_ucirepo
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    raise SystemExit(
        "Run this first:\n  pip install imbalanced-learn --break-system-packages"
    )

print("Fetching UCI Cervical Cancer Risk Factors dataset...")
data = fetch_ucirepo(id=383)
df = data.data.features.apply(pd.to_numeric, errors="coerce")
y_binary = df["Biopsy"]

FEATURES = [
    "Age",
    "Num of pregnancies",
    "Smokes",
    "Hormonal Contraceptives",
    "IUD",
    "STDs",
    "STDs:HPV",
]
X = df[FEATURES].fillna(df[FEATURES].median())

X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
)

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Obvious low-risk and high-risk profiles — the exact ones you tested via curl
LOW_RISK = pd.DataFrame([{
    "Age": 20, "Num of pregnancies": 0, "Smokes": 0,
    "Hormonal Contraceptives": 0, "IUD": 0, "STDs": 0, "STDs:HPV": 0,
}])[FEATURES]
HIGH_RISK = pd.DataFrame([{
    "Age": 45, "Num of pregnancies": 3, "Smokes": 1,
    "Hormonal Contraceptives": 1, "IUD": 1, "STDs": 1, "STDs:HPV": 1,
}])[FEATURES]

candidates = {
    "RandomForest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42, max_depth=6
    ),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, random_state=42, max_depth=3
    ),
    "LogisticRegression": Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)),
    ]),
}

results = {}

for name, clf in candidates.items():
    clf.fit(X_train_res, y_train_res)
    proba_test = clf.predict_proba(X_test)[:, 1]
    y_pred = (proba_test >= 0.5).astype(int)

    low_score = clf.predict_proba(LOW_RISK)[0][1]
    high_score = clf.predict_proba(HIGH_RISK)[0][1]
    sane = high_score > low_score

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"Low-risk profile score:  {low_score:.3f}")
    print(f"High-risk profile score: {high_score:.3f}")
    print(f"Direction sane (high > low)? {'YES' if sane else 'NO -- REJECTED'}")

    results[name] = {"clf": clf, "sane": sane, "high_score": high_score, "low_score": low_score}

# Pick the model with the best separation (high - low), among only the sane ones
sane_models = {k: v for k, v in results.items() if v["sane"]}
if not sane_models:
    raise SystemExit("\nNo model passed the sanity check! Re-run or inspect data further before saving anything.")

best_name = max(sane_models, key=lambda k: sane_models[k]["high_score"] - sane_models[k]["low_score"])
best_clf = sane_models[best_name]["clf"]

print(f"\n>>> Saving {best_name} (passed sanity check, largest low-vs-high separation)")
joblib.dump(best_clf, "symptom_risk_model.pkl")
joblib.dump(FEATURES, "symptom_features.pkl")
print("Saved symptom_risk_model.pkl and symptom_features.pkl")