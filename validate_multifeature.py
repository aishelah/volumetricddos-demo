import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

df = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
df.columns = df.columns.str.strip()
df["true_attack"] = df["Label"].str.strip().str.upper() != "BENIGN"

features = ["Total Fwd Packets", "Total Backward Packets", "SYN Flag Count", "ACK Flag Count"]
X = df[features]
y = df["true_attack"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
probs = model.predict_proba(X_test)[:, 1]
preds = model.predict(X_test)

print(f"Multi-feature AUC:  {roc_auc_score(y_test, probs):.4f}")
print(f"Accuracy:  {accuracy_score(y_test, preds):.4f}")
print(f"Precision: {precision_score(y_test, preds):.4f}")
print(f"Recall:    {recall_score(y_test, preds):.4f}")
print(f"F1:        {f1_score(y_test, preds):.4f}")
print(f"Confusion matrix:\n{confusion_matrix(y_test, preds)}")
print(f"\nFeature coefficients (higher magnitude = more influence):")
for feat, coef in zip(features, model.coef_[0]):
    print(f"  {feat}: {coef:.6f}")

import xgboost as xgb
model = xgb.XGBClassifier(n_estimators=100, max_depth=4, eval_metric="logloss", random_state=1)
model.fit(X_train, y_train)
probs = model.predict_proba(X_test)[:, 1]
preds = model.predict(X_test)
print(f"XGBoost AUC: {roc_auc_score(y_test, probs):.4f}")