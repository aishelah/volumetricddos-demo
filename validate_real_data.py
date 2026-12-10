import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np

df = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
df.columns = df.columns.str.strip()

df["true_attack"] = df["Label"].str.strip().str.upper() != "BENIGN"

# Real, raw volumetric feature -- conceptually the same idea as your
# packet_rate feature across all three branches
feature = df["Total Fwd Packets"]

auc = roc_auc_score(df["true_attack"], feature)
print(f"ROC-AUC (Total Fwd Packets vs Label): {auc:.4f}")

# Find the best threshold via F1
best_thresh, best_f1 = 0, -1
for t in np.linspace(feature.min(), feature.max(), 300):
    pred = feature > t
    if pred.sum() == 0 or pred.sum() == len(pred):
        continue
    f1 = f1_score(df["true_attack"], pred)
    if f1 > best_f1:
        best_f1, best_thresh = f1, t

print(f"Best threshold: {best_thresh:.2f}  (F1: {best_f1:.4f})")
pred = feature > best_thresh
print(f"Accuracy:  {accuracy_score(df['true_attack'], pred):.4f}")
print(f"Precision: {precision_score(df['true_attack'], pred):.4f}")
print(f"Recall:    {recall_score(df['true_attack'], pred):.4f}")
print(f"Confusion matrix:\n{confusion_matrix(df['true_attack'], pred)}")