import pandas as pd

df = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
df.columns = df.columns.str.strip()
print("Columns:", df.columns.tolist())
print()
syn_col = [c for c in df.columns if "syn" in c.lower()]
ack_col = [c for c in df.columns if "ack" in c.lower() and "flag" in c.lower()]
label_col = [c for c in df.columns if "label" in c.lower()]
print("SYN-related columns:", syn_col)
print("ACK-flag columns:", ack_col)
print("Label column:", label_col)
if syn_col and ack_col:
    print(df[syn_col + ack_col].describe())
print(df[["Total Fwd Packets", "Total Backward Packets", "Flow Packets/s", "Flow Bytes/s"]].describe())