import os
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = "../datasets/asl_signs_full"
train_df = pd.read_csv(os.path.join(BASE_DIR, "train.csv"))

BASIC_WORDS = [
    "help", "eat", "drink", "water", "want", "need", "go", "come",
    "stop", "home", "family", "friend", "work", "school", "book",
    "time", "day", "night", "good", "bad", "hot", "cold", "happy", "sad"
]

SEQ_LEN = 30
subset = train_df[train_df["sign"].isin(BASIC_WORDS)].copy()
classes = sorted(subset["sign"].unique())
label_to_id = {c: i for i, c in enumerate(classes)}

def parse_parquet_sequence(parquet_path):
    df = pd.read_parquet(parquet_path, columns=["frame", "type", "landmark_index", "x", "y"])
    hands = df[df["type"].isin(["left_hand", "right_hand"])]
    if hands.empty:
        return None
    frames = sorted(hands["frame"].unique())
    indices = np.linspace(0, len(frames) - 1, SEQ_LEN).astype(int)

    seq = []
    for idx in indices:
        f_df = hands[hands["frame"] == frames[idx]]
        vec = np.zeros((42, 2), dtype=np.float32)
        for _, r in f_df[f_df["type"] == "left_hand"].iterrows():
            vec[int(r["landmark_index"])] = [r["x"], r["y"]]
        for _, r in f_df[f_df["type"] == "right_hand"].iterrows():
            vec[21 + int(r["landmark_index"])] = [r["x"], r["y"]]
        vec = np.nan_to_num(vec, nan=0.0)

        for offset in (0, 21):
            hand = vec[offset:offset + 21]
            if np.any(hand):
                hand = hand - hand[0]
                max_v = np.max(np.abs(hand)) or 1.0
                vec[offset:offset + 21] = hand / max_v
        seq.append(vec.flatten())
    return np.array(seq, dtype=np.float32).flatten()

X, y = [], []
print(f"Processing {len(subset)} word sequences across {len(classes)} basic words...")
for _, row in subset.iterrows():
    p = os.path.join(BASE_DIR, row["path"])
    if os.path.exists(p):
        feat = parse_parquet_sequence(p)
        if feat is not None:
            X.append(feat)
            y.append(label_to_id[row["sign"]])

X, y = np.array(X), np.array(y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(512, 256, 128), activation="relu", alpha=0.001, max_iter=400, early_stopping=True, random_state=42)
)
model.fit(X_train, y_train)

print(f"\nPhase 2 (Basic Words) Accuracy: {accuracy_score(y_test, model.predict(X_test)) * 100:.2f}%")
print(classification_report(y_test, model.predict(X_test), target_names=classes))

with open("../models/words_model.pkl", "wb") as f:
    pickle.dump({"model": model, "labels": classes, "seq_len": SEQ_LEN}, f)
print("Saved ../models/words_model.pkl")