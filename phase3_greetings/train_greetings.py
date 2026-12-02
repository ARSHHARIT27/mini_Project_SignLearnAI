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

GREETING_WORDS = [
    "hello", "thankyou", "please", "sorry", "yes", "no", "iloveyou", "fine"
]

SEQ_LEN = 30
subset = train_df[train_df["sign"].isin(GREETING_WORDS)].copy()
classes = sorted(subset["sign"].unique())
label_to_id = {c: i for i, c in enumerate(classes)}

# MediaPipe Holistic pose indices: 0=Nose, 11=Left Shoulder, 12=Right Shoulder
POSE_INDICES = [0, 11, 12]

def parse_holistic_sequence(parquet_path):
    df = pd.read_parquet(parquet_path, columns=["frame", "type", "landmark_index", "x", "y"])
    hands = df[df["type"].isin(["left_hand", "right_hand"])]
    if hands.empty:
        return None
    frames = sorted(hands["frame"].unique())
    if len(frames) < 5:
        return None
    indices = np.linspace(0, len(frames) - 1, SEQ_LEN).astype(int)

    seq = []
    for idx in indices:
        f_df = df[df["frame"] == frames[idx]]
        
        pose_pts = np.zeros((3, 2), dtype=np.float32)
        for i, p_idx in enumerate(POSE_INDICES):
            row = f_df[(f_df["type"] == "pose") & (f_df["landmark_index"] == p_idx)]
            if not row.empty:
                pose_pts[i] = [row.iloc[0]["x"], row.iloc[0]["y"]]
        pose_pts = np.nan_to_num(pose_pts, nan=0.0)
        
        nose = pose_pts[0]
        shoulder_width = np.linalg.norm(pose_pts[1] - pose_pts[2])
        if shoulder_width < 1e-4:
            shoulder_width = 0.25

        vec = np.zeros((42, 2), dtype=np.float32)
        for _, r in f_df[f_df["type"] == "left_hand"].iterrows():
            vec[int(r["landmark_index"])] = [r["x"], r["y"]]
        for _, r in f_df[f_df["type"] == "right_hand"].iterrows():
            vec[21 + int(r["landmark_index"])] = [r["x"], r["y"]]
        vec = np.nan_to_num(vec, nan=0.0)

        rel_anchors = np.zeros((2, 2), dtype=np.float32)
        for h_i, offset in enumerate((0, 21)):
            hand = vec[offset:offset + 21]
            if np.any(hand):
                if np.any(nose):
                    rel_anchors[h_i] = (hand[0] - nose) / shoulder_width
                hand = hand - hand[0]
                max_v = np.max(np.abs(hand)) or 1.0
                vec[offset:offset + 21] = hand / max_v

        frame_feat = np.concatenate([vec.flatten(), rel_anchors.flatten()])
        seq.append(frame_feat)

    return np.array(seq, dtype=np.float32).flatten()

X, y = [], []
print(f"Processing {len(subset)} greeting sequences across {len(classes)} greetings: {classes}...")
for _, row in subset.iterrows():
    p = os.path.join(BASE_DIR, row["path"])
    if os.path.exists(p):
        feat = parse_holistic_sequence(p)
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

y_pred = model.predict(X_test)
print(f"\nPhase 3 (Greetings) Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(classification_report(y_test, y_pred, target_names=classes))

os.makedirs("../models", exist_ok=True)
with open("../models/greetings_model.pkl", "wb") as f:
    pickle.dump({"model": model, "labels": classes, "seq_len": SEQ_LEN, "uses_pose": True}, f)
print("Saved ../models/greetings_model.pkl successfully!")
