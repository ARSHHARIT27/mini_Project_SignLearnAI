import os
import cv2
import mediapipe as mp
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

DATA_DIR = "../datasets/asl_alphabet_raw/asl_alphabet_train/asl_alphabet_train"
MAX_IMAGES_PER_CLASS = 600

mp_hands = mp.solutions.hands

def extract_normalized_landmarks(image_bgr, hands):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)    
    results = hands.process(rgb)
    if not results.multi_hand_landmarks:
        return None
    hand_lms = results.multi_hand_landmarks[0]
    pts = np.array([[lm.x, lm.y] for lm in hand_lms.landmark], dtype=np.float32)
    pts = pts - pts[0]
    max_val = np.max(np.abs(pts)) or 1.0
    return (pts / max_val).flatten()

X, y = [], []
raw_classes = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d)) and d.lower() != "nothing"
])

valid_classes = []
print(f"Extracting MediaPipe landmarks for {len(raw_classes)} classes (0-9, A-Z, space, del)...")

with mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.4) as hands:
    for cls_name in raw_classes:
        cls_folder = os.path.join(DATA_DIR, cls_name)
        files = os.listdir(cls_folder)[:MAX_IMAGES_PER_CLASS]
        cls_vecs = []
        for fname in files:
            img = cv2.imread(os.path.join(cls_folder, fname))
            if img is None:
                continue
            vec = extract_normalized_landmarks(img, hands)
            if vec is not None:
                cls_vecs.append(vec)
        print(f"  Class '{cls_name}': extracted {len(cls_vecs)} valid hand poses")
        if len(cls_vecs) >= 5:
            cls_id = len(valid_classes)
            valid_classes.append(cls_name)
            X.extend(cls_vecs)
            y.extend([cls_id] * len(cls_vecs))

X, y = np.array(X), np.array(y)
np.savez_compressed("phase1_landmarks.npz", X=X, y=y, labels=valid_classes)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(256, 128, 64), activation="relu", max_iter=500, early_stopping=True, random_state=42)
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"\nPhase 1 (0-9 & A-Z) Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(classification_report(y_test, y_pred, labels=list(range(len(valid_classes))), target_names=valid_classes))

os.makedirs("../models", exist_ok=True)
with open("../models/alpha_num_model.pkl", "wb") as f:
    pickle.dump({"model": model, "labels": valid_classes}, f)
print("Saved ../models/alpha_num_model.pkl successfully!")
