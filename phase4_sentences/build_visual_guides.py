import os
import glob
import shutil
import json
import pandas as pd
import numpy as np

ALPHA_DST = "static/alpha_refs"
SIGNS_DIR = "../datasets/asl_signs_full"
os.makedirs(ALPHA_DST, exist_ok=True)

candidates = glob.glob("../datasets/**/A", recursive=True)
src_root = os.path.dirname(candidates[0]) if candidates else "../datasets/asl_alphabet_raw_train"

copied = 0
if os.path.exists(src_root):
    for name in sorted(os.listdir(src_root)):
        folder = os.path.join(src_root, name)
        if not os.path.isdir(folder) or name.lower() in ("nothing", "space", "del"):
            continue
        imgs = sorted([f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        if imgs:
            pick = imgs[min(10, len(imgs) - 1)]
            shutil.copy2(os.path.join(folder, pick), os.path.join(ALPHA_DST, f"{name.upper()}.jpg"))
            copied += 1

print(f"Copied {copied} reference photos to {ALPHA_DST}/")

TARGET_SIGNS = [
    "bad", "book", "drink", "go", "happy", "home", "hot", "night", "sad", "time", "water",
    "fine", "hello", "no", "please", "thankyou", "yes"
]

train_df = pd.read_csv(os.path.join(SIGNS_DIR, "train.csv"))
animations = {}

for sign in TARGET_SIGNS:
    rows = train_df[train_df["sign"] == sign]
    for _, row in rows.iterrows():
        p = os.path.join(SIGNS_DIR, row["path"])
        if not os.path.exists(p):
            continue
        df = pd.read_parquet(p, columns=["frame", "type", "landmark_index", "x", "y"])
        hands = df[df["type"].isin(["deft_hand", "left_hand", "right_hand"])]
        frames = sorted(hands["frame"].unique())
        if len(frames) < 18 or len(frames) > 75:
            continue

        indices = np.linspace(0, len(frames) - 1, 30).astype(int)
        seq_frames = []
        valid_frames = 0

        for idx in indices:
            f_df = df[df["frame"] == frames[idx]]
            frame_obj = {"lh": [], "rh": [], "pose": {}}

            for p_idx in (0, 11, 12):
                prow = f_df[(f_df["type"] == "pose") & (f_df["landmark_index"] == p_idx)]
                if not prow.empty and not np.isnan(prow.iloc[0]["x"]):
                    frame_obj["pose"][str(p_idx)] = [round(float(prow.iloc[0]["x"]), 4), round(float(prow.iloc[0]["y"]), 4)]

            for hand_type, key in (("left_hand", "lh"), ("right_hand", "rh")):
                h_df = f_df[f_df["type"] == hand_type].sort_values("landmark_index")
                if len(h_df) == 21 and not h_df["x"].isna().any():
                    frame_obj[key] = [[round(float(r["x"]), 4), round(float(r["y"]), 4)] for _, r in h_df.iterrows()]

            if frame_obj["lh"] or frame_obj["rh"]:
                valid_frames += 1
            seq_frames.append(frame_obj)

        if valid_frames >= 24:
            animations[sign] = seq_frames
            print(f"  Extracted motion demo for '{sign}'")
            break

with open("static/sign_animations.json", "w") as f:
    json.dump(animations, f)

print(f"Saved static/sign_animations.json with {len(animations)} animated signs!")
