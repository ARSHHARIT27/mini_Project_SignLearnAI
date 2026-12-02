import os
import time
import threading
import pickle
import subprocess
from collections import deque, Counter
import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

app = Flask(__name__)

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))

with open(os.path.join(MODELS_DIR, "alpha_num_model.pkl"), "rb") as f:
    alpha_data = pickle.load(f)
with open(os.path.join(MODELS_DIR, "words_model.pkl"), "rb") as f:
    words_data = pickle.load(f)
with open(os.path.join(MODELS_DIR, "greetings_model.pkl"), "rb") as f:
    greetings_data = pickle.load(f)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

state = {
    "mode": "greetings",
    "paused": False,
    "sentence": [],
    "current_char_buffer": "",
    "live_prediction": "Waiting...",
    "confidence": 0.0,
    "buffer_fill": 0,
    "cooldown": 0
}

latest_jpeg = None
frame_lock = threading.Lock()
word_buffer = deque(maxlen=30)
greeting_buffer = deque(maxlen=30)
recent_preds = deque(maxlen=8)


def extract_alpha_features(results):
    hand_lms = results.right_hand_landmarks or results.left_hand_landmarks
    if not hand_lms:
        return None
    pts = np.array([[lm.x, lm.y] for lm in hand_lms.landmark], dtype=np.float32)
    pts = pts - pts[0]
    max_val = np.max(np.abs(pts)) or 1.0
    return (pts / max_val).flatten()


def extract_temporal_features(results, include_pose=False):
    if not results.left_hand_landmarks and not results.right_hand_landmarks:
        return None

    vec = np.zeros((42, 2), dtype=np.float32)
    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            vec[i] = [lm.x, lm.y]
    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            vec[21 + i] = [lm.x, lm.y]

    nose = np.zeros(2, dtype=np.float32)
    shoulder_width = 0.25
    if include_pose and results.pose_landmarks:
        plm = results.pose_landmarks.landmark
        nose = np.array([plm[0].x, plm[0].y], dtype=np.float32)
        l_sh = np.array([plm[11].x, plm[11].y], dtype=np.float32)
        r_sh = np.array([plm[12].x, plm[12].y], dtype=np.float32)
        sw = np.linalg.norm(l_sh - r_sh)
        if sw > 1e-4:
            shoulder_width = sw

    rel_anchors = np.zeros((2, 2), dtype=np.float32)
    for h_i, offset in enumerate((0, 21)):
        hand = vec[offset:offset + 21]
        if np.any(hand):
            if include_pose and np.any(nose):
                rel_anchors[h_i] = (hand[0] - nose) / shoulder_width
            hand = hand - hand[0]
            max_v = np.max(np.abs(hand)) or 1.0
            vec[offset:offset + 21] = hand / max_v

    if include_pose:
        return np.concatenate([vec.flatten(), rel_anchors.flatten()])
    return vec.flatten()


def commit_token(token, is_alpha=False):
    if is_alpha:
        if token == "space":
            if state["current_char_buffer"]:
                state["sentence"].append(state["current_char_buffer"])
                state["current_char_buffer"] = ""
        elif token == "del":
            if state["current_char_buffer"]:
                state["current_char_buffer"] = state["current_char_buffer"][:-1]
            elif state["sentence"]:
                state["sentence"].pop()
        else:
            state["current_char_buffer"] += token
    else:
        if state["current_char_buffer"]:
            state["sentence"].append(state["current_char_buffer"])
            state["current_char_buffer"] = ""
        if not state["sentence"] or state["sentence"][-1] != token:
            state["sentence"].append(token)


def reset_buffers():
    word_buffer.clear()
    greeting_buffer.clear()
    recent_preds.clear()
    state["buffer_fill"] = 0
    state["cooldown"] = 0
    state["live_prediction"] = "Show hand sign..."
    state["confidence"] = 0.0


def camera_worker():
    global latest_jpeg
    cap = None
    for idx in (0, 1, 2):
        test_cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if not test_cap.isOpened():
            test_cap.release()
            continue
        valid_frame = False
        for _ in range(8):
            ok, frm = test_cap.read()
            if ok and frm is not None and frm.mean() > 2.0:
                valid_frame = True
                break
            time.sleep(0.05)
        if valid_frame:
            cap = test_cap
            print(f"[INFO] Active camera started on index {idx}")
            break
        test_cap.release()

    if cap is None:
        print("[ERROR] No active camera found.")
        return

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1
    ) as holistic:
        while True:
            success, frame = cap.read()
            if not success:
                time.sleep(0.02)
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            if state["paused"]:
                cv2.putText(frame, "MATCHED - DETECTION PAUSED", (18, 36),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (34, 197, 94), 2, cv2.LINE_AA)
                ret, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ret:
                    with frame_lock:
                        latest_jpeg = buffer.tobytes()
                time.sleep(0.03)
                continue

            if state["cooldown"] > 0:
                state["cooldown"] -= 1

            mode = state["mode"]
            pred_label = None
            conf = 0.0

            if mode == "alpha_num":
                state["buffer_fill"] = 100
                feat = extract_alpha_features(results)
                if feat is not None:
                    probs = alpha_data["model"].predict_proba([feat])[0]
                    idx = int(np.argmax(probs))
                    conf = float(probs[idx])
                    if conf >= 0.75:
                        pred_label = alpha_data["labels"][idx]

            elif mode == "words":
                feat = extract_temporal_features(results, include_pose=words_data.get("uses_pose", False))
                if feat is not None:
                    word_buffer.append(feat)
                elif len(word_buffer) > 0:
                    word_buffer.popleft()
                state["buffer_fill"] = int((len(word_buffer) / 30) * 100)

                if len(word_buffer) == 30:
                    seq_feat = np.array(word_buffer, dtype=np.float32).flatten()
                    probs = words_data["model"].predict_proba([seq_feat])[0]
                    idx = int(np.argmax(probs))
                    conf = float(probs[idx])
                    if conf >= 0.65:
                        pred_label = words_data["labels"][idx]

            elif mode == "greetings":
                feat = extract_temporal_features(results, include_pose=greetings_data.get("uses_pose", True))
                if feat is not None:
                    greeting_buffer.append(feat)
                elif len(greeting_buffer) > 0:
                    greeting_buffer.popleft()
                state["buffer_fill"] = int((len(greeting_buffer) / 30) * 100)

                if len(greeting_buffer) == 30:
                    seq_feat = np.array(greeting_buffer, dtype=np.float32).flatten()
                    probs = greetings_data["model"].predict_proba([seq_feat])[0]
                    idx = int(np.argmax(probs))
                    conf = float(probs[idx])
                    if conf >= 0.65:
                        pred_label = greetings_data["labels"][idx]

            if pred_label:
                state["live_prediction"] = pred_label
                state["confidence"] = round(conf * 100, 1)
                recent_preds.append(pred_label)

                if state["cooldown"] == 0 and len(recent_preds) == 8:
                    top_pred, count = Counter(recent_preds).most_common(1)[0]
                    if count >= 6:
                        commit_token(top_pred, is_alpha=(mode == "alpha_num"))
                        recent_preds.clear()
                        word_buffer.clear()
                        greeting_buffer.clear()
                        state["cooldown"] = 25
            else:
                state["live_prediction"] = "Show hand sign..."
                state["confidence"] = 0.0

            ret, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ret:
                with frame_lock:
                    latest_jpeg = buffer.tobytes()


def generate_frames():
    while True:
        with frame_lock:
            frame_bytes = latest_jpeg
        if frame_bytes is None:
            time.sleep(0.03)
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(0.03)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/frame.jpg")
def frame_jpg():
    with frame_lock:
        frame_bytes = latest_jpeg
    if frame_bytes is None:
        return ("", 204)
    resp = Response(frame_bytes, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status")
def status():
    full_tokens = list(state["sentence"])
    if state["current_char_buffer"]:
        full_tokens.append(state["current_char_buffer"])
    return jsonify({
        "mode": state["mode"],
        "paused": state["paused"],
        "live_prediction": state["live_prediction"],
        "confidence": state["confidence"],
        "buffer_fill": state["buffer_fill"],
        "sentence": " ".join(full_tokens)
    })


@app.route("/set_mode", methods=["POST"])
def set_mode():
    data = request.get_json()
    new_mode = data.get("mode")
    if new_mode in ("alpha_num", "words", "greetings"):
        state["mode"] = new_mode
        state["paused"] = False
        reset_buffers()
    return jsonify({"ok": True, "mode": state["mode"]})


@app.route("/set_paused", methods=["POST"])
def set_paused():
    data = request.get_json()
    paused = bool(data.get("paused", False))
    state["paused"] = paused
    if not paused:
        reset_buffers()
    else:
        word_buffer.clear()
        greeting_buffer.clear()
        recent_preds.clear()
        state["buffer_fill"] = 0
    return jsonify({"ok": True, "paused": state["paused"]})


@app.route("/action", methods=["POST"])
def action():
    data = request.get_json()
    act = data.get("action")
    if act == "space":
        commit_token("space", is_alpha=True)
    elif act == "backspace":
        commit_token("del", is_alpha=True)
    elif act == "clear":
        state["sentence"].clear()
        state["current_char_buffer"] = ""
    elif act == "speak":
        text = (data.get("text") or "").strip()
        if not text:
            full_tokens = list(state["sentence"])
            if state["current_char_buffer"]:
                full_tokens.append(state["current_char_buffer"])
            text = " ".join(full_tokens).strip()
        if text:
            subprocess.Popen(["say", text])
    return jsonify({"ok": True})


if __name__ == "__main__":
    t = threading.Thread(target=camera_worker, daemon=True)
    t.start()
    app.run(host="127.0.0.1", port=5001, debug=False, threaded=True)
