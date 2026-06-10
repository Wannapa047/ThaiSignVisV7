# ============================================================
# THRESHOLD SWEEP ANALYSIS (NO CACHE VERSION)
# ============================================================

import os
import cv2
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import mediapipe as mp

# ================= PATH =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
LABEL_XLSX = os.path.join(BASE_DIR, "label.xlsx")
MODEL_PATH = os.path.join(BASE_DIR, "scraped_data", "svm_sign_model.pkl")
RESULT_DIR = os.path.join(BASE_DIR, "evaluation_results")
os.makedirs(RESULT_DIR, exist_ok=True)

# ================= LOAD MODEL =================
clf = joblib.load(MODEL_PATH)

# ================= CONFIG =================
EMA_ALPHA = 0.35
WINDOW_FRAMES = 60
WINDOW_STRIDE = 30
MIN_VALID_FRAMES = 20

mp_hands = mp.solutions.hands

def _safe(v, eps=1e-6):
    return max(float(v), eps)

def normalize_hand(hand):
    pts = np.array([[p.x, p.y, p.z] for p in hand.landmark], dtype=np.float32)
    pts -= pts[0]
    scale = _safe(np.linalg.norm(pts[9]))
    return (pts / scale).reshape(-1)

def extract_frame_feature(frame, hands):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)
    if not res.multi_hand_landmarks:
        return None

    feat = []
    for i in range(2):
        if i < len(res.multi_hand_landmarks):
            feat.extend(normalize_hand(res.multi_hand_landmarks[i]))
        else:
            feat.extend([0.0] * 63)

    return np.array(feat, dtype=np.float32)

def video_to_windows(video_path):
    hands = mp_hands.Hands(max_num_hands=2)
    cap = cv2.VideoCapture(video_path)

    frames, ema = [], None
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        f = extract_frame_feature(frame, hands)
        if f is not None:
            ema = f if ema is None else EMA_ALPHA * f + (1 - EMA_ALPHA) * ema
            frames.append(ema.copy())

    cap.release()
    hands.close()

    windows = []
    for i in range(0, len(frames) - WINDOW_FRAMES + 1, WINDOW_STRIDE):
        win = frames[i:i + WINDOW_FRAMES]
        if len(win) < MIN_VALID_FRAMES:
            continue
        win = np.stack(win)
        windows.append(np.concatenate([win.mean(0), win.std(0)]))

    return windows

# ================= LOAD DATASET =================
print("📥 Loading dataset for threshold sweep...")

df = pd.read_excel(LABEL_XLSX)

X, y = [], []
for _, row in df.iterrows():
    label = str(row.iloc[0]).strip()
    for v in row.iloc[1:]:
        if isinstance(v, str):
            for w in video_to_windows(os.path.join(VIDEOS_DIR, v)):
                X.append(w)
                y.append(label)

X = np.array(X, dtype=np.float32)
y = np.array(y)

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ================= PREDICT PROBA =================
proba = clf.predict_proba(X_test)
max_conf = np.max(proba, axis=1)
pred_idx = np.argmax(proba, axis=1)

# ================= THRESHOLD SWEEP =================
thresholds = np.linspace(np.min(max_conf), np.max(max_conf), 30)

results = []

for t in thresholds:
    y_pred = np.array([
        clf.classes_[pred_idx[i]] if max_conf[i] >= t else "UNKNOWN"
        for i in range(len(max_conf))
    ])

    unknown_rate = np.mean(y_pred == "UNKNOWN")

    known_mask = y_pred != "UNKNOWN"
    if np.any(known_mask):
        accuracy = np.mean(y_pred[known_mask] == y_test[known_mask])
    else:
        accuracy = 0

    results.append({
        "Threshold": t,
        "Accuracy": accuracy,
        "UnknownRate": unknown_rate
    })

df_out = pd.DataFrame(results)
csv_path = os.path.join(RESULT_DIR, "threshold_sweep.csv")
df_out.to_csv(csv_path, index=False)

print("💾 Saved threshold data to:", csv_path)

# ================= PLOT =================
plt.figure(figsize=(8,6))
plt.plot(df_out["Threshold"], df_out["Accuracy"], label="Accuracy")
plt.plot(df_out["Threshold"], df_out["UnknownRate"], label="Unknown Rate")
plt.xlabel("Confidence Threshold")
plt.ylabel("Rate")
plt.title("Threshold Sweep Analysis")
plt.legend()
plt.grid(True)

fig_path = os.path.join(RESULT_DIR, "threshold_sweep.png")
plt.savefig(fig_path, dpi=300)
plt.show()

print("✅ Threshold sweep complete")
