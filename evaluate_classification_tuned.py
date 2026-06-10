# ============================================================
# CLASSIFICATION EVALUATION (TUNED - CONFIDENCE THRESHOLD)
# ============================================================

import os
import cv2
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# ================= PATH =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
LABEL_XLSX = os.path.join(BASE_DIR, "label.xlsx")
MODEL_PATH = os.path.join(BASE_DIR, "scraped_data", "svm_sign_model.pkl")
RESULT_DIR = os.path.join(BASE_DIR, "evaluation_results", "after_tuning")
os.makedirs(RESULT_DIR, exist_ok=True)

# ================= LOAD MODEL =================
clf = joblib.load(MODEL_PATH)
print("✅ Loaded model")

# ================= CONFIG (MUST MATCH BASELINE) =================
EMA_ALPHA = 0.35
WINDOW_FRAMES = 60
WINDOW_STRIDE = 30
MIN_VALID_FRAMES = 20

# ================= MediaPipe =================
import mediapipe as mp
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
print("📥 Loading dataset ...")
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

# ================= SAME TEST SPLIT AS BASELINE =================
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ================= TUNING PARAM =================
CONF_THRESHOLD = 0.07
print("🔧 CONF_THRESHOLD =", CONF_THRESHOLD)

# ================= PREDICT WITH THRESHOLD =================
proba = clf.predict_proba(X_test)
max_conf = np.max(proba, axis=1)
pred_idx = np.argmax(proba, axis=1)

y_pred = np.array([
    clf.classes_[pred_idx[i]] if max_conf[i] >= CONF_THRESHOLD else "UNKNOWN"
    for i in range(len(max_conf))
])

# ================= CONFIDENCE ANALYSIS =================
print("\n📊 max_conf statistics")
print("min :", np.min(max_conf))
print("mean:", np.mean(max_conf))
print("max :", np.max(max_conf))

unknown_rate = np.mean(y_pred == "UNKNOWN")
print("UNKNOWN rate:", unknown_rate)

# ================= FAR / FRR =================
metrics = []
for cls in clf.classes_:
    TP = np.sum((y_test == cls) & (y_pred == cls))
    FP = np.sum((y_test != cls) & (y_pred == cls))
    FN = np.sum((y_test == cls) & (y_pred != cls))
    TN = np.sum((y_test != cls) & (y_pred != cls))

    FAR = FP / (FP + TN + 1e-9)
    FRR = FN / (FN + TP + 1e-9)

    metrics.append({
        "Class": cls,
        "FAR": FAR,
        "FRR": FRR
    })

df_out = pd.DataFrame(metrics)
df_out.to_csv(
    os.path.join(RESULT_DIR, "far_frr_per_class.csv"),
    index=False,
    encoding="utf-8-sig"
)

# ================= CONFUSION MATRICES (KNOWN ONLY) =================
mask_known = y_pred != "UNKNOWN"
yt = y_test[mask_known]
yp = y_pred[mask_known]

cm = confusion_matrix(yt, yp, labels=clf.classes_)

# Multiclass
plt.figure(figsize=(12, 12))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xticks(np.arange(len(clf.classes_)), clf.classes_, rotation=90)
plt.yticks(np.arange(len(clf.classes_)), clf.classes_)
plt.title("Confusion Matrix (After Tuning)")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix_multiclass.png"), dpi=300)
plt.show()

# Errors only
cm_error = cm.copy()
np.fill_diagonal(cm_error, 0)

plt.figure(figsize=(12, 12))
plt.imshow(cm_error, cmap="Reds")
plt.colorbar()
plt.xticks(np.arange(len(clf.classes_)), clf.classes_, rotation=90)
plt.yticks(np.arange(len(clf.classes_)), clf.classes_)
plt.title("Confusion Matrix (Errors Only) - After Tuning")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix_errors_only.png"), dpi=300)
plt.show()

# Correct only
cm_correct = np.zeros_like(cm)
np.fill_diagonal(cm_correct, np.diag(cm))

plt.figure(figsize=(12, 12))
plt.imshow(cm_correct, cmap="Greens")
plt.colorbar()
plt.xticks(np.arange(len(clf.classes_)), clf.classes_, rotation=90)
plt.yticks(np.arange(len(clf.classes_)), clf.classes_)
plt.title("Confusion Matrix (Correct Only) - After Tuning")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix_correct_only.png"), dpi=300)
plt.show()

# ================= FAR / FRR PLOTS =================
plt.figure(figsize=(14, 4))
plt.bar(df_out["Class"], df_out["FRR"])
plt.xticks(rotation=90)
plt.ylabel("FRR")
plt.ylim(0, 1)
plt.title("False Reject Rate (FRR) per Class - After Tuning")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "frr_per_class.png"), dpi=300)
plt.show()

plt.figure(figsize=(14, 4))
plt.bar(df_out["Class"], df_out["FAR"])
plt.xticks(rotation=90)
plt.ylabel("FAR")
plt.ylim(0, 1)
plt.title("False Accept Rate (FAR) per Class - After Tuning")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "far_per_class.png"), dpi=300)
plt.show()

print("\n✅ AFTER TUNING EVALUATION COMPLETE")
print("📂 Results saved to:", RESULT_DIR)
