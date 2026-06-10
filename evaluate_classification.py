# ============================================================
# EVALUATION : CLASSIFICATION PERFORMANCE (FINAL VERSION)
# ============================================================

import os
import cv2
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# ================== Reduce noise ==================
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ================== MediaPipe ==================
import mediapipe as mp
mp_hands = mp.solutions.hands

# ================== PATH ==================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
LABEL_XLSX = os.path.join(BASE_DIR, "label.xlsx")
MODEL_PATH = os.path.join(BASE_DIR, "scraped_data", "svm_sign_model.pkl")

RESULT_DIR = os.path.join(BASE_DIR, "evaluation_results")
os.makedirs(RESULT_DIR, exist_ok=True)

print("BASE_DIR:", BASE_DIR)

# ================== Load model ==================
clf = joblib.load(MODEL_PATH)
print("✅ Loaded SVM model")
print("Classes:", clf.classes_)

# ================== CONFIG (MATCH TRAIN) ==================
USE_EMA_SMOOTH = True
EMA_ALPHA = 0.35

WINDOW_FRAMES = 60
WINDOW_STRIDE = 30
MIN_VALID_FRAMES = 20

# ================== Utility ==================
def _safe(v, eps=1e-6):
    return max(float(v), eps)

def quality_hand(hand):
    if hand is None or len(hand.landmark) != 21:
        return False
    for p in hand.landmark:
        if not (0 <= p.x <= 1 and 0 <= p.y <= 1):
            return False
    return True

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
        if i < len(res.multi_hand_landmarks) and quality_hand(res.multi_hand_landmarks[i]):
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

# ================== LOAD DATA ==================
df = pd.read_excel(LABEL_XLSX)
X, y = [], []

for _, row in df.iterrows():
    label = str(row.iloc[0]).strip()
    for v in row.iloc[1:]:
        if isinstance(v, str):
            wins = video_to_windows(os.path.join(VIDEOS_DIR, v))
            for w in wins:
                X.append(w)
                y.append(label)

X = np.array(X, dtype=np.float32)
y = np.array(y)

# ================== SPLIT ==================
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

y_pred = clf.predict(X_test)

# ================== CONFUSION MATRIX ==================
cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)

# ================== ERROR-ONLY ==================
cm_error = cm.copy()
np.fill_diagonal(cm_error, 0)

# ================== CORRECT-ONLY ==================
cm_correct = np.zeros_like(cm)
np.fill_diagonal(cm_correct, np.diag(cm))

# ================== FAR / FRR ==================
metrics = []
for cls in clf.classes_:
    TP = np.sum((y_test == cls) & (y_pred == cls))
    FP = np.sum((y_test != cls) & (y_pred == cls))
    FN = np.sum((y_test == cls) & (y_pred != cls))
    TN = np.sum((y_test != cls) & (y_pred != cls))

    metrics.append({
        "Class": cls,
        "FAR": FP / (FP + TN + 1e-9),
        "FRR": FN / (FN + TP + 1e-9)
    })

df_metrics = pd.DataFrame(metrics)
df_metrics.to_csv(
    os.path.join(RESULT_DIR, "far_frr_per_class.csv"),
    index=False,
    encoding="utf-8-sig"
)

print("✅ Evaluation complete. All results saved to:", RESULT_DIR)

# ============================================================
# SAVE FRR PLOT
# ============================================================

plt.figure(figsize=(14, 4))
plt.bar(df_metrics["Class"], df_metrics["FRR"])
plt.xticks(rotation=90)
plt.ylabel("FRR")
plt.ylim(0, 1)
plt.title("False Reject Rate (FRR) per Class")
plt.tight_layout()

save_path = os.path.join(RESULT_DIR, "frr_per_class.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
print("💾 Saved FRR plot to:", save_path)

plt.show()

# ============================================================
# SAVE FAR PLOT
# ============================================================

plt.figure(figsize=(14, 4))
plt.bar(df_metrics["Class"], df_metrics["FAR"])
plt.xticks(rotation=90)
plt.ylabel("FAR")
plt.ylim(0, 1)
plt.title("False Accept Rate (FAR) per Class")
plt.tight_layout()

save_path = os.path.join(RESULT_DIR, "far_per_class.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
print("💾 Saved FAR plot to:", save_path)

plt.show()
