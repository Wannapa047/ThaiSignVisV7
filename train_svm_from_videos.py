import os
import cv2
import warnings
import numpy as np
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# ================== ลด log รบกวน ==================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

# ================== MediaPipe ==================
import mediapipe as mp
mp_hands = mp.solutions.hands

# ================== CONFIG (ต้องตรงกับ webcam) ==================
USE_NORMALIZE = True
USE_EMA_SMOOTH = True
EMA_ALPHA = 0.35

WINDOW_FRAMES = 60        # ⬅ ลดลง (สำคัญ)
WINDOW_STRIDE = 30
MIN_VALID_FRAMES = 20

# ================== Feature dims ==================
HANDS_DIM = 2 * 21 * 3
FEATURE_DIM = HANDS_DIM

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

# ================== Normalize ==================
def normalize_hand(hand):
    pts = np.array([[p.x, p.y, p.z] for p in hand.landmark], dtype=np.float32)
    origin = pts[0]  # wrist
    pts -= origin
    scale = _safe(np.linalg.norm(pts[9]))  # middle MCP
    return (pts / scale).reshape(-1)

# ================== Extract per-frame feature ==================
def extract_frame_feature(frame, hands):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hr = hands.process(rgb)

    if not hr.multi_hand_landmarks:
        return None

    feat = []
    for i in range(2):
        if i < len(hr.multi_hand_landmarks):
            h = hr.multi_hand_landmarks[i]
            if quality_hand(h):
                feat.extend(normalize_hand(h))
            else:
                feat.extend([0.0] * 63)
        else:
            feat.extend([0.0] * 63)

    return np.array(feat, dtype=np.float32)

# ================== Video → sliding windows ==================
def video_to_windows(video_path):
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(video_path)
    frames = []
    ema = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        f = extract_frame_feature(frame, hands)
        if f is not None:
            if USE_EMA_SMOOTH:
                ema = f if ema is None else EMA_ALPHA * f + (1 - EMA_ALPHA) * ema
                frames.append(ema.copy())
            else:
                frames.append(f)

    cap.release()
    hands.close()

    windows = []
    for i in range(0, len(frames) - WINDOW_FRAMES + 1, WINDOW_STRIDE):
        win = frames[i:i + WINDOW_FRAMES]
        if len(win) < MIN_VALID_FRAMES:
            continue
        win = np.stack(win)
        feat = np.concatenate([win.mean(axis=0), win.std(axis=0)])
        windows.append(feat)

    return windows

# ================== MAIN ==================
def main():
    base = os.path.dirname(os.path.abspath(__file__))
    videos_dir = os.path.join(base, "videos")
    label_xlsx = os.path.join(base, "label.xlsx")
    out_dir = os.path.join(base, "scraped_data")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_excel(label_xlsx)

    X, y = [], []

    for idx, row in df.iterrows():
        label = str(row.iloc[0]).strip()
        print(f"\n📂 Label: {label}")

        for v in row.iloc[1:]:
            if not isinstance(v, str):
                continue

            path = os.path.join(videos_dir, v)
            if not os.path.exists(path):
                print("❌ missing:", v)
                continue

            print(" ▶ processing:", v)
            wins = video_to_windows(path)
            print(f"   windows: {len(wins)}")

            for w in wins:
                X.append(w)
                y.append(label)

    if len(X) == 0:
        print("❌ ไม่มี training sample เลย (X ว่าง)")
        return

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    print("\n✅ Total training samples:", len(X))

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True))
    ])

    print("🚀 เริ่มเทรน SVM...")
    clf.fit(Xtr, ytr)

    acc = accuracy_score(yte, clf.predict(Xte))
    print(f"🎯 Accuracy: {acc * 100:.2f}%")

    joblib.dump(clf, os.path.join(out_dir, "svm_sign_model.pkl"))
    print("✅ เทรนเสร็จ พร้อมใช้กับ webcam")

if __name__ == "__main__":
    main()
