import os
import sys
import cv2
import time
import numpy as np
import warnings
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from PIL import ImageFont, ImageDraw, Image

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import joblib
import mediapipe as mp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "scraped_data", "svm_sign_model.pkl")

USE_NORMALIZE = True
USE_EMA_SMOOTH = True
EMA_ALPHA = 0.35

STEP_SECONDS = 0.35
MIN_HAND_FRAMES = 15
MAX_BUFFER = 120

CAM_W, CAM_H = 640, 480

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ================= Thai Font =================
def load_thai_font(size=22):
    fonts = [
        r"C:\Windows\Fonts\THSarabunNew.ttf",
        r"C:\Windows\Fonts\Tahoma.ttf",
    ]
    for f in fonts:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()

THAI_FONT = load_thai_font()

def draw_thai_text(frame, text, pos=(10, 20), color=(0, 255, 0)):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    draw.text(pos, text, font=THAI_FONT, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

# ================= Normalize =================
def _safe(v, eps=1e-6):
    return max(float(v), eps)

def normalize_hand(hand):
    pts = np.array([[p.x, p.y, p.z] for p in hand.landmark], dtype=np.float32)
    origin = pts[0]
    pts -= origin
    scale = _safe(np.linalg.norm(pts[9]))
    return (pts / scale).reshape(-1)

# ================= Feature =================
def extract_feature(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    if not res.multi_hand_landmarks:
        return None, res

    feat = []
    for i in range(2):
        if i < len(res.multi_hand_landmarks):
            h = res.multi_hand_landmarks[i]
            feat.extend(normalize_hand(h))
        else:
            feat.extend([0.0] * 63)

    return np.array(feat, dtype=np.float32), res

def make_feature_mean_std(buf):
    arr = np.stack(buf)
    return np.concatenate([arr.mean(axis=0), arr.std(axis=0)], axis=0)

# ================= Main =================
def main():

    if not os.path.exists(MODEL_PATH):
        return

    root = Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    root.update()

    video_path = askopenfilename(
        parent=root,
        title="เลือกไฟล์วิดีโอ",
        filetypes=[("Video files", "*.mp4 *.avi *.mov")]
    )

    root.destroy()

    if not video_path:
        return

    svm = joblib.load(MODEL_PATH)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = int(1000 / fps) if fps > 0 else 30

    feats = []
    ema = None
    last_pred_time = 0
    shown = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (CAM_W, CAM_H))
        feat, res = extract_feature(frame)

        if feat is not None:
            if USE_EMA_SMOOTH:
                ema = feat if ema is None else EMA_ALPHA * feat + (1 - EMA_ALPHA) * ema
                feat_use = ema
            else:
                feat_use = feat

            feats.append(feat_use)

            if len(feats) > MAX_BUFFER:
                feats = feats[-MAX_BUFFER:]
        else:
            feats.clear()
            ema = None

        now = time.time()

        if len(feats) >= MIN_HAND_FRAMES and now - last_pred_time >= STEP_SECONDS:

            X = make_feature_mean_std(feats).reshape(1, -1)

            probs = svm.predict_proba(X)[0]
            classes = svm.classes_

            top1_idx = np.argmax(probs)
            top1_label = classes[top1_idx]
            top1_conf = probs[top1_idx]

            shown = f"ทำนาย: {top1_label} ({top1_conf*100:.1f}%)"

            last_pred_time = now

        if res and res.multi_hand_landmarks:
            for lm in res.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        if shown:
            frame = draw_thai_text(frame, shown)

        cv2.imshow("Thai Sign SVM - Video Mode", frame)

        if cv2.waitKey(delay) & 0xFF in (ord('q'), ord('Q')):
            break

    cap.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

