# ============================================================
# EVALUATION : DETECTION PERFORMANCE
# ============================================================

import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import matplotlib.pyplot as plt

# ================== PATH ==================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
LABEL_XLSX = os.path.join(BASE_DIR, "label.xlsx")
RESULT_DIR = os.path.join(BASE_DIR, "evaluation_results")
os.makedirs(RESULT_DIR, exist_ok=True)

# ================== MediaPipe ==================
mp_hands = mp.solutions.hands

# ================== Load dataset ==================
df = pd.read_excel(LABEL_XLSX)

# ================== Counters ==================
true_detect = 0
miss_detect = 0
false_detect = 0
true_nohand = 0

# ================== Detection loop ==================
for _, row in df.iterrows():
    label = row.iloc[0]

    for v in row.iloc[1:]:
        if not isinstance(v, str):
            continue

        video_path = os.path.join(VIDEOS_DIR, v)
        if not os.path.exists(video_path):
            continue

        cap = cv2.VideoCapture(video_path)
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            # Ground truth: video มีท่าทาง
            if res.multi_hand_landmarks:
                true_detect += 1
            else:
                miss_detect += 1

        cap.release()
        hands.close()

# ================== Compute Metrics ==================
total_hand = true_detect + miss_detect

detection_rate = true_detect / total_hand
miss_rate = miss_detect / total_hand

print("\n📊 Detection Performance")
print(f"Detection Rate : {detection_rate:.3f}")
print(f"Miss Rate      : {miss_rate:.3f}")

# ================== Save metrics ==================
df_det = pd.DataFrame([{
    "Detection Rate": detection_rate,
    "Miss Rate": miss_rate
}])

csv_path = os.path.join(RESULT_DIR, "detection_metrics.csv")
df_det.to_csv(csv_path, index=False)
print("💾 Saved detection metrics to:", csv_path)

# ================== Plot ==================
plt.figure(figsize=(5, 4))
plt.bar(["Detection", "Miss"], [detection_rate, miss_rate])
plt.ylim(0, 1)
plt.ylabel("Rate")
plt.title("Hand Detection Performance")
plt.tight_layout()

save_path = os.path.join(RESULT_DIR, "detection_performance.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()
