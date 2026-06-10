# ============================================================
# DETECTION EVALUATION (AFTER TUNING)
# ============================================================

import os
import cv2
import pandas as pd
import mediapipe as mp
import matplotlib.pyplot as plt

# ================= PATH =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
LABEL_XLSX = os.path.join(BASE_DIR, "label.xlsx")
RESULT_DIR = os.path.join(BASE_DIR, "evaluation_results", "after_tuning")
os.makedirs(RESULT_DIR, exist_ok=True)

# ================= MediaPipe =================
mp_hands = mp.solutions.hands

# ================= LOAD LABEL =================
df = pd.read_excel(LABEL_XLSX)

detect_count = 0
miss_count = 0

print("📥 Running detection evaluation (after tuning) ...")

for _, row in df.iterrows():
    for v in row.iloc[1:]:
        if not isinstance(v, str):
            continue

        video_path = os.path.join(VIDEOS_DIR, v)
        if not os.path.exists(video_path):
            continue

        cap = cv2.VideoCapture(video_path)

        hands = mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.4,   # 🔧 AFTER TUNING
            min_tracking_confidence=0.5
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            if res.multi_hand_landmarks:
                detect_count += 1
            else:
                miss_count += 1

        cap.release()
        hands.close()

total = detect_count + miss_count
detection_rate = detect_count / total
miss_rate = miss_count / total

print("\n📊 Detection Results (After Tuning)")
print("Detection Rate:", detection_rate)
print("Miss Rate:", miss_rate)

# ================= SAVE CSV =================
df_out = pd.DataFrame([{
    "Detection Rate": detection_rate,
    "Miss Rate": miss_rate
}])

csv_path = os.path.join(RESULT_DIR, "detection_metrics.csv")
df_out.to_csv(csv_path, index=False)
print("💾 Saved to:", csv_path)

# ================= PLOT =================
plt.figure(figsize=(5, 4))
plt.bar(["Detection", "Miss"], [detection_rate, miss_rate])
plt.ylim(0, 1)
plt.ylabel("Rate")
plt.title("Hand Detection Performance (After Tuning)")
plt.tight_layout()

fig_path = os.path.join(RESULT_DIR, "detection_performance.png")
plt.savefig(fig_path, dpi=300)
plt.show()

print("\n✅ Detection tuning complete")
