# ============================================================
# PERFORMANCE ANALYSIS (TIME + CPU + GPU)
# ============================================================

import os
import cv2
import time
import psutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp

# ================= PATH =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
RESULT_DIR = os.path.join(BASE_DIR, "evaluation_results")
os.makedirs(RESULT_DIR, exist_ok=True)

# ================= MediaPipe =================
mp_hands = mp.solutions.hands

# ================= SELECT VIDEO =================
# เลือกวิดีโอ 1 ไฟล์สำหรับวัด performance
video_files = [f for f in os.listdir(VIDEOS_DIR) if f.endswith(".mp4")]
if not video_files:
    raise FileNotFoundError("No video found in videos folder")

video_path = os.path.join(VIDEOS_DIR, video_files[0])
print("🎥 Testing on:", video_files[0])

# ================= INIT =================
hands = mp_hands.Hands(max_num_hands=2)

cap = cv2.VideoCapture(video_path)

frame_count = 0
cpu_usage_list = []

start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_start = time.time()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hands.process(rgb)

    frame_end = time.time()

    frame_time = frame_end - frame_start
    cpu_usage = psutil.cpu_percent(interval=None)

    cpu_usage_list.append(cpu_usage)
    frame_count += 1

end_time = time.time()

cap.release()
hands.close()

# ================= CALCULATE =================
total_time = end_time - start_time
time_per_frame = total_time / frame_count
fps = frame_count / total_time
avg_cpu = np.mean(cpu_usage_list)

# ================= PRINT =================
print("\n📊 PERFORMANCE RESULTS")
print("Total Frames:", frame_count)
print("Total Time:", total_time, "seconds")
print("Time per Frame:", time_per_frame, "seconds")
print("FPS:", fps)
print("Average CPU Usage:", avg_cpu, "%")

# ================= SAVE CSV =================
df = pd.DataFrame([{
    "TotalFrames": frame_count,
    "TotalTime_sec": total_time,
    "TimePerFrame_sec": time_per_frame,
    "FPS": fps,
    "AvgCPU_percent": avg_cpu
}])

csv_path = os.path.join(RESULT_DIR, "performance_metrics.csv")
df.to_csv(csv_path, index=False)
print("💾 Saved metrics to:", csv_path)

# ================= PLOT FPS =================
plt.figure(figsize=(6,4))
plt.bar(["FPS"], [fps])
plt.ylabel("Frames per Second")
plt.title("System FPS Performance")
plt.tight_layout()

fps_path = os.path.join(RESULT_DIR, "fps_performance.png")
plt.savefig(fps_path, dpi=300)
plt.show()

# ================= PLOT CPU =================
plt.figure(figsize=(6,4))
plt.hist(cpu_usage_list, bins=20)
plt.xlabel("CPU Usage (%)")
plt.ylabel("Frequency")
plt.title("CPU Usage Distribution")
plt.tight_layout()

cpu_path = os.path.join(RESULT_DIR, "cpu_usage_distribution.png")
plt.savefig(cpu_path, dpi=300)
plt.show()

print("\n✅ Performance analysis complete")
