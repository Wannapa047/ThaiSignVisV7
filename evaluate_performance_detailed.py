# ============================================================
# DETAILED PERFORMANCE ANALYSIS (Frame-by-Frame FPS)
# ============================================================

import os
import cv2
import time
import psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mediapipe as mp

# ================= PATH =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
RESULT_DIR = os.path.join(BASE_DIR, "evaluation_results")
os.makedirs(RESULT_DIR, exist_ok=True)

# ================= Select Video =================
video_files = [f for f in os.listdir(VIDEOS_DIR) if f.endswith(".mp4")]
if not video_files:
    raise FileNotFoundError("No video found")

video_path = os.path.join(VIDEOS_DIR, video_files[0])
print("🎥 Testing:", video_files[0])

# ================= MediaPipe =================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)

cap = cv2.VideoCapture(video_path)

frame_times = []
fps_list = []
cpu_list = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hands.process(rgb)

    end = time.time()

    frame_time = end - start
    fps = 1.0 / frame_time if frame_time > 0 else 0

    frame_times.append(frame_time)
    fps_list.append(fps)
    cpu_list.append(psutil.cpu_percent(interval=None))

cap.release()
hands.close()

# ================= Summary =================
avg_fps = np.mean(fps_list)
min_fps = np.min(fps_list)
max_fps = np.max(fps_list)
avg_cpu = np.mean(cpu_list)

print("\n📊 DETAILED PERFORMANCE")
print("Average FPS:", avg_fps)
print("Min FPS:", min_fps)
print("Max FPS:", max_fps)
print("Average CPU:", avg_cpu)

# ================= Save CSV =================
df = pd.DataFrame({
    "FrameTime_sec": frame_times,
    "FPS": fps_list,
    "CPU_percent": cpu_list
})

csv_path = os.path.join(RESULT_DIR, "performance_detailed.csv")
df.to_csv(csv_path, index=False)

# ================= Plot FPS Timeline =================
plt.figure(figsize=(10,5))
plt.plot(fps_list)
plt.axhline(avg_fps, linestyle='--', label=f"Avg FPS = {avg_fps:.2f}")
plt.xlabel("Frame Index")
plt.ylabel("FPS")
plt.title("Frame-by-Frame FPS Performance")
plt.legend()
plt.grid(True)

fps_path = os.path.join(RESULT_DIR, "fps_timeline.png")
plt.savefig(fps_path, dpi=300)
plt.show()

# ================= Plot CPU Timeline =================
plt.figure(figsize=(10,5))
plt.plot(cpu_list)
plt.axhline(avg_cpu, linestyle='--', label=f"Avg CPU = {avg_cpu:.2f}%")
plt.xlabel("Frame Index")
plt.ylabel("CPU Usage (%)")
plt.title("CPU Usage Over Time")
plt.legend()
plt.grid(True)

cpu_path = os.path.join(RESULT_DIR, "cpu_timeline.png")
plt.savefig(cpu_path, dpi=300)
plt.show()

print("\n✅ Detailed performance analysis complete")
