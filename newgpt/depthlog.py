import cv2
import numpy as np
import time
import csv

LEFT_ID = 2
RIGHT_ID = 0
width, height = 640, 480

# === Load calibration maps ===
data = np.load("calibration_data.npz")
left_map1, left_map2 = data["left_map1"], data["left_map2"]
right_map1, right_map2 = data["right_map1"], data["right_map2"]
Q = data["Q"]

# === Start cameras ===
camL = cv2.VideoCapture(LEFT_ID)
camR = cv2.VideoCapture(RIGHT_ID)
camL.set(3, width)
camL.set(4, height)
camR.set(3, width)
camR.set(4, height)

# === Create stereo matcher ===
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=16 * 7,
    blockSize=5,
    P1=8 * 3 * 5**2,
    P2=32 * 3 * 5**2,
    disp12MaxDiff=1,
    uniquenessRatio=20,
    speckleWindowSize=0,
    speckleRange=64
)

# === Prepare logger ===
log_file = open("depth_log.csv", "w", newline="")
logger = csv.writer(log_file)
logger.writerow(["Time", "FPS", "ValidPixel%", "MeanDisp", "StdDevDisp"])
prev_time = time.time()
frame_count = 0

print("[*] Press 'q' to quit.")
while True:
    retL, frameL = camL.read()
    retR, frameR = camR.read()
    if not retL or not retR:
        print("[!] Frame failed")
        break

    rectL = cv2.remap(frameL, left_map1, left_map2, cv2.INTER_LINEAR)
    rectR = cv2.remap(frameR, right_map1, right_map2, cv2.INTER_LINEAR)

    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

    disp = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
    disp_vis = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_INFERNO)

    # === Logging stats every 10 frames ===
    frame_count += 1
    if frame_count % 10 == 0:
        now = time.time()
        fps = 10 / (now - prev_time)
        prev_time = now

        valid_mask = disp > 0
        valid_pixels = np.count_nonzero(valid_mask)
        total_pixels = disp.size
        valid_pct = 100.0 * valid_pixels / total_pixels

        if valid_pixels > 0:
            mean_disp = np.mean(disp[valid_mask])
            std_disp = np.std(disp[valid_mask])
        else:
            mean_disp = 0
            std_disp = 0

        logger.writerow([time.strftime("%H:%M:%S"), fps, valid_pct, mean_disp, std_disp])
        log_file.flush()

        print(f"[FPS: {fps:.1f}] Valid: {valid_pct:.1f}%  Mean: {mean_disp:.1f}  Std: {std_disp:.1f}")

    # === Show visuals ===
    cv2.imshow("Left Rectified", rectL)
    cv2.imshow("Depth Map", disp_color)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camL.release()
camR.release()
log_file.close()
cv2.destroyAllWindows()

