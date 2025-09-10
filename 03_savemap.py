import cv2
import numpy as np

# === Load camera intrinsics ===
left = np.load("calibration_left.npz")
right = np.load("calibration_right.npz")

mtxL, distL = left["mtx"], left["dist"]
mtxR, distR = right["mtx"], right["dist"]

# === Load stereo calibration results ===
stereo = np.load("stereo_calib.npz")
R = stereo["R"]
T = stereo["T"]

# === Load one image to get size (adjust path if needed) ===
img = cv2.imread("calib_images_manual/left/left_0.jpg")
h, w = img.shape[:2]

# === Stereo rectification ===
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    mtxL, distL, mtxR, distR, (w, h), R, T, alpha=0
)

# === Rectification maps ===
left_map1, left_map2 = cv2.initUndistortRectifyMap(
    mtxL, distL, R1, P1, (w, h), cv2.CV_16SC2
)
right_map1, right_map2 = cv2.initUndistortRectifyMap(
    mtxR, distR, R2, P2, (w, h), cv2.CV_16SC2
)

# === Save everything ===
np.save("left_map1.npy", left_map1)
np.save("left_map2.npy", left_map2)
np.save("right_map1.npy", right_map1)
np.save("right_map2.npy", right_map2)
np.save("q_matrix.npy", Q)

print("[✓] Rectification maps and Q matrix saved.")

