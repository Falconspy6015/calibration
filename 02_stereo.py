import cv2
import numpy as np
import os
import glob

CHECKERBOARD = (6, 9)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
flags = 0
flags |= cv2.CALIB_FIX_INTRINSIC

# Load intrinsic calibration data
data_left = np.load('calibration_left.npz')
data_right = np.load('calibration_right.npz')
mtx_left = data_left['mtx']
dist_left = data_left['dist']
mtx_right = data_right['mtx']
dist_right = data_right['dist']

# Prepare object points
square_size = 2.5  # cm
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2) * square_size
objpoints = []
imgpoints_left = []
imgpoints_right = []

left_images = sorted(glob.glob('calib_images_manual/left/left_*.jpg'))
right_images = sorted(glob.glob('calib_images_manual/right/right_*.jpg'))

assert len(left_images) == len(right_images), "Mismatch in image count"

valid_shape = None

for left_path, right_path in zip(left_images, right_images):
    imgL = cv2.imread(left_path)
    imgR = cv2.imread(right_path)

    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    retL, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD, None)
    retR, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD, None)

    if retL and retR:
        cornersL = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)
        cornersR = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)

        objpoints.append(objp)
        imgpoints_left.append(cornersL)
        imgpoints_right.append(cornersR)

        valid_shape = grayL.shape[::-1]
        print(f"[✓] Corners found in pair: {os.path.basename(left_path)}")
    else:
        print(f"[✗] Skipped pair: {os.path.basename(left_path)}")

# Final check
if valid_shape is None or len(objpoints) == 0:
    print("❌ No valid stereo pairs with detectable corners. Exiting.")
    exit(1)

# Stereo calibration
ret, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpoints_left, imgpoints_right,
    mtx_left, dist_left,
    mtx_right, dist_right,
    valid_shape,
    criteria=criteria,
    flags=flags
)

print("\n[Stereo Calibration Results]")
print("Rotation matrix (R):\n", R)
print("Translation vector (T):\n", T)
print("Essential matrix (E):\n", E)
print("Fundamental matrix (F):\n", F)
np.savez("stereo_calib.npz", R=R, T=T, E=E, F=F)
print("[✓] Saved stereo calibration parameters to stereo_calib.npz")
np.savez("stereo_points.npz",
         objpoints=objpoints,
         imgpointsL=imgpoints_left,
         imgpointsR=imgpoints_right)


