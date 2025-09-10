import cv2
import numpy as np
import glob

CHECKERBOARD = (9, 6)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Prepare object points
objp = np.zeros((CHECKERBOARD[0]*CHECKERBOARD[1],3), np.float32)
objp[:,:2] = np.mgrid[0:CHECKERBOARD[0],0:CHECKERBOARD[1]].T.reshape(-1,2)

objpointsL, imgpointsL = [], []
objpointsR, imgpointsR = [], []

left_images = sorted(glob.glob('calib_images_manual/left/*.jpg'))
right_images = sorted(glob.glob('calib_images_manual/right/*.jpg'))

print(f"Found {len(left_images)} left and {len(right_images)} right images.")

for l_path, r_path in zip(left_images, right_images):
    imgL = cv2.imread(l_path)
    imgR = cv2.imread(r_path)
    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    retL, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD, None)
    retR, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD, None)

    if retL and retR:
        cornersL = cv2.cornerSubPix(grayL, cornersL, (11,11), (-1,-1), criteria)
        cornersR = cv2.cornerSubPix(grayR, cornersR, (11,11), (-1,-1), criteria)

        objpointsL.append(objp)
        imgpointsL.append(cornersL)
        objpointsR.append(objp)
        imgpointsR.append(cornersR)
    else:
        print(f"[-] Chessboard not found in pair: {l_path}, {r_path}")

print(f"[+] Using {len(objpointsL)} valid image pairs for calibration.")

# === Calibrate
def calibrate(objpoints, imgpoints, shape, label):
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, shape[::-1], None, None
    )
    print(f"\n[{label} Camera Calibration]")
    print(f"RMS reprojection error: {ret:.4f}")
    print("Camera matrix:\n", mtx)
    print("Distortion coefficients:\n", dist)
    return mtx, dist, rvecs, tvecs, ret

h, w = grayL.shape[:2]
mtxL, distL, _, _, rmsL = calibrate(objpointsL, imgpointsL, (w, h), "Left")
mtxR, distR, _, _, rmsR = calibrate(objpointsR, imgpointsR, (w, h), "Right")

print(f"\n[Summary] Left RMS: {rmsL:.4f}, Right RMS: {rmsR:.4f}")

