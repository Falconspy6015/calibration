import cv2
import numpy as np
import os

# === Settings ===
CHECKERBOARD = (9, 6)
LEFT_ID = 2
RIGHT_ID = 4
SAVE_DIR = "calib_images_manual"
MAX_IMAGES = 20

os.makedirs(f"{SAVE_DIR}/left", exist_ok=True)
os.makedirs(f"{SAVE_DIR}/right", exist_ok=True)

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Prepare object points
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

objpointsL, imgpointsL = [], []
objpointsR, imgpointsR = [], []

camL = cv2.VideoCapture(LEFT_ID)
camR = cv2.VideoCapture(RIGHT_ID)

count = 0
print("[*] Press 's' to save image pair (if corners found), 'q' to quit.")

while count < MAX_IMAGES:
    retL, frameL = camL.read()
    retR, frameR = camR.read()

    if not retL or not retR:
        print("[!] Failed to capture frames.")
        break

    dispL = frameL.copy()
    dispR = frameR.copy()

    grayL = cv2.cvtColor(frameL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(frameR, cv2.COLOR_BGR2GRAY)

    ret1, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD, None)
    ret2, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD, None)

    if ret1:
        cornersL = cv2.cornerSubPix(grayL, cornersL, (11,11), (-1,-1), criteria)
        dispL = cv2.drawChessboardCorners(dispL, CHECKERBOARD, cornersL, ret1)

    if ret2:
        cornersR = cv2.cornerSubPix(grayR, cornersR, (11,11), (-1,-1), criteria)
        dispR = cv2.drawChessboardCorners(dispR, CHECKERBOARD, cornersR, ret2)

    # Show both images
    cv2.imshow('Left Camera', dispL)
    cv2.imshow('Right Camera', dispR)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        if ret1 and ret2:
            objpointsL.append(objp)
            imgpointsL.append(cornersL)
            objpointsR.append(objp)
            imgpointsR.append(cornersR)

            cv2.imwrite(f"{SAVE_DIR}/left/left_{count}.jpg", frameL)
            cv2.imwrite(f"{SAVE_DIR}/right/right_{count}.jpg", frameR)

            print(f"[+] Saved image pair {count + 1}")
            count += 1
        else:
            print("[-] Checkerboard not detected in both views.")

    elif key == ord('q'):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()

if count == 0:
    print("[!] No valid captures. Exiting.")
    exit(1)

# === Calibration ===
def calibrate(objpoints, imgpoints, shape, label):
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, shape[::-1], None, None
    )
    print(f"\n[{label} Camera Calibration]")
    print("Camera matrix:\n", mtx)
    print("Distortion coefficients:\n", dist)
    return mtx, dist, rvecs, tvecs

h, w = grayL.shape[:2]
mtxL, distL, rvecsL, tvecsL = calibrate(objpointsL, imgpointsL, (w, h), "Left")
mtxR, distR, rvecsR, tvecsR = calibrate(objpointsR, imgpointsR, (w, h), "Right")

np.savez("calibration_left.npz", mtx=mtxL, dist=distL)
np.savez("calibration_right.npz", mtx=mtxR, dist=distR)

print("\n[*] Calibration done and saved.")

