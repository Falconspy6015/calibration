import cv2
import numpy as np
import os

# Settings
CHECKERBOARD = (9, 6)    # adjust if yours is different
LEFT_ID, RIGHT_ID = 2, 4
SAVE_DIR = "calib_images_clean"
NUM_IMAGES = 30   # target number

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

os.makedirs(f"{SAVE_DIR}/left", exist_ok=True)
os.makedirs(f"{SAVE_DIR}/right", exist_ok=True)

camL = cv2.VideoCapture(LEFT_ID)
camR = cv2.VideoCapture(RIGHT_ID)

count = 0
print("[*] Press 's' to save if checkerboard found on BOTH views. 'q' to quit.")

while count < NUM_IMAGES:
    retL, frameL = camL.read()
    retR, frameR = camR.read()
    if not retL or not retR:
        print("[!] Failed to grab frames.")
        break

    grayL = cv2.cvtColor(frameL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(frameR, cv2.COLOR_BGR2GRAY)

    ret1, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD, None)
    ret2, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD, None)

    dispL, dispR = frameL.copy(), frameR.copy()
    if ret1:
        cornersL = cv2.cornerSubPix(grayL, cornersL, (11,11), (-1,-1), criteria)
        cv2.drawChessboardCorners(dispL, CHECKERBOARD, cornersL, ret1)
    if ret2:
        cornersR = cv2.cornerSubPix(grayR, cornersR, (11,11), (-1,-1), criteria)
        cv2.drawChessboardCorners(dispR, CHECKERBOARD, cornersR, ret2)

    cv2.imshow('Left', dispL)
    cv2.imshow('Right', dispR)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        if ret1 and ret2:
            cv2.imwrite(f"{SAVE_DIR}/left/left_{count}.jpg", frameL)
            cv2.imwrite(f"{SAVE_DIR}/right/right_{count}.jpg", frameR)
            print(f"[+] Saved pair {count+1}/{NUM_IMAGES}")
            count += 1
        else:
            print("[-] Checkerboard not found in both views.")
    elif key == ord('q'):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()
print("[✓] Capture done. Move to calibration.")

