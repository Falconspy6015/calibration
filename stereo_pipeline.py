import cv2
import numpy as np
import os
import sys
from glob import glob

# === CONFIG ===
LEFT_ID = 2
RIGHT_ID = 4
width, height = 640, 480   # resolution for calibration & live
CHECKERBOARD = (9, 6)      # inside corners

# === MODE ===
if len(sys.argv) < 2:
    print("Usage: python3 stereo_pipeline.py [capture|calibrate|depth]")
    exit(0)
mode = sys.argv[1]

# === CAPTURE calibration images ===
if mode == "capture":
    os.makedirs("calib_images/left", exist_ok=True)
    os.makedirs("calib_images/right", exist_ok=True)
    camL = cv2.VideoCapture(LEFT_ID)
    camR = cv2.VideoCapture(RIGHT_ID)
    camL.set(3, width)
    camL.set(4, height)
    camR.set(3, width)
    camR.set(4, height)

    idx = 0
    print("[*] Press space to capture, 'q' to quit.")
    while True:
        retL, frameL = camL.read()
        retR, frameR = camR.read()
        both = np.hstack((frameL, frameR))
        cv2.imshow("Capture", both)
        key = cv2.waitKey(1)
        if key == ord(' '):
            cv2.imwrite(f"calib_images/left/left_{idx}.jpg", frameL)
            cv2.imwrite(f"calib_images/right/right_{idx}.jpg", frameR)
            print(f"[✓] Saved pair {idx}")
            idx += 1
        elif key == ord('q'):
            break
    camL.release()
    camR.release()
    cv2.destroyAllWindows()

# === CALIBRATE and save maps ===
elif mode == "calibrate":
    criteria = (cv2.TermCriteria_EPS + cv2.TermCriteria_MAX_ITER, 30, 0.001)
    objp = np.zeros((CHECKERBOARD[0]*CHECKERBOARD[1],3), np.float32)
    objp[:,:2] = np.mgrid[0:CHECKERBOARD[0],0:CHECKERBOARD[1]].T.reshape(-1,2)

    objpoints = []
    imgpointsL = []
    imgpointsR = []

    imagesL = sorted(glob('calib_images/left/*.jpg'))
    imagesR = sorted(glob('calib_images/right/*.jpg'))

    for imgL_path, imgR_path in zip(imagesL, imagesR):
        imgL = cv2.imread(imgL_path)
        imgR = cv2.imread(imgR_path)
        grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

        retL, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD, None)
        retR, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD, None)

        if retL and retR:
            objpoints.append(objp)
            imgpointsL.append(cv2.cornerSubPix(grayL, cornersL, (11,11), (-1,-1), criteria))
            imgpointsR.append(cv2.cornerSubPix(grayR, cornersR, (11,11), (-1,-1), criteria))
            print(f"[✓] Corners found in pair: {os.path.basename(imgL_path)}")
        else:
            print(f"[✗] Skipped pair: {os.path.basename(imgL_path)}")

    # Calibration
    _, mtxL, distL, _, _ = cv2.calibrateCamera(objpoints, imgpointsL, (width,height), None, None)
    _, mtxR, distR, _, _ = cv2.calibrateCamera(objpoints, imgpointsR, (width,height), None, None)

    # Stereo calibration
    flags = cv2.CALIB_FIX_INTRINSIC
    _, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
        objpoints, imgpointsL, imgpointsR,
        mtxL, distL, mtxR, distR,
        (width,height),
        criteria=criteria, flags=flags)

    # Rectification
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        mtxL, distL, mtxR, distR, (width,height), R, T, alpha=0)

    left_map1, left_map2 = cv2.initUndistortRectifyMap(mtxL, distL, R1, P1, (width,height), cv2.CV_16SC2)
    right_map1, right_map2 = cv2.initUndistortRectifyMap(mtxR, distR, R2, P2, (width,height), cv2.CV_16SC2)

    np.savez("calibration_data.npz",
        mtxL=mtxL, distL=distL, mtxR=mtxR, distR=distR, R=R, T=T,
        left_map1=left_map1, left_map2=left_map2,
        right_map1=right_map1, right_map2=right_map2,
        Q=Q)
    print("[✓] Calibration done and maps saved to calibration_data.npz")

# === LIVE DEPTH ===
elif mode == "depth":
    data = np.load("calibration_data.npz")
    left_map1, left_map2 = data["left_map1"], data["left_map2"]
    right_map1, right_map2 = data["right_map1"], data["right_map2"]
    Q = data["Q"]

    camL = cv2.VideoCapture(LEFT_ID)
    camR = cv2.VideoCapture(RIGHT_ID)
    camL.set(3, width)
    camL.set(4, height)
    camR.set(3, width)
    camR.set(4, height)

    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=16*6,
        blockSize=5,
        P1=8*3*5**2,
        P2=32*3*5**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32
    )

    clicked_point = None
    distance = None

    def on_mouse(event, x, y, flags, param):
        global clicked_point
        if event == cv2.EVENT_LBUTTONDBLCLK:
            clicked_point = (x, y)

    cv2.namedWindow("Depth Map")
    cv2.setMouseCallback("Depth Map", on_mouse)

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

        # Reproject to 3D
        points_3D = cv2.reprojectImageTo3D(disp, Q)

        # Visualize
        disp_vis = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_INFERNO)

        if clicked_point:
            x, y = clicked_point
            X, Y, Z = points_3D[y, x]
            if Z > 0 and Z < 10000:  # filter invalid points
                distance = Z / 10.0  # convert mm → cm (if units are mm)
                text = f"{distance:.1f} cm"
                cv2.putText(disp_color, text, (x+10, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                cv2.circle(disp_color, (x, y), 5, (255,255,255), -1)

        cv2.imshow("Left Rectified", rectL)
        cv2.imshow("Depth Map", disp_color)
        key = cv2.waitKey(1)
        if key & 0xFF == ord('q'):
            break

    camL.release()
    camR.release()
    cv2.destroyAllWindows()


