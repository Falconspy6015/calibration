import cv2
import numpy as np

LEFT_ID = 2
RIGHT_ID = 0
width, height = 640, 480

# === Load maps ===
data = np.load("calibration_data.npz")
left_map1, left_map2 = data["left_map1"], data["left_map2"]
right_map1, right_map2 = data["right_map1"], data["right_map2"]
Q = data["Q"]

# === Cameras ===
camL = cv2.VideoCapture(LEFT_ID)
camR = cv2.VideoCapture(RIGHT_ID)
camL.set(3, width)
camL.set(4, height)
camR.set(3, width)
camR.set(4, height)

# === Window + Trackbars ===
cv2.namedWindow("Depth Map")

def nothing(x): pass

cv2.createTrackbar("numDisparities", "Depth Map", 6, 10, nothing)  # 6 → 96, 10 → 160
cv2.createTrackbar("blockSize", "Depth Map", 5, 15, nothing)
cv2.createTrackbar("uniquenessRatio", "Depth Map", 10, 20, nothing)
cv2.createTrackbar("speckleWindowSize", "Depth Map", 100, 200, nothing)
cv2.createTrackbar("speckleRange", "Depth Map", 32, 64, nothing)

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

    # Get trackbar values
    numDisp = cv2.getTrackbarPos("numDisparities", "Depth Map") * 16
    blockSize = cv2.getTrackbarPos("blockSize", "Depth Map")
    blockSize = blockSize if blockSize % 2 == 1 else blockSize + 1
    if blockSize < 3: blockSize = 3

    uniq = cv2.getTrackbarPos("uniquenessRatio", "Depth Map")
    speckleWin = cv2.getTrackbarPos("speckleWindowSize", "Depth Map")
    speckleRng = cv2.getTrackbarPos("speckleRange", "Depth Map")

    P1 = 8 * 3 * blockSize**2
    P2 = 32 * 3 * blockSize**2

    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=numDisp,
        blockSize=blockSize,
        P1=P1,
        P2=P2,
        disp12MaxDiff=1,
        uniquenessRatio=uniq,
        speckleWindowSize=speckleWin,
        speckleRange=speckleRng
    )

    disp = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
    disp_vis = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_INFERNO)

    # Center pixel depth
    center_disp = disp[height//2, width//2]
    if center_disp > 0:
        depth = Q[2,3] / (center_disp + 1e-6)
        cv2.putText(disp_color, f"Depth: {depth:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Depth Map", disp_color)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()

