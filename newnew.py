import cv2
import numpy as np

# === Load Calibration Data ===
Q = np.load("q_matrix.npy")

left_map1 = np.load("left_map1.npy")
left_map2 = np.load("left_map2.npy")
right_map1 = np.load("right_map1.npy")
right_map2 = np.load("right_map2.npy")

LEFT_ID = 2
RIGHT_ID = 4

camL = cv2.VideoCapture(LEFT_ID)
camR = cv2.VideoCapture(RIGHT_ID)

stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=16*6,
    blockSize=5,
    P1=8 * 3 * 5 ** 2,
    P2=32 * 3 * 5 ** 2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32
)

clicked_point = None

def on_mouse_click(event, x, y, flags, param):
    global clicked_point
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)

cv2.namedWindow("RGB + Depth")
cv2.setMouseCallback("RGB + Depth", on_mouse_click)

print("[*] Press 'q' to quit")

while True:
    retL, frameL = camL.read()
    retR, frameR = camR.read()

    if not retL or not retR:
        print("[!] Failed to grab frames.")
        break

    rectL = cv2.remap(frameL, left_map1, left_map2, cv2.INTER_LINEAR)
    rectR = cv2.remap(frameR, right_map1, right_map2, cv2.INTER_LINEAR)

    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

    disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0

    # Reproject to 3D
    points_3D = cv2.reprojectImageTo3D(disparity, Q)

    # Normalize for visualization
    disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
    disp_vis = np.uint8(disp_vis)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_INFERNO)

    if clicked_point:
        x, y = clicked_point
        if 0 <= x < disparity.shape[1] and 0 <= y < disparity.shape[0]:
            d = disparity[y, x]
            if d > 0:
                X, Y, Z = points_3D[y, x]
                label = f"{Z:.2f} m"
                cv2.circle(disp_color, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(disp_color, label, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            else:
                cv2.putText(disp_color, "Invalid disparity", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    combined = np.hstack((rectL, disp_color))
    cv2.imshow("RGB + Depth", combined)

    key = cv2.waitKey(1)
    if key & 0xFF == ord('q'):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()

