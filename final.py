import cv2
import numpy as np

# === Load Q Matrix ===
Q = np.load("q_matrix.npy")

# === Load Rectification Maps ===
left_map1 = np.load("left_map1.npy")
left_map2 = np.load("left_map2.npy")
right_map1 = np.load("right_map1.npy")
right_map2 = np.load("right_map2.npy")

# === Stereo Camera IDs ===
LEFT_ID = 2
RIGHT_ID = 4

camL = cv2.VideoCapture(LEFT_ID)
camR = cv2.VideoCapture(RIGHT_ID)

# === StereoSGBM Setup ===
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=16*6,  # Must be divisible by 16
    blockSize=5,
    P1=8*3*5**2,
    P2=32*3*5**2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32
)

# === Video Writer Setup ===
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("depth_demo.avi", fourcc, 10.0, (1280, 480))  # Adjust resolution if needed

print("[*] Press 'q' to stop recording.")

while True:
    retL, frameL = camL.read()
    retR, frameR = camR.read()

    if not retL or not retR:
        print("Frame grab failed.")
        break

    rectL = cv2.remap(frameL, left_map1, left_map2, cv2.INTER_LINEAR)
    rectR = cv2.remap(frameR, right_map1, right_map2, cv2.INTER_LINEAR)

    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

    disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0

    # Optional: Convert to depth (in meters)
    # depth = Q[2,3] * Q[3,2] / (disparity + Q[3,3])  # Simplified, may require tweaking

    # Visualization
    disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
    disp_vis = np.uint8(disp_vis)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_INFERNO)

    combined = np.hstack((rectL, disp_color))
    out.write(combined)
    cv2.imshow("RGB (Left) + Depth Map", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camL.release()
camR.release()
out.release()
cv2.destroyAllWindows()

