import cv2
import numpy as np

# === SETTINGS ===
LEFT_ID = 2   # Replace with your left camera ID
RIGHT_ID = 4  # Replace with your right camera ID
Q = np.load('q_matrix.npy')

# Load stereo rectification maps (you must create these during stereoRectify)
left_map1 = np.load("left_map1.npy")
left_map2 = np.load("left_map2.npy")
right_map1 = np.load("right_map1.npy")
right_map2 = np.load("right_map2.npy")

# Stereo matcher
stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)

# Initialize cameras
camL = cv2.VideoCapture(LEFT_ID)
camR = cv2.VideoCapture(RIGHT_ID)

# Set resolution (optional, match with your calibration!)
camL.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camL.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camR.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camR.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Global for click
last_point = None

def mouse_callback(event, x, y, flags, param):
    global last_point
    if event == cv2.EVENT_LBUTTONDOWN:
        last_point = (x, y)

cv2.namedWindow("Disparity")
cv2.setMouseCallback("Disparity", mouse_callback)

while True:
    retL, frameL = camL.read()
    retR, frameR = camR.read()

    if not retL or not retR:
        print("Failed to grab frames.")
        break

    # Rectify
    rectL = cv2.remap(frameL, left_map1, left_map2, cv2.INTER_LINEAR)
    rectR = cv2.remap(frameR, right_map1, right_map2, cv2.INTER_LINEAR)

    # Convert to grayscale
    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

    # Compute disparity
    disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0

    # Reproject to 3D
    points_3D = cv2.reprojectImageTo3D(disparity, Q)

    # Normalize disparity for display
    disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
    disp_vis = np.uint8(disp_vis)

    if last_point:
        x, y = last_point
        X, Y, Z = points_3D[y, x]
        dist = np.sqrt(X**2 + Y**2 + Z**2)

        # Draw circle and display text
        cv2.circle(disp_vis, (x, y), 5, (255, 255, 255), -1)
        cv2.putText(disp_vis, f"{dist:.2f} units", (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)

    cv2.imshow("Disparity", disp_vis)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()

