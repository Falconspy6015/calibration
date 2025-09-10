import cv2
import numpy as np
import open3d as o3d
import time
import matplotlib.pyplot as plt

# ==== CONFIGURATION ====
LEFT_ID = 2
RIGHT_ID = 0
width, height = 640, 480

# Load calibration
data = np.load("calibration_data.npz")
left_map1, left_map2 = data["left_map1"], data["left_map2"]
right_map1, right_map2 = data["right_map1"], data["right_map2"]
Q = data["Q"]

# Stereo matching config
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=16 * 7,  # 112
    blockSize=3,
    P1=8 * 3 * 3**2,
    P2=32 * 3 * 3**2,
    disp12MaxDiff=1,
    uniquenessRatio=20,
    speckleWindowSize=0,
    speckleRange=64
)

# === CAMERA SETUP ===
camL = cv2.VideoCapture(LEFT_ID)
camR = cv2.VideoCapture(RIGHT_ID)
camL.set(3, width)
camL.set(4, height)
camR.set(3, width)
camR.set(4, height)

# === POINT CLOUD VIS ===
vis = o3d.visualization.Visualizer()
vis.create_window("Live Point Cloud", width=960, height=540)
pcd = o3d.geometry.PointCloud()
vis.add_geometry(pcd)

render_option = vis.get_render_option()
render_option.background_color = np.asarray([0, 0, 0])
render_option.point_size = 3.0
render_option.show_coordinate_frame = True
render_option.point_show_normal = False

# Add coordinate frame manually to help with orientation
coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
vis.add_geometry(coord_frame)

# Flag for first time setup
first_frame = True

print("[*] Running live stereo → point cloud. Press Ctrl+C or close window to exit.")

try:
    while True:
        start = time.time()

        # Capture frames
        retL, frameL = camL.read()
        retR, frameR = camR.read()
        if not retL or not retR:
            print("[!] Camera frame failed")
            break

        # Rectify
        rectL = cv2.remap(frameL, left_map1, left_map2, cv2.INTER_LINEAR)
        rectR = cv2.remap(frameR, right_map1, right_map2, cv2.INTER_LINEAR)

        grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

        # Compute disparity
        disp = stereo.compute(grayL, grayR).astype(np.float32) / 16.0

        # Debug view of disparity
        disp_vis = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imshow("Disparity", disp_vis)
        cv2.waitKey(1)

        # Reproject to 3D
        points_3D = cv2.reprojectImageTo3D(disp, Q)
        max_disp = stereo.getNumDisparities()
        mask = (disp > 0.1) & (disp < max_disp) & np.isfinite(points_3D[:, :, 2])
        points = points_3D[mask]

        # Convert to RGB and apply mask
        rectL_rgb = cv2.cvtColor(rectL, cv2.COLOR_BGR2RGB)
        colors = rectL_rgb[mask]

        print(f"[DEBUG] Raw 3D Points: {points_3D.shape}, After disp mask: {points.shape}")

        # Filter Z-depth to 0.1–100 meters for initial visualization
        z = points[:, 2]
        valid_z = np.logical_and(z > 0.1, z < 100.0)
        points = points[valid_z]
        colors = colors[valid_z]

        print(f"[DEBUG] After Z-filter: {points.shape}")

        if points.shape[0] == 0:
            print("[!] No valid 3D points")
            continue

        # Reorient to match Open3D convention
        points[:, 1] *= -1  # Flip Y
        points[:, 2] *= -1  # Flip Z

        # Downsample
        sample_idx = np.random.choice(len(points), size=min(30000, len(points)), replace=False)
        sampled_pts = points[sample_idx]
        sampled_clr = colors[sample_idx] / 255.0

        # Update Open3D point cloud
        pcd.points = o3d.utility.Vector3dVector(sampled_pts)
        pcd.colors = o3d.utility.Vector3dVector(sampled_clr)

        vis.update_geometry(pcd)

        if first_frame:
            bbox = pcd.get_axis_aligned_bounding_box()
            vis.reset_view_point(True)
            vis.get_view_control().set_lookat(bbox.get_center())
            vis.get_view_control().set_zoom(0.7)
            first_frame = False

        vis.poll_events()
        vis.update_renderer()

        # FPS and stats
        elapsed = time.time() - start
        fps = 1.0 / elapsed
        mean_depth = np.mean(points[:, 2])
        std_depth = np.std(points[:, 2])
        print(f"[FPS: {fps:.1f}] Points: {len(points):,}  Depth Mean: {mean_depth:.2f}m  Std: {std_depth:.2f}m")

except KeyboardInterrupt:
    print("\n[✓] Exiting...")

camL.release()
camR.release()
vis.destroy_window()
cv2.destroyAllWindows()

