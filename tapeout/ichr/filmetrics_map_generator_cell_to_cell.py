# -*- coding: utf-8 -*-
"""
Created on Wed Dec 10 12:46:43 2025

@author: tusha
"""



import gdspy
import numpy as np
import csv
import re
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. Extract electrode bounding-box coordinates from GDS
# ------------------------------------------------------------
def extract_absolute_ppln_coords(gds_path, topcell_name=None):
    lib = gdspy.GdsLibrary(infile=gds_path)
    topcells = lib.top_level()
    if not topcells:
        raise ValueError("No top-level cells found.")

    top = lib.cells[topcell_name] if topcell_name else topcells[-1]

    pattern = re.compile(r"^Adaptive_poled_electrode[_-]?\d*$", re.IGNORECASE)
    coords = []

    def traverse(cell, parent_transform=np.eye(3)):
        for ref in cell.references:
            T = np.eye(3)
            # Rotation
            if ref.rotation:
                ang = np.deg2rad(ref.rotation)
                R = np.array([[np.cos(ang), -np.sin(ang), 0],
                              [np.sin(ang),  np.cos(ang), 0],
                              [0, 0, 1]])
                T = R @ T
            # Mirror
            if ref.x_reflection:
                M = np.array([[1,0,0],[0,-1,0],[0,0,1]])
                T = M @ T
            # Translation
            T[:2,2] = ref.origin
            transform = parent_transform @ T

            if ref.ref_cell and pattern.match(ref.ref_cell.name):
                bbox = ref.ref_cell.get_bounding_box()
                if bbox is not None:
                    corners = np.hstack([bbox, np.ones((2,1))])
                    transformed = (transform @ corners.T).T[:, :2]
                    xmin, ymin = transformed[0]
                    xmax, ymax = transformed[1]
                    y_center = (ymin + ymax)/2
                    coords.append({
                        "cell_name": ref.ref_cell.name,
                        "xmin": (xmin + 1.667)/1000,
                        "xmax": (xmax - 1.667)/1000,
                        "y": y_center/1000
                    })
            if ref.ref_cell:
                traverse(ref.ref_cell, transform)

    traverse(top)
    return coords

# ------------------------------------------------------------
# 2. Generate points along each electrode with user-defined spacing
# ------------------------------------------------------------
def generate_points_for_electrode(x1, y1, x2, y2, step_mm=0.025):
    length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    n_pts = max(1, int(length / step_mm))
    t = np.linspace(0, 1, n_pts + 1)
    xs = x1 + t * (x2 - x1)
    ys = y1 + t * (y2 - y1)
    pts = [(round(x,3), round(y,3)) for x, y in zip(xs, ys)]
    start = pts[0]
    end   = pts[-1]
    mid   = pts[1:-1]
    return start, end, mid

# ------------------------------------------------------------
# 3. Plotting
# ------------------------------------------------------------
def plot_all(electrodes, mid_pts, start_pts, end_pts):
    plt.figure(figsize=(12, 6))
    # Electrode lines (orange)
    for e in electrodes:
        plt.plot([e["xmin"], e["xmax"]], [e["y"], e["y"]], color="orange", linewidth=2)
    # Midpoints (blue)
    if mid_pts:
        xs, ys = zip(*mid_pts)
        plt.scatter(xs, ys, s=5, color="blue")
    # Starts (green)
    if start_pts:
        xs, ys = zip(*start_pts)
        plt.scatter(xs, ys, s=40, color="green")
    # Ends (red)
    if end_pts:
        xs, ys = zip(*end_pts)
        plt.scatter(xs, ys, s=40, color="red")
    plt.gca().set_aspect("equal")
    plt.grid(True)
    plt.xlabel("X (mm)")
    plt.ylabel("Y (mm)")
    plt.title("Electrodes with Sampling Points")
    plt.show()

# ------------------------------------------------------------
# 4. Main process
# ------------------------------------------------------------
def process_all(
    gds_path,
    topcell_name,
    full_csv_path,
    filmetrics_csv_path,
    alignment_pts,
    mapping_resolution_mm=0.025
):
    electrodes = extract_absolute_ppln_coords(gds_path, topcell_name)
    all_start, all_end, all_mid = [], [], []

    # Generate points for each electrode
    for e in electrodes:
        start, end, mid = generate_points_for_electrode(
            e["xmin"], e["y"], e["xmax"], e["y"], step_mm=mapping_resolution_mm
        )
        all_start.append(start)
        all_end.append(end)
        all_mid.extend(mid)

    # ---- Write full diagnostic CSV ----
    with open(full_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_mm","y_mm","type"])
        for p in all_start: w.writerow([p[0], p[1], "start"])
        for p in all_end:   w.writerow([p[0], p[1], "end"])
        for p in all_mid:   w.writerow([p[0], p[1], "mid"])
        w.writerow([])
        w.writerow(["cell_name","xmin","xmax","y"])
        for e in electrodes:
            w.writerow([e["cell_name"], e["xmin"], e["xmax"], e["y"]])
    print(f"✔ Full CSV saved: {full_csv_path}")

    # ---- Write Filmetrics CSV (per-electrode order) ----
    filmetrics_pts = []
    # Manual alignment points first
    filmetrics_pts.extend(alignment_pts)
    # Per-electrode: start → mid → end
    for e in electrodes:
        start, end, mid = generate_points_for_electrode(
            e["xmin"], e["y"], e["xmax"], e["y"], step_mm=mapping_resolution_mm
        )
        filmetrics_pts.append(start)
        filmetrics_pts.extend(mid)
        filmetrics_pts.append(end)
    # Save
    with open(filmetrics_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_mm","y_mm"])
        for p in filmetrics_pts:
            w.writerow([p[0], p[1]])
    print(f"✔ Filmetrics CSV saved: {filmetrics_csv_path}")
    print(f"   → Total points: {len(filmetrics_pts)}")

    # ---- Plot everything ----
    plot_all(electrodes, all_mid, all_start, all_end)

#%% Main
if __name__ == "__main__":
    # <<< USER INPUT: 2 alignment marker coordinates *in mm* >>>
    alignment_pts = [
        (-15.750, 11.250),  # Alignment 1
        (15.750, -11.250)   # Alignment 2
    ]
    # <<< USER INPUT: mapping resolution in mm >>>
    mapping_resolution_mm = 0.200 # 50 µm spacing, change as needed

    process_all(
        gds_path=r"G:/My Drive/MJ Yu Research/Mask/20251209_Inspired_v8.gds",
        topcell_name="toplevel",
        full_csv_path=r"G:/My Drive/MJ Yu Research/Mask/fimetrics map/Inspired_v8_electrode_coordinates2.csv",
        filmetrics_csv_path=r"G:/My Drive/MJ Yu Research/Mask/fimetrics map/Inspired_v8_fimetrics_input2.csv",
        alignment_pts=alignment_pts,
        mapping_resolution_mm=mapping_resolution_mm
    )
