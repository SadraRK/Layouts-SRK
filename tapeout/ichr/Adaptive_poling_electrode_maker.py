# -*- coding: utf-8 -*-
"""
Created on Thu Dec 11 23:31:54 2025

@author: tusha
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Dec 11 22:45:08 2025

@author: tusha
"""

# adaptive_poling_pipeline.py
# Full pipeline: Filmetrics averaging -> electrode segmentation -> per-electrode adaptive poling
# Usage: update the file paths in the __main__ section and run.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core.layers import Layers
from layout.core.qrcodes import add_coordinate_qrcode

# ---------------------------
# Helper: robust fimap reader
# ---------------------------
def read_fimap_like(filepath, x_col="Die x (mm)", y_col="Die y (mm)", thickness_col="Site 1 Layer 1 Thickness (nm)", ignore_first_n=2):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    # find header index
    header_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith(f'"{x_col}"'):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Header starting with '{x_col}' not found in {filepath}")

    column_names = [c.strip('"') for c in lines[header_idx].strip().split(',')]

    data_lines = []
    for line in lines[header_idx + 1:]:
        parts = line.strip().split(',')
        if len(parts) != len(column_names):
            break
        data_lines.append(parts)

    df = pd.DataFrame(data_lines, columns=column_names)
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.dropna(subset=[x_col, y_col, thickness_col]).reset_index(drop=True)
    df = df.iloc[ignore_first_n:].reset_index(drop=True)
    return df[[x_col, y_col, thickness_col]].copy()

# ---------------------------
# Segment electrodes by jumps in X or Y
# ---------------------------
def segment_electrodes(df_xy_th, jump_threshold_mm=0.1):
    x = df_xy_th.iloc[:, 0].to_numpy()
    y = df_xy_th.iloc[:, 1].to_numpy()
    N = len(x)
    if N == 0:
        return []

    groups = []
    start = 0
    for i in range(1, N):
        dx = abs(x[i] - x[i-1])
        dy = abs(y[i] - y[i-1])
        if dx > jump_threshold_mm or dy > jump_threshold_mm:
            if (i - start) == 1:
                raise ValueError(f"ERROR: electrode with only ONE mapping point detected at file index {start}.")
            groups.append((start, i))
            start = i
    if (N - start) == 1:
        raise ValueError(f"ERROR: final electrode contains only ONE mapping point (index {start}).")
    groups.append((start, N))

    electrodes = []
    for s, e in groups:
        electrodes.append(df_xy_th.iloc[s:e].reset_index(drop=True))
    return electrodes

def detect_electrodes(filepath, layer=(42,0), label_layer=None):
    dat = gf.read.import_gds(filepath)

    if isinstance(layer, int):
        layer = (layer, 0)
    if label_layer is None:
        label_layer = (layer[0], 1)

    rectangles = dat.flatten(layer)
    rect_centers = []
    rect_lengths = []

    for rect in rectangles:
        if hasattr(rect, 'bounding_box'):
            box = rect.bounding_box()
            xmin, ymin = box[0]
            xmax, ymax = box[1]
            center = ((xmin + xmax) / 2, (ymin + ymax) / 2)

            rect_centers.append(center)
            rect_lengths.append(xmax - xmin)

    rect_centers = np.array(rect_centers)
    rect_lengths = np.array(rect_lengths)

    labels = dat.get_labels(layer=label_layer)

    results = []

    for label in labels:
        dist = rect_centers - np.array([label.origin])
        dist = np.linalg.norm(dist, axis=1)
        rect_index = np.argmin(dist)

        kwargs = {}

        for kwarg in label.text.split('\n'):
            if '=' in kwarg:
                key, value = kwarg.split('=', 1)
                try:
                    value = float(value)
                except ValueError:
                    value = value.strip()
                kwargs[key.strip()] = value
            else:
                kwargs["name"] = kwarg.strip()

        result = {
            "raw": label.text,
            "center": rect_centers[rect_index],
            "length": rect_lengths[rect_index],
            "kwargs": kwargs
        }

        results.append(result)

    return results


# ---------------------------
# generate_k_vectors
# ---------------------------
def generate_k_vectors(file_path_neff_data, neff_thickness_nm_columns, target_wavelengths_um, ln_thickness_nm):
    df_neff = pd.read_csv(file_path_neff_data)
    wavelength_um = df_neff.iloc[:, 0].values
    neff_data_all_thicknesses = df_neff.iloc[:, 1:1+len(neff_thickness_nm_columns)].values

    min_raw_wavelength = wavelength_um.min()
    max_raw_wavelength = wavelength_um.max()

    k_ff_rows = []
    k_sh_rows = []

    for current_ln_thickness_nm in ln_thickness_nm:
        neff_vs_wavelength = []
        for k in range(len(wavelength_um)):
            n_eff_across_thicknesses = neff_data_all_thicknesses[k, :]
            f_interp = interp1d(neff_thickness_nm_columns, n_eff_across_thicknesses, kind='linear', fill_value='extrapolate')
            neff_val = f_interp(current_ln_thickness_nm)
            neff_vs_wavelength.append(neff_val)
        neff_vs_wavelength = np.array(neff_vs_wavelength)

        neff_ff = np.interp(target_wavelengths_um, wavelength_um, neff_vs_wavelength)
        sh_wavelengths = target_wavelengths_um / 2.0
        sh_wavelengths_clipped = np.clip(sh_wavelengths, min_raw_wavelength, max_raw_wavelength)
        neff_sh = np.interp(sh_wavelengths_clipped, wavelength_um, neff_vs_wavelength)

        k_ff = (2.0 * np.pi * neff_ff) / target_wavelengths_um
        k_sh = (2.0 * np.pi * neff_sh) / sh_wavelengths
        k_ff_rows.append(k_ff)
        k_sh_rows.append(k_sh)

    k_ff_matrix = np.array(k_ff_rows)
    k_sh_matrix = np.array(k_sh_rows)
    return k_ff_matrix, k_sh_matrix

# ---------------------------
# compute_adaptive_poling_profile
# ---------------------------
def compute_adaptive_poling_profile(k_ff_matrix, k_sh_matrix, position_um, target_wavelengths_um, wavelength_um):
    num_positions = len(position_um)
    adaptive_poling_um = np.zeros(num_positions)
    for i in range(num_positions):
        k_ff_vs_lambda = k_ff_matrix[i, :]
        k_sh_vs_lambda = k_sh_matrix[i, :]
        k_ff = np.interp(wavelength_um, target_wavelengths_um, k_ff_vs_lambda)
        k_sh = np.interp(wavelength_um, target_wavelengths_um, k_sh_vs_lambda)
        delta_k = k_sh - 2.0 * k_ff
        if np.abs(delta_k) < 1e-6:
            adaptive_poling_um[i] = np.nan
        else:
            adaptive_poling_um[i] = 2.0 * np.pi / delta_k
    return adaptive_poling_um

# ---------------------------
# discretize_adaptive_profile
# ---------------------------
# def discretize_adaptive_profile(continuous_profile_um, continuous_positions_um, total_length_um):
#     discretized_poling_periods = []
#     section_boundaries_um = [0.0]
#     current_position_um = 0.0
#     if np.isnan(continuous_profile_um).any():
#         raise ValueError("Adaptive poling profile contains NaN values (division by near-zero Δk). Check neff data or wavelength range.")
#     while current_position_um < total_length_um:
#         local_poling_period_um = np.interp(current_position_um, continuous_positions_um, continuous_profile_um)
#         rounded_poling_period = np.round(local_poling_period_um, 3)
#         if rounded_poling_period <= 0:
#             raise ValueError(f"Computed non-positive poling period: {rounded_poling_period} um at position {current_position_um} um")
#         discretized_poling_periods.append(rounded_poling_period)
#         current_position_um += rounded_poling_period
#         section_boundaries_um.append(current_position_um)
#     return np.array(discretized_poling_periods), np.array(section_boundaries_um)
import numpy as np
import sys, os
import gdsfactory as gf

@gf.cell
def ppln_electrode(
    period=None,
    range_x=(0, 10e3),
    max_length=1e3,
    duty_cycle=0.3,
    pad_size=(100, 100),
    pad_offset=20,
    pad_offset_x=0,
    electrode_gap=12.5,
    outer_gap=64,
    layer=(42, 0),
    window_layer=(43, 0),
    ppln_name="unnamed_ppln"
) -> gf.Component:
    print(ppln_name)
    cc = gf.Component(ppln_name)

    if period is None:
        period = 4

    total_length = np.abs(range_x[1] - range_x[0])
    num_segments = int(np.ceil(total_length / max_length))
    segment_length = total_length / num_segments

    pad_pad = 5
    pad_size_window = (pad_size[0] - 2*pad_pad, pad_size[1] - 2*pad_pad)

    pin_dictionary = {}

    x = range_x[0]
    segment_start = None
    c = gf.Component(ppln_name)
    i = 0

    while x < range_x[1]:
        if np.isscalar(period):
            data_period = period
        else:
            data_period = np.interp(x, period[0], period[1])
        pin_width = np.round(duty_cycle * data_period, 2)    # Round to the nearest .01 um = 10 nm

        if pin_width not in pin_dictionary:
            print(pin_width)
            pin_dictionary[pin_width] = ppln_pins(pin_width, electrode_gap, outer_gap, layer) # .flatten()

        d = c << pin_dictionary[pin_width]
        d.center = (x, 0)

        x += data_period

        # initialize segment_start
        if segment_start is None:
            segment_start = -pin_width/2

        if x - segment_start - pin_width > segment_length or x >= range_x[1]:
            segment_end = x - data_period + pin_width/2
            segment_x = (segment_start + segment_end) / 2


            c.flatten()

            for y in [-1, 1]:
                # Add connecting electrode segment
                c.add_ref(
                    gf.components.rectangle(
                        size=(segment_end - segment_start, pad_offset),
                        centered=True,
                        layer=layer
                    )
                ).move((segment_x, y * (pad_offset + outer_gap) / 2))

                # Add pads and window
                pad_position = (segment_x + pad_offset_x, y * (pad_size[1] + 2*pad_offset + outer_gap) / 2)
                c.add_ref(
                    gf.components.rectangle(size=pad_size, centered=True, layer=layer)
                ).move(pad_position)
                c.add_ref(
                    gf.components.rectangle(size=pad_size_window, centered=True, layer=window_layer)
                ).move(pad_position)

            # Label the current segment
            if num_segments == 1:
                current_name = ppln_name
            else:
                current_name = f"{ppln_name}_{i}"
            c.name = current_name
            c.add_label(
                current_name,
                position=(segment_x, 0),
                layer=(layer[0], 1)
            )
            c.add_ref(
                gf.components.text(current_name, size=20, layer=(layer[0], 0))
            ).move((segment_x + 60, 100))

            cc.add_ref(c)

            c = gf.Component()

            # Reset segment_start for the next segment
            segment_start = x - pin_width/2
            i += 1


    return cc

@gf.cell
def ppln_pins(
    pin_width : float = 1,
    electrode_gap : float = 12.5,
    outer_gap : float = 64,
    layer = (32, 0)
) -> gf.Component:
    c = gf.Component(
        # name=f"ppln_pin_w={pin_width}"
    )

    pin_length = (outer_gap - electrode_gap - pin_width) / 2

    arm = gf.components.rectangle(
        size=(pin_width, pin_length),
        centered=True,
        layer=layer
    ).get_polygons()[0]
    arm_tip = gf.components.circle(
        radius=pin_width/2,
        angle_resolution=10,
        layer=layer
    ).get_polygons()[0]

    for y in [-1, 1]:
        c.add_polygon(arm + (0, y * (outer_gap - pin_length) / 2), layer=layer)
        c.add_polygon(arm_tip + (0, y * (electrode_gap + pin_width) / 2), layer=layer)

    c.flatten()

    return c

# ---------------------------
# Main pipeline function
# ---------------------------
def full_adaptive_poling_pipeline(
    fimap_file1,
    fimap_file2,
    neff_csv_path,
    neff_thickness_nm_columns,
    electrode_wavelength_ranges,  # [(start_idx, end_idx, wavelength), ...]
    target_wavelengths_um=None,
    ignore_first_n=2,
    jump_threshold_mm=0.1,
    output_dir="adaptive_poling_output",
    plot_coords=False,
    plot_poling=False,
    gds_input="20251209_Inspired_v8.gds"
):
    dat = gf.read.import_gds(gds_input)
    c = gf.Component("FIN")
    c.add_ref(dat)

    os.makedirs(output_dir, exist_ok=True)

    # --- Read and average fimap files ---
    df1 = read_fimap_like(fimap_file1, ignore_first_n=ignore_first_n)
    df2 = read_fimap_like(fimap_file2, ignore_first_n=ignore_first_n)

    if len(df1) != len(df2):
        raise ValueError(f"Number of points mismatch: {len(df1)} vs {len(df2)}")

    x_col = df1.columns[0]; y_col = df1.columns[1]; t_col = df1.columns[2]
    x_all = df1[x_col].to_numpy()
    y_all = df1[y_col].to_numpy()
    t_all = 0.5 * (df1[t_col].to_numpy() + df2[t_col].to_numpy())

    df_avg = pd.DataFrame({x_col: x_all, y_col: y_all, "Thickness_nm": t_all})

    # --- Segment electrodes ---
    electrodes = segment_electrodes(df_avg[[x_col, y_col, "Thickness_nm"]], jump_threshold_mm=jump_threshold_mm)
    n_elec = len(electrodes)
    if n_elec == 0:
        raise RuntimeError("No electrodes detected.")

    # --- Plot detected coordinates ---
    if plot_coords:
        plt.figure(figsize=(8, 8))
        cmap = plt.get_cmap('tab20')
        for idx, el in enumerate(electrodes):
            xs = el.iloc[:,0].to_numpy()
            ys = el.iloc[:,1].to_numpy()
            plt.scatter(xs[0], ys[0], color='green', s=70, label='start' if idx==0 else "")
            if len(xs) > 2:
                plt.scatter(xs[1:-1], ys[1:-1], color='blue', s=15, label='mid' if idx==0 else "")
            plt.scatter(xs[-1], ys[-1], color='red', s=70, label='end' if idx==0 else "")
            plt.text(xs.mean(), ys.mean(), f"{idx+1}", fontsize=8, ha='center', va='center', color=cmap(idx % 20))
        plt.xlabel(f"{x_col} (mm) — local coordinates will be reset per electrode")
        plt.ylabel(f"{y_col} (mm)")
        plt.title("Detected Electrode Mapping Points (start=green, mid=blue, end=red)")
        plt.gca().set_aspect('equal', adjustable='box')
        plt.grid(True)
        plt.legend(loc='upper right', fontsize=9)
        plt.tight_layout()
        plt.show()

    if target_wavelengths_um is None:
        target_wavelengths_um = np.arange(1.50, 1.70 + 0.001, 0.001)

    electrode_results = []
    i = 0
    for idx, el in enumerate(electrodes):
        xs_mm = el.iloc[:,0].to_numpy()
        ys_mm = el.iloc[:,1].to_numpy()
        th_nm = el["Thickness_nm"].to_numpy()
        xs_mm_local = xs_mm - xs_mm.min()
        if len(xs_mm_local) < 2:
            raise ValueError(f"Electrode {idx+1} has fewer than 2 points after segmentation.")

        pos_um = xs_mm_local * 1000.0
        total_length_um = pos_um.max()

        # --- Determine wavelength for this electrode ---
        e_idx = idx + 1
        user_wavelength_um = None
        for start_idx, end_idx, λ in electrode_wavelength_ranges:
            if start_idx <= e_idx <= end_idx:
                user_wavelength_um = λ
                break
        if user_wavelength_um is None:
            raise ValueError(f"No wavelength defined for electrode {e_idx}")

        k_ff_mat, k_sh_mat = generate_k_vectors(
            file_path_neff_data=neff_csv_path,
            neff_thickness_nm_columns=np.array(neff_thickness_nm_columns),
            target_wavelengths_um=target_wavelengths_um,
            ln_thickness_nm=th_nm
        )

        adaptive_profile_um = compute_adaptive_poling_profile(
            k_ff_matrix=k_ff_mat,
            k_sh_matrix=k_sh_mat,
            position_um=pos_um,
            target_wavelengths_um=target_wavelengths_um,
            wavelength_um=user_wavelength_um
        )

        if np.isnan(adaptive_profile_um).any():
            raise ValueError(f"Adaptive poling profile for electrode {e_idx} contains NaNs.")

        print(pos_um, adaptive_profile_um)

        if True: #i == 0:
            name=f"poling_{i}"
            electrode_cell = ppln_electrode(
                period=(pos_um, adaptive_profile_um),
                range_x=(pos_um.min(), pos_um.max()),
                max_length=20e3,
                ppln_name=name
            )
            c.add_ref(electrode_cell).move((xs_mm.min() * 1e3, np.mean(ys_mm) * 1e3))

            # electrode_cell = ppln_electrode(
            #     period=(pos_um, adaptive_profile_um),
            #     range_x=(pos_um.min(), pos_um.max()),
            #     max_length=20e3,
            #     # ppln_name=name + "_test"
            #     ppln_name="test_" + name
            # )
            # c.add_ref(electrode_cell).move((xs_mm.min() * 1e3 + 150, np.mean(ys_mm) * 1e3 - 250))
        i += 1


    print(f"Done — processed {len(electrode_results)} electrodes. Outputs saved under: {os.path.abspath(output_dir)}")

    data = [
        ("2511_inspired_poling_v8",         ((-2, 2), (-1, 1)), (5e3, 10e3), (0, 0)),
        ("2511_inspired_poling_sqz_v8",     ((-4, 4), (-1, 1)), (5e3, 6e3), (0, 0)),
    ]

    def qrcode_array(data):
        c = gf.Component(name="qr_" + data[0])

        sx, sy = data[3]
        dx, dy = data[2]
        rx, ry = data[1]

        # for x in np.arange(-2.5, 3, 2):
        #     for y in np.arange(-1, 2, 2):
        for x in np.arange(rx[0], rx[1]+1, 1):
            for y in np.arange(ry[0], ry[1]+1, 1):
                X, Y = (x*dx + sx, y*dy + sy)
                add_coordinate_qrcode(
                    c,
                    (X, Y),
                    pattern_name=data[0],
                    layer=(42, 0),
                    scale=5,
                )

        return c

    c.add_ref(qrcode_array(data[0]))

    print("Writing GDS...")

    c.write_gds(gds_input.replace(".gds", "_qr.gds"), tolerance=1e-9)

    return electrode_results
#%%
# ---------------------------
# Example usage
# ---------------------------
if __name__ == "__main__":
    # FILMAP1 = r"G:/Shared drives/Nanoscale Nonlinear and Quantum Photonics Group/Fabrication/Filmetrics/Tushar/20251210_inspired_v8/inspired_v8_ne_no_coordinate_offset.fimap"
    # FILMAP2 = r"G:/Shared drives/Nanoscale Nonlinear and Quantum Photonics Group/Fabrication/Filmetrics/Tushar/20251210_inspired_v8/inspired_v8_no_no_coordinate_offset.fimap"

    # NEFF_CSV = r"G:/Shared drives/Nanoscale Nonlinear and Quantum Photonics Group/Projects/darpa-inspired/Simulations/neff_vs_wavelength_2_350_60_PECVD_oxide_cladded_Mgo_24p5_T_full.csv"


    if True:
        detect_electrodes("20260109_Inspired_v9.gds")

    else:
        FILMAP1 = r"inspired_v8_ne_no_coordinate_offset.fimap"
        FILMAP2 = r"inspired_v8_no_no_coordinate_offset.fimap"

        NEFF_CSV = r"neff_vs_wavelength_2_350_60_PECVD_oxide_cladded_Mgo_24p5_T_full.csv"

        NEFF_THICKNESS_COLUMNS = np.arange(590, 590 + 2*11, 2)

        OUTPUT_DIR = r"path/to/adaptive_poling_output"
        TARGET_WAVELENGTHS_UM = np.arange(1.50, 1.70 + 0.001, 0.001)

        # Define wavelength ranges by electrode index
        ELECTRODE_WAVELENGTH_RANGES = [
            (1, 12, 1.55),
            (13, 43, 1.55),
            (44, 74, 1.52),
            (75, 105, 1.58)
        ]

        results = full_adaptive_poling_pipeline(
            fimap_file1=FILMAP1,
            fimap_file2=FILMAP2,
            neff_csv_path=NEFF_CSV,
            neff_thickness_nm_columns=NEFF_THICKNESS_COLUMNS,
            electrode_wavelength_ranges=ELECTRODE_WAVELENGTH_RANGES,
            target_wavelengths_um=TARGET_WAVELENGTHS_UM,
            ignore_first_n=2,
            jump_threshold_mm=0.5,
            output_dir=OUTPUT_DIR,
            # plot_coords=True,
            # plot_poling=True
        )
