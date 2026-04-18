"""Interactive auxetic lattice shrink simulator.

Run with:
    python3 auxetic_shrink_sim.py
"""

import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.widgets import Button, RadioButtons, Slider


DEFAULT_LENGTH_MM = 6
DEFAULT_WIDTH_MM = 7
DEFAULT_CELL_PITCH_MM = 1.0
DEFAULT_THICKNESS_MM = 0.60
DEFAULT_PRINT_LINE_WIDTH_MM = 0.45
DEFAULT_PLASTIC_E_MPA = 3000.0
DEFAULT_DAMPING = 2.8
ANGLE_EPS = 1e-12
MERGE_DECIMALS = 8
VERTICAL_COLOR = "#2c7fb8"
ANGLED_COLOR = "#f28e2b"
VERTICAL_LIGHT = "#9ecae1"
ANGLED_LIGHT = "#f7c79b"
EMPTY_3D_SEGMENT = np.zeros((1, 2, 3), dtype=float)


def default_plastic_spring_k(sheet_thickness_mm):
    area_mm2 = DEFAULT_PRINT_LINE_WIDTH_MM * sheet_thickness_mm
    return DEFAULT_PLASTIC_E_MPA * area_mm2 / max(DEFAULT_CELL_PITCH_MM, 1e-9)


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def add_unique_edge(edges, edge_set, i, j):
    if i == j:
        return
    edge = (i, j) if i < j else (j, i)
    if edge not in edge_set:
        edge_set.add(edge)
        edges.append(edge)


def merge_vertex(vertex_lookup, positions, x, y):
    key = (round(float(x), MERGE_DECIMALS), round(float(y), MERGE_DECIMALS))
    index = vertex_lookup.get(key)
    if index is None:
        index = len(positions)
        vertex_lookup[key] = index
        positions.append([float(x), float(y)])
    return index


def rotate_positions_90(positions):
    rotated = np.column_stack([-positions[:, 1], positions[:, 0]])
    rotated -= rotated.min(axis=0)
    return rotated


def apply_transverse_angle_bias(positions, bias_strength):
    if abs(bias_strength) < 1e-9:
        return positions

    biased = np.asarray(positions, dtype=float).copy()
    y_vals = biased[:, 1]
    y_mid = 0.5 * (float(y_vals.min()) + float(y_vals.max()))
    y_half_span = max(0.5 * float(np.ptp(y_vals)), 1e-9)
    eta = (y_vals - y_mid) / y_half_span

    # Symmetric widthwise grading: positive values open cells more near the free corners,
    # negative values close them, while keeping nominally vertical members vertical.
    gain = 1.0 + bias_strength * eta**2
    biased[:, 1] = y_mid + (y_vals - y_mid) * gain
    biased -= biased.min(axis=0)
    return biased


def recommended_transverse_angle_bias(initial_angle_deg, cell_aspect_ratio, vertical_bar_scale, length_mm, width_mm):
    positions, edges = build_hexagonal_lattice(
        int(np.clip(round(length_mm / DEFAULT_CELL_PITCH_MM), 2, 32)),
        int(np.clip(round(width_mm / DEFAULT_CELL_PITCH_MM), 2, 32)),
        DEFAULT_CELL_PITCH_MM,
        DEFAULT_CELL_PITCH_MM * cell_aspect_ratio,
        initial_angle_deg,
        vertical_bar_scale,
        inverted=True,
    )
    positions -= positions.min(axis=0)
    edges = np.asarray(edges, dtype=int)
    if len(edges) == 0:
        return 0.0

    angled_edges = edges[~classify_vertical_edges(positions, edges)]
    if len(angled_edges) == 0:
        return 0.0

    y_vals = positions[:, 1]
    y_mid = 0.5 * (float(y_vals.min()) + float(y_vals.max()))
    y_half_span = max(0.5 * float(np.ptp(y_vals)), 1e-9)
    mids = 0.5 * (positions[angled_edges[:, 0]] + positions[angled_edges[:, 1]])
    tol = max(1e-9, 0.03 * float(np.ptp(y_vals)))
    candidate_mask = (mids[:, 1] >= mids[:, 1].max() - tol) | (mids[:, 1] <= mids[:, 1].min() + tol)

    biases = []
    for i0, i1 in angled_edges[candidate_mask]:
        y0 = float(positions[i0, 1])
        y1 = float(positions[i1, 1])
        denom = (((y0 - y_mid) ** 3) - ((y1 - y_mid) ** 3)) / (y_half_span**2)
        if abs(denom) > 1e-9:
            biases.append(-(y0 - y1) / denom)

    if not biases:
        return 0.0
    return float(np.clip(np.median(biases), -0.80, 1.20))


def build_hexagonal_lattice(rows, cols, dx, dy, angle_deg, vertical_bar_scale, inverted=False):
    angle_deg = float(np.clip(angle_deg, 25.0, 80.0))
    half_height = 0.5 * dy
    bar_length = dx * float(np.clip(vertical_bar_scale, 0.25, 3.0))
    flat_half = 0.5 * bar_length
    shoulder = half_height / max(math.tan(math.radians(angle_deg)), 0.18)
    shoulder = float(np.clip(shoulder, 0.10 * bar_length, 0.35 * bar_length))

    if inverted:
        corner_x = float(np.clip(flat_half - shoulder, 0.12 * bar_length, 0.90 * flat_half))
    else:
        corner_x = float(np.clip(flat_half + shoulder, 0.55 * bar_length, 1.15 * bar_length))

    center_dx = corner_x + flat_half
    center_dy = dy

    cell_vertices = np.array(
        [
            [corner_x, 0.0],
            [flat_half, half_height],
            [-flat_half, half_height],
            [-corner_x, 0.0],
            [-flat_half, -half_height],
            [flat_half, -half_height],
        ],
        dtype=float,
    )

    positions = []
    vertex_lookup = {}
    edges = []
    edge_set = set()

    for c in range(cols):
        y_offset = 0.5 * center_dy if c % 2 else 0.0
        for r in range(rows):
            center = np.array([c * center_dx, r * center_dy + y_offset], dtype=float)
            indices = []
            for vertex in cell_vertices:
                px, py = center + vertex
                indices.append(merge_vertex(vertex_lookup, positions, px, py))
            for idx in range(6):
                add_unique_edge(edges, edge_set, indices[idx], indices[(idx + 1) % 6])

    positions = np.asarray(positions, dtype=float)
    return rotate_positions_90(positions), edges


def build_boundary_sets(positions):
    x_vals = positions[:, 0]
    y_vals = positions[:, 1]
    tol_x = max(1e-8, 0.02 * max(np.ptp(x_vals), 1.0))
    tol_y = max(1e-8, 0.02 * max(np.ptp(y_vals), 1.0))

    left = np.where(np.abs(x_vals - x_vals.min()) < tol_x)[0]
    right = np.where(np.abs(x_vals - x_vals.max()) < tol_x)[0]
    bottom = np.where(np.abs(y_vals - y_vals.min()) < tol_y)[0]
    top = np.where(np.abs(y_vals - y_vals.max()) < tol_y)[0]
    perimeter = np.unique(np.concatenate([left, right, top, bottom]))

    return {
        "left": left,
        "right": right,
        "bottom": bottom,
        "top": top,
        "perimeter": perimeter,
    }

def classify_vertical_edges(positions, edges):
    if len(edges) == 0:
        return np.empty(0, dtype=bool)
    vectors = positions[edges[:, 1]] - positions[edges[:, 0]]
    lengths = np.linalg.norm(vectors, axis=1)
    safe_lengths = np.maximum(lengths, 1e-9)
    return np.abs(vectors[:, 0]) <= 0.08 * safe_lengths


def pinned_nodes_for_mode(boundaries, boundary_mode, num_nodes=None):
    if boundary_mode == "Warping cantilever sheet":
        return boundaries["left"]
    if boundary_mode == "Anchored all pivots" and num_nodes is not None:
        return np.arange(num_nodes, dtype=int)
    return np.empty(0, dtype=int)


def build_lattice(initial_angle_deg, cell_aspect_ratio, vertical_bar_scale, transverse_angle_bias, length_mm, width_mm):
    rows = int(np.clip(round(length_mm / DEFAULT_CELL_PITCH_MM), 2, 32))
    cols = int(np.clip(round(width_mm / DEFAULT_CELL_PITCH_MM), 2, 32))
    dx = DEFAULT_CELL_PITCH_MM
    dy = DEFAULT_CELL_PITCH_MM * cell_aspect_ratio

    positions, edges = build_hexagonal_lattice(
        rows,
        cols,
        dx,
        dy,
        initial_angle_deg,
        vertical_bar_scale,
        inverted=True,
    )

    positions -= positions.min(axis=0)
    positions = apply_transverse_angle_bias(positions, transverse_angle_bias)
    edges_array = np.asarray(edges, dtype=int)
    rest_lengths = np.linalg.norm(positions[edges_array[:, 1]] - positions[edges_array[:, 0]], axis=1)
    boundaries = build_boundary_sets(positions)
    edge_is_vertical = classify_vertical_edges(positions, edges_array)
    characteristic_length = float(np.median(rest_lengths)) if len(rest_lengths) else 1.0

    return {
        "positions": positions,
        "edges": edges_array,
        "rest_lengths": rest_lengths,
        "boundaries": boundaries,
        "edge_is_vertical": edge_is_vertical,
        "char_length": max(characteristic_length, 1e-6),
        "length_mm": float(length_mm),
        "width_mm": float(width_mm),
    }


def add_anchor_forces(forces, positions, initial_positions, pinned_nodes, anchor_stiffness):
    if anchor_stiffness <= 0.0 or len(pinned_nodes) == 0:
        return
    anchor_displacement = positions[pinned_nodes] - initial_positions[pinned_nodes]
    forces[pinned_nodes] -= anchor_stiffness * anchor_displacement


def compute_forces(
    positions,
    velocities,
    lattice,
    vertical_shrink,
    angled_shrink,
    spring_stiffness,
    anchor_stiffness,
    boundary_mode,
):
    edges = lattice["edges"]
    edge_shrink = np.where(lattice["edge_is_vertical"], vertical_shrink, angled_shrink)
    rest_lengths = lattice["rest_lengths"] * edge_shrink
    forces = np.zeros_like(positions)

    if len(edges):
        edge_vectors = positions[edges[:, 1]] - positions[edges[:, 0]]
        lengths = np.linalg.norm(edge_vectors, axis=1)
        safe_lengths = np.maximum(lengths, 1e-9)
        directions = edge_vectors / safe_lengths[:, None]
        stretch = lengths - rest_lengths
        edge_forces = spring_stiffness * stretch[:, None] * directions
        np.add.at(forces, edges[:, 0], edge_forces)
        np.add.at(forces, edges[:, 1], -edge_forces)

    if boundary_mode in ("Anchored all pivots", "Warping cantilever sheet"):
        add_anchor_forces(
            forces,
            positions,
            lattice["positions"],
            np.arange(len(positions), dtype=int),
            anchor_stiffness,
        )

    forces -= DEFAULT_DAMPING * velocities
    return forces


def amplify_z_displacement(z_values, baseline, amplification):
    return baseline + amplification * (np.asarray(z_values, dtype=float) - baseline)


def apply_constraints(positions, velocities, initial_positions, boundary_mode, boundaries, target_com):
    if boundary_mode == "Free":
        current_com = positions.mean(axis=0)
        shift = target_com - current_com
        positions += shift
        velocities -= velocities.mean(axis=0)
        return

    if boundary_mode == "Warping cantilever sheet":
        edge_nodes = boundaries["left"]
        positions[edge_nodes] = initial_positions[edge_nodes]
        velocities[edge_nodes] = 0.0
        return

    if boundary_mode == "Anchored all pivots":
        return


def step(
    state,
    lattice,
    vertical_shrink,
    angled_shrink,
    spring_stiffness,
    anchor_stiffness,
    boundary_mode,
):
    positions = state["positions"]
    velocities = state["velocities"]
    initial_positions = state["initial_positions"]

    effective_stiffness = max(1.0, spring_stiffness + anchor_stiffness)
    dt = float(np.clip(0.06 / math.sqrt(effective_stiffness), 0.0025, 0.03))

    forces = compute_forces(
        positions,
        velocities,
        lattice,
        vertical_shrink,
        angled_shrink,
        spring_stiffness,
        anchor_stiffness,
        boundary_mode,
    )

    velocities += dt * forces
    displacement = dt * velocities

    max_step = 0.08 * lattice["char_length"]
    step_norms = np.linalg.norm(displacement, axis=1)
    worst_step = float(step_norms.max()) if len(step_norms) else 0.0
    if worst_step > max_step:
        scale = max_step / worst_step
        velocities *= scale
        displacement *= scale

    positions += displacement
    apply_constraints(
        positions,
        velocities,
        initial_positions,
        boundary_mode,
        lattice["boundaries"],
        state["target_com"],
    )

    max_speed = float(np.linalg.norm(velocities, axis=1).max()) if len(velocities) else 0.0
    max_disp = float(np.linalg.norm(displacement, axis=1).max()) if len(displacement) else 0.0
    return max_disp, max_speed


def run_simulation(
    lattice,
    vertical_shrink,
    angled_shrink,
    spring_stiffness,
    anchor_stiffness,
    boundary_mode,
    initial_state=None,
):
    initial_positions = lattice["positions"]
    if initial_state is None:
        positions = initial_positions.copy()
        velocities = np.zeros_like(initial_positions)
    else:
        positions = np.asarray(initial_state["positions"], dtype=float).copy()
        velocities = np.asarray(initial_state["velocities"], dtype=float).copy()
        if positions.shape != initial_positions.shape:
            positions = initial_positions.copy()
            velocities = np.zeros_like(initial_positions)

    state = {
        "positions": positions,
        "velocities": velocities,
        "initial_positions": initial_positions,
        "target_com": initial_positions.mean(axis=0),
    }
    apply_constraints(
        state["positions"],
        state["velocities"],
        initial_positions,
        boundary_mode,
        lattice["boundaries"],
        state["target_com"],
    )

    max_iterations = 3200 if boundary_mode == "Warping cantilever sheet" else 1800
    if boundary_mode == "Warping cantilever sheet":
        disp_tol = 1.2e-3 * lattice["char_length"]
        speed_tol = 6e-4 * lattice["char_length"]
    else:
        disp_tol = 2e-4 * lattice["char_length"]
        speed_tol = 4e-4 * lattice["char_length"]
    stable_steps = 0
    converged = False

    for iteration in range(max_iterations):
        previous_positions = state["positions"].copy()
        max_disp, max_speed = step(
            state,
            lattice,
            vertical_shrink,
            angled_shrink,
            spring_stiffness,
            anchor_stiffness,
            boundary_mode,
        )

        if not np.isfinite(state["positions"]).all():
            state["positions"][:] = previous_positions
            state["velocities"].fill(0.0)
            break

        if max_disp < disp_tol and max_speed < speed_tol:
            stable_steps += 1
        else:
            stable_steps = 0

        if stable_steps >= 12:
            converged = True
            break

    return state["positions"], {
        "iterations": iteration + 1,
        "converged": converged,
        "max_disp": max_disp,
        "max_speed": max_speed,
        "velocities": state["velocities"].copy(),
        "vertical_shrink": vertical_shrink,
        "angled_shrink": angled_shrink,
        "anchor_stiffness": anchor_stiffness,
    }


def compute_metrics(initial_positions, deformed_positions):
    initial_min = initial_positions.min(axis=0)
    initial_max = initial_positions.max(axis=0)
    deformed_min = deformed_positions.min(axis=0)
    deformed_max = deformed_positions.max(axis=0)

    width0, height0 = initial_max - initial_min
    width1, height1 = deformed_max - deformed_min
    delta_x = width1 - width0
    delta_y = height1 - height0

    eps_x = delta_x / width0 if width0 > 1e-9 else np.nan
    eps_y = delta_y / height0 if height0 > 1e-9 else np.nan
    if np.isfinite(eps_x) and np.isfinite(eps_y) and abs(eps_x) > 1e-9:
        poisson = -eps_y / eps_x
    else:
        poisson = np.nan

    if np.isfinite(eps_x) and np.isfinite(eps_y) and abs(eps_y) > 1e-9:
        poisson_yx = -eps_x / eps_y
    else:
        poisson_yx = np.nan

    return {
        "width0": width0,
        "height0": height0,
        "width1": width1,
        "height1": height1,
        "delta_x": delta_x,
        "delta_y": delta_y,
        "eps_x": eps_x,
        "eps_y": eps_y,
        "poisson": poisson,
        "poisson_yx": poisson_yx,
    }


def edge_segments(positions, edges):
    return positions[edges]


def masked_edge_segments(positions, edges, mask):
    if len(edges) == 0 or not np.any(mask):
        return np.empty((0, 2, 2), dtype=float)
    return positions[edges[mask]]


def effective_preferred_x_strain(lattice, vertical_shrink, angled_shrink):
    edges = lattice["edges"]
    if len(edges) == 0:
        return 0.0
    vectors = lattice["positions"][edges[:, 1]] - lattice["positions"][edges[:, 0]]
    lengths = np.linalg.norm(vectors, axis=1)
    safe_lengths = np.maximum(lengths, 1e-9)
    cos_x_sq = (vectors[:, 0] / safe_lengths) ** 2
    edge_strain = np.where(lattice["edge_is_vertical"], vertical_shrink, angled_shrink) - 1.0
    return float(np.average(edge_strain * cos_x_sq, weights=lengths))


def effective_preferred_y_strain(lattice, vertical_shrink, angled_shrink):
    edges = lattice["edges"]
    if len(edges) == 0:
        return 0.0
    vectors = lattice["positions"][edges[:, 1]] - lattice["positions"][edges[:, 0]]
    lengths = np.linalg.norm(vectors, axis=1)
    safe_lengths = np.maximum(lengths, 1e-9)
    cos_y_sq = (vectors[:, 1] / safe_lengths) ** 2
    edge_strain = np.where(lattice["edge_is_vertical"], vertical_shrink, angled_shrink) - 1.0
    return float(np.average(edge_strain * cos_y_sq, weights=lengths))


def evaluate_warp_z(x_coords, y_coords, warp_info):
    x_coords, y_coords = np.broadcast_arrays(np.asarray(x_coords, dtype=float), np.asarray(y_coords, dtype=float))
    if not warp_info["active"]:
        return np.zeros_like(x_coords)

    clipped_x = np.clip(x_coords, warp_info["x0"], warp_info["x1"])
    dx = clipped_x - warp_info["x0"]
    progress = dx / max(warp_info["x_span"], 1e-9)
    return (
        0.5 * warp_info["curvature_x"] * dx**2
        + 0.5 * warp_info["curvature_y"] * (progress**2) * (y_coords - warp_info["y_mid"]) ** 2
    )


def compute_warp_profile(lattice, deformed_positions, metrics, vertical_shrink, angled_shrink, sheet_thickness, boundary_mode):
    x0 = float(lattice["positions"][:, 0].min())
    x1 = float(lattice["positions"][:, 0].max())
    y0 = float(lattice["positions"][:, 1].min())
    y1 = float(lattice["positions"][:, 1].max())
    y_mid = 0.5 * (y0 + y1)
    sample_x = np.linspace(x0, x1, 240)
    flat_z = np.zeros_like(sample_x)

    if boundary_mode != "Warping cantilever sheet":
        node_z = np.zeros(len(deformed_positions), dtype=float)
        return {
            "active": False,
            "x0": x0,
            "x1": x1,
            "x_span": max(x1 - x0, 1e-9),
            "y0": y0,
            "y1": y1,
            "y_mid": y_mid,
            "curvature_x": 0.0,
            "curvature_y": 0.0,
            "node_z": node_z,
            "sheet_bottom_x": sample_x,
            "sheet_bottom_z": flat_z,
            "sheet_top_x": sample_x,
            "sheet_top_z": flat_z + sheet_thickness,
            "infill_center_z": node_z + 1.5 * sheet_thickness,
            "preferred_x_strain": 0.0,
            "preferred_y_strain": 0.0,
            "residual_x_strain": 0.0,
            "residual_y_strain": 0.0,
            "tip_deflection": 0.0,
        }

    preferred_x_strain = effective_preferred_x_strain(lattice, vertical_shrink, angled_shrink)
    preferred_y_strain = effective_preferred_y_strain(lattice, vertical_shrink, angled_shrink)
    actual_x_strain = float(metrics["eps_x"]) if np.isfinite(metrics["eps_x"]) else 0.0
    actual_y_strain = float(metrics["eps_y"]) if np.isfinite(metrics["eps_y"]) else 0.0
    residual_x_strain = preferred_x_strain - actual_x_strain
    residual_y_strain = preferred_y_strain - actual_y_strain

    thickness = max(sheet_thickness, 1e-3)
    x_span = max(x1 - x0, 1e-9)
    # Use the solved in-plane strains to set curl direction:
    # contraction in the printed top layer -> upward curl (+z)
    # expansion in the printed top layer -> downward curl (-z)
    curvature_x = -1.5 * actual_x_strain / thickness
    # Add a transverse component that grows away from the clamped edge.
    curvature_y = -1.15 * actual_y_strain / thickness

    node_x = np.clip(deformed_positions[:, 0], x0, x1)
    node_z = evaluate_warp_z(node_x, deformed_positions[:, 1], {
        "active": True,
        "x0": x0,
        "x1": x1,
        "x_span": x_span,
        "y_mid": y_mid,
        "curvature_x": curvature_x,
        "curvature_y": curvature_y,
    })
    sheet_bottom_z = evaluate_warp_z(sample_x, np.full_like(sample_x, y_mid), {
        "active": True,
        "x0": x0,
        "x1": x1,
        "x_span": x_span,
        "y_mid": y_mid,
        "curvature_x": curvature_x,
        "curvature_y": curvature_y,
    })
    sheet_top_z = sheet_bottom_z + thickness
    tip_deflection = float(sheet_bottom_z[-1])

    return {
        "active": True,
        "x0": x0,
        "x1": x1,
        "x_span": x_span,
        "y0": y0,
        "y1": y1,
        "y_mid": y_mid,
        "curvature_x": curvature_x,
        "curvature_y": curvature_y,
        "node_z": node_z,
        "sheet_bottom_x": sample_x,
        "sheet_bottom_z": sheet_bottom_z,
        "sheet_top_x": sample_x,
        "sheet_top_z": sheet_top_z,
        "infill_center_z": node_z + 1.5 * thickness,
        "preferred_x_strain": preferred_x_strain,
        "preferred_y_strain": preferred_y_strain,
        "residual_x_strain": residual_x_strain,
        "residual_y_strain": residual_y_strain,
        "tip_deflection": tip_deflection,
    }


def side_segments(positions_xy, node_z, edges, mask):
    if len(edges) == 0 or not np.any(mask):
        return np.empty((0, 2, 2), dtype=float)
    segments = np.empty((int(np.sum(mask)), 2, 2), dtype=float)
    selected_edges = edges[mask]
    segments[:, :, 0] = positions_xy[selected_edges][:, :, 0]
    segments[:, :, 1] = node_z[selected_edges]
    return segments


def iso_segments(positions_xy, node_z, edges, mask):
    if len(edges) == 0 or not np.any(mask):
        return np.empty((0, 2, 3), dtype=float)
    selected_edges = edges[mask]
    segments = np.empty((len(selected_edges), 2, 3), dtype=float)
    segments[:, :, 0] = positions_xy[selected_edges][:, :, 0]
    segments[:, :, 1] = positions_xy[selected_edges][:, :, 1]
    segments[:, :, 2] = node_z[selected_edges]
    return segments


def update_axes_limits(ax_left, ax_right, initial_positions, deformed_positions):
    stacked = np.vstack([initial_positions, deformed_positions])
    mins = stacked.min(axis=0)
    maxs = stacked.max(axis=0)
    span = np.maximum(maxs - mins, 1e-6)
    padding = 0.14 * span
    xlim = (mins[0] - padding[0], maxs[0] + padding[0])
    ylim = (mins[1] - padding[1], maxs[1] + padding[1])
    for ax in (ax_left, ax_right):
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.15, lw=0.6)
        ax.set_xticks([])
        ax.set_yticks([])


def update_iso_axes_limits(ax, initial_positions, deformed_positions, warp_info, sheet_thickness, z_scale, warp_amp):
    y_min = min(float(initial_positions[:, 1].min()), float(deformed_positions[:, 1].min()))
    y_max = max(float(initial_positions[:, 1].max()), float(deformed_positions[:, 1].max()))
    x_values = np.concatenate([warp_info["sheet_bottom_x"], initial_positions[:, 0], deformed_positions[:, 0]])
    z_values = np.concatenate(
        [
            np.zeros_like(warp_info["sheet_bottom_z"]) * z_scale,
            warp_amp * warp_info["sheet_bottom_z"] * z_scale,
            (sheet_thickness + warp_amp * warp_info["sheet_bottom_z"]) * z_scale,
            (1.5 * sheet_thickness + warp_amp * warp_info["node_z"]) * z_scale,
            np.full(len(initial_positions), 1.5 * sheet_thickness * z_scale),
        ]
    )
    x_min = float(x_values.min())
    x_max = float(x_values.max())
    z_min = float(z_values.min())
    z_max = float(z_values.max())

    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)
    z_span = max(z_max - z_min, 1e-6)

    ax.set_xlim(x_min - 0.10 * x_span, x_max + 0.10 * x_span)
    ax.set_ylim(y_min - 0.08 * y_span, y_max + 0.08 * y_span)
    ax.set_zlim(z_min - 0.12 * z_span, z_max + 0.12 * z_span)
    ax.set_box_aspect((x_span, y_span, z_span))
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)")


def format_metrics(metrics, diagnostics, warp_info):
    poisson = metrics["poisson"]
    poisson_text = f"{poisson: .3f}" if np.isfinite(poisson) else " n/a"
    status = "converged" if diagnostics["converged"] else "max iter"
    lines = [
        f"ΔX = {metrics['delta_x']: .4f} mm",
        f"ΔY = {metrics['delta_y']: .4f} mm",
        f"εx = {metrics['eps_x']: .4f}",
        f"εy = {metrics['eps_y']: .4f}",
        f"νxy = {poisson_text}",
        f"iters = {diagnostics['iterations']}",
        f"state = {status}",
        f"V shrink = {diagnostics['vertical_shrink']: .4f}",
        f"A shrink = {diagnostics['angled_shrink']: .4f}",
        f"Anchor k = {diagnostics['anchor_stiffness']: .1f} N/mm",
        f"tip defl = {warp_info['tip_deflection']: .4f} mm",
        f"κy = {warp_info['curvature_y']: .4f}",
    ]
    return "\n".join(lines)


def build_controls(fig):
    default_angle = 32.0
    default_aspect = 1.0
    default_bar_scale = 1.0
    default_length_mm = float(DEFAULT_LENGTH_MM)
    default_width_mm = float(DEFAULT_WIDTH_MM)
    default_grade = recommended_transverse_angle_bias(
        default_angle,
        default_aspect,
        default_bar_scale,
        default_length_mm,
        default_width_mm,
    )
    default_spring_k = default_plastic_spring_k(DEFAULT_THICKNESS_MM)
    default_anchor_k = 0.4 * default_spring_k

    slider_specs = [
        ("Z amp", "z_amp", 0.20, 6.00, 1.00, 0.05),
        ("Length (mm)", "length_mm", 2.0, 24.0, default_length_mm, 1.0),
        ("Width (mm)", "width_mm", 2.0, 24.0, default_width_mm, 1.0),
        ("Vertical shrink", "vertical_shrink", 0.950, 1.000, 0.995, 0.001),
        ("Angled shrink", "angled_shrink", 0.950, 1.000, 0.995, 0.001),
        ("Vertical bar length", "vertical_bar_scale", 0.30, 3.00, default_bar_scale, 0.02),
        ("Width angle grade", "transverse_angle_bias", -0.80, 1.20, default_grade, 0.02),
        ("Sheet thickness (mm)", "sheet_t", 0.20, 2.00, DEFAULT_THICKNESS_MM, 0.02),
        ("3D height", "iso_height", 0.40, 6.00, 1.50, 0.10),
        ("Spring k (N/mm)", "spring_k", 50.0, 5000.0, default_spring_k, 10.0),
        ("Anchor k (N/mm)", "anchor_k", 0.0, 5000.0, default_anchor_k, 10.0),
        ("Initial angle", "angle", 10.0, 80.0, default_angle, 1.0),
        ("Cell aspect", "aspect", 0.45, 2.0, default_aspect, 0.05),
    ]

    sliders = {}
    slider_axes = []
    left = 0.055
    width = 0.175
    top = 0.90
    gap = 0.055
    for idx, (label, key, vmin, vmax, valinit, step) in enumerate(slider_specs):
        ax = fig.add_axes([left, top - idx * gap, width, 0.028])
        slider = Slider(ax, label, vmin, vmax, valinit=valinit, valstep=step, dragging=True)
        sliders[key] = slider
        slider_axes.append(ax)

    bottom_of_sliders = top - (len(slider_specs) - 1) * gap
    boundary_ax = fig.add_axes([left, bottom_of_sliders - 0.18, width, 0.14], facecolor="#f7f7f7")
    boundary_radio = RadioButtons(
        boundary_ax,
        ("Free", "Anchored all pivots", "Warping cantilever sheet"),
        active=1,
    )

    reset_ax = fig.add_axes([left, bottom_of_sliders - 0.22, width, 0.045])
    reset_button = Button(reset_ax, "Reset controls")

    return {
        "sliders": sliders,
        "slider_axes": slider_axes,
        "boundary_radio": boundary_radio,
        "reset_button": reset_button,
    }


def main():
    plt.ion()
    fig = plt.figure(figsize=(18, 9))
    grid = fig.add_gridspec(2, 3, width_ratios=[0.92, 1.08, 1.08], height_ratios=[1.0, 1.0])
    ax_initial = fig.add_subplot(grid[0, 0])
    ax_deformed = fig.add_subplot(grid[1, 0])
    ax_iso = fig.add_subplot(grid[:, 1:], projection="3d")
    fig.subplots_adjust(left=0.28, right=0.985, top=0.88, bottom=0.08, wspace=0.18, hspace=0.18)

    controls = build_controls(fig)
    lattice_cache = {}
    status_text = fig.text(
        0.27,
        0.92,
        "",
        ha="left",
        va="bottom",
        fontsize=10,
    )

    initial_vertical_lines = LineCollection([], colors=VERTICAL_LIGHT, linewidths=1.6, alpha=0.7)
    initial_angled_lines = LineCollection([], colors=ANGLED_LIGHT, linewidths=1.6, alpha=0.7)
    top_deformed_vertical_lines = LineCollection([], colors=VERTICAL_COLOR, linewidths=2.2, alpha=0.95)
    top_deformed_angled_lines = LineCollection([], colors=ANGLED_COLOR, linewidths=2.2, alpha=0.95)
    side_initial_vertical_lines = LineCollection([], colors=VERTICAL_LIGHT, linewidths=1.4, alpha=0.6)
    side_initial_angled_lines = LineCollection([], colors=ANGLED_LIGHT, linewidths=1.4, alpha=0.6)
    side_deformed_vertical_lines = LineCollection([], colors=VERTICAL_COLOR, linewidths=2.0, alpha=0.95)
    side_deformed_angled_lines = LineCollection([], colors=ANGLED_COLOR, linewidths=2.0, alpha=0.95)
    iso_initial_vertical_lines = Line3DCollection(EMPTY_3D_SEGMENT.copy(), colors=VERTICAL_LIGHT, linewidths=1.3, alpha=0.45)
    iso_initial_angled_lines = Line3DCollection(EMPTY_3D_SEGMENT.copy(), colors=ANGLED_LIGHT, linewidths=1.3, alpha=0.45)
    iso_deformed_vertical_lines = Line3DCollection(EMPTY_3D_SEGMENT.copy(), colors=VERTICAL_COLOR, linewidths=2.0, alpha=0.92)
    iso_deformed_angled_lines = Line3DCollection(EMPTY_3D_SEGMENT.copy(), colors=ANGLED_COLOR, linewidths=2.0, alpha=0.92)
    ax_initial.add_collection(initial_vertical_lines)
    ax_initial.add_collection(initial_angled_lines)
    ax_initial.add_collection(top_deformed_vertical_lines)
    ax_initial.add_collection(top_deformed_angled_lines)
    ax_deformed.add_collection(side_initial_vertical_lines)
    ax_deformed.add_collection(side_initial_angled_lines)
    ax_deformed.add_collection(side_deformed_vertical_lines)
    ax_deformed.add_collection(side_deformed_angled_lines)
    ax_iso.add_collection3d(iso_initial_vertical_lines)
    ax_iso.add_collection3d(iso_initial_angled_lines)
    ax_iso.add_collection3d(iso_deformed_vertical_lines)
    ax_iso.add_collection3d(iso_deformed_angled_lines)

    initial_scatter = ax_initial.scatter([], [], s=12, color="#b8b8b8", alpha=0.6, zorder=2)
    top_deformed_scatter = ax_initial.scatter([], [], s=18, color="#3a3a3a", zorder=3)
    side_initial_scatter = ax_deformed.scatter([], [], s=10, color="#b8b8b8", alpha=0.55, zorder=2)
    side_deformed_scatter = ax_deformed.scatter([], [], s=16, color="#444444", zorder=3)
    iso_initial_scatter = ax_iso.scatter([], [], [], s=8, color="#b8b8b8", alpha=0.35, depthshade=False)
    iso_deformed_scatter = ax_iso.scatter([], [], [], s=10, color="#444444", alpha=0.8, depthshade=False)
    initial_fixed_scatter = ax_initial.scatter([], [], s=34, facecolors="none", edgecolors="#222222", linewidths=1.2, zorder=4)
    deformed_fixed_scatter = ax_deformed.scatter([], [], s=34, facecolors="none", edgecolors="#222222", linewidths=1.2, zorder=4)
    iso_fixed_scatter = ax_iso.scatter([], [], [], s=28, facecolors="none", edgecolors="#222222", linewidths=1.0, depthshade=False)
    sheet_bottom_line, = ax_deformed.plot([], [], color="#6c757d", lw=2.0, alpha=0.9)
    sheet_top_line, = ax_deformed.plot([], [], color="#9aa0a6", lw=1.8, alpha=0.8, linestyle="--")
    flat_reference_line, = ax_deformed.plot([], [], color="#d0d0d0", lw=1.2, alpha=0.8, linestyle=":")
    iso_sheet_bottom_front, = ax_iso.plot([], [], [], color="#6c757d", lw=1.8, alpha=0.9)
    iso_sheet_bottom_mid, = ax_iso.plot([], [], [], color="#6c757d", lw=1.3, alpha=0.5)
    iso_sheet_bottom_back, = ax_iso.plot([], [], [], color="#6c757d", lw=1.8, alpha=0.7)
    iso_sheet_top_front, = ax_iso.plot([], [], [], color="#9aa0a6", lw=1.5, alpha=0.8, linestyle="--")
    iso_sheet_top_mid, = ax_iso.plot([], [], [], color="#9aa0a6", lw=1.2, alpha=0.45, linestyle="--")
    iso_sheet_top_back, = ax_iso.plot([], [], [], color="#9aa0a6", lw=1.5, alpha=0.65, linestyle="--")
    iso_sheet_left, = ax_iso.plot([], [], [], color="#9fa4aa", lw=1.0, alpha=0.6)
    iso_sheet_right, = ax_iso.plot([], [], [], color="#9fa4aa", lw=1.0, alpha=0.6)
    iso_sheet_mid_rib_bottom, = ax_iso.plot([], [], [], color="#b5b8bc", lw=1.0, alpha=0.55)
    iso_sheet_tip_rib_bottom, = ax_iso.plot([], [], [], color="#b5b8bc", lw=1.0, alpha=0.55)
    iso_sheet_mid_rib_top, = ax_iso.plot([], [], [], color="#c7ccd1", lw=0.9, alpha=0.45, linestyle="--")
    iso_sheet_tip_rib_top, = ax_iso.plot([], [], [], color="#c7ccd1", lw=0.9, alpha=0.45, linestyle="--")
    iso_flat_front, = ax_iso.plot([], [], [], color="#d0d0d0", lw=1.0, alpha=0.8, linestyle=":")
    iso_flat_back, = ax_iso.plot([], [], [], color="#d0d0d0", lw=1.0, alpha=0.6, linestyle=":")
    metrics_artist = ax_deformed.text(
        0.02,
        0.98,
        "",
        transform=ax_deformed.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#cccccc"},
    )

    redraw_timer = fig.canvas.new_timer(interval=60)
    redraw_timer.single_shot = True
    state = {"updating": False, "redraw_queued": False, "last_key": None, "last_positions": None, "last_velocities": None}

    fig.text(0.055, 0.95, "Lattice: Inverted-corner hexagon", ha="left", va="bottom", fontsize=10)

    top_legend_handles = [
        Line2D([0], [0], color=VERTICAL_COLOR, lw=2.2, label="Vertical edges"),
        Line2D([0], [0], color=ANGLED_COLOR, lw=2.2, label="Angled edges"),
    ]
    side_legend_handles = [
        Line2D([0], [0], color="#6c757d", lw=2.0, label="Sheet bottom"),
        Line2D([0], [0], color="#9aa0a6", lw=1.8, linestyle="--", label="Sheet top"),
        Line2D([0], [0], color="#d0d0d0", lw=1.2, linestyle=":", label="Flat reference"),
    ]
    fig.legend(handles=top_legend_handles + side_legend_handles, loc="upper center", bbox_to_anchor=(0.72, 0.985), ncol=5, frameon=False, fontsize=9)

    ax_initial.set_title("Top view")
    ax_deformed.set_title("Side view (x-z)")
    ax_iso.set_title("Isometric 3D view")
    ax_iso.view_init(elev=24, azim=-58)
    ax_iso.grid(True, alpha=0.15)

    def current_values():
        return {
            "boundary_mode": controls["boundary_radio"].value_selected,
            "z_amp": controls["sliders"]["z_amp"].val,
            "length_mm": controls["sliders"]["length_mm"].val,
            "width_mm": controls["sliders"]["width_mm"].val,
            "vertical_shrink": controls["sliders"]["vertical_shrink"].val,
            "angled_shrink": controls["sliders"]["angled_shrink"].val,
            "vertical_bar_scale": controls["sliders"]["vertical_bar_scale"].val,
            "transverse_angle_bias": controls["sliders"]["transverse_angle_bias"].val,
            "sheet_t": controls["sliders"]["sheet_t"].val,
            "iso_height": controls["sliders"]["iso_height"].val,
            "spring_k": controls["sliders"]["spring_k"].val,
            "anchor_k": controls["sliders"]["anchor_k"].val,
            "angle": controls["sliders"]["angle"].val,
            "aspect": controls["sliders"]["aspect"].val,
        }

    def get_lattice(values):
        key = (
            round(values["angle"], 6),
            round(values["aspect"], 6),
            round(values["vertical_bar_scale"], 6),
            round(values["transverse_angle_bias"], 6),
            int(round(values["length_mm"])),
            int(round(values["width_mm"])),
        )
        lattice = lattice_cache.get(key)
        if lattice is None:
            lattice = build_lattice(
                values["angle"],
                values["aspect"],
                values["vertical_bar_scale"],
                values["transverse_angle_bias"],
                values["length_mm"],
                values["width_mm"],
            )
            lattice_cache[key] = lattice
        return key, lattice

    def redraw(_=None):
        if state["updating"]:
            return
        state["updating"] = True
        state["redraw_queued"] = False
        try:
            values = current_values()
            status_text.set_text("relaxing lattice ...")
            fig.canvas.draw_idle()

            lattice_key, lattice = get_lattice(values)
            initial_state = None
            if state["last_key"] == lattice_key and state["last_positions"] is not None:
                initial_state = {
                    "positions": state["last_positions"],
                    "velocities": 0.25 * state["last_velocities"],
                }

            deformed_positions, diagnostics = run_simulation(
                lattice,
                vertical_shrink=values["vertical_shrink"],
                angled_shrink=values["angled_shrink"],
                spring_stiffness=values["spring_k"],
                anchor_stiffness=values["anchor_k"],
                boundary_mode=values["boundary_mode"],
                initial_state=initial_state,
            )
            metrics = compute_metrics(lattice["positions"], deformed_positions)
            warp_info = compute_warp_profile(
                lattice,
                deformed_positions,
                metrics,
                values["vertical_shrink"],
                values["angled_shrink"],
                values["sheet_t"],
                values["boundary_mode"],
            )
            vertical_mask = lattice["edge_is_vertical"]
            angled_mask = ~vertical_mask
            z_amp = values["z_amp"]
            side_infill_initial_z = np.full(len(lattice["positions"]), 1.5 * values["sheet_t"])
            side_infill_deformed_z = amplify_z_displacement(warp_info["infill_center_z"], 1.5 * values["sheet_t"], z_amp)
            side_sheet_bottom_z = z_amp * warp_info["sheet_bottom_z"]
            side_sheet_top_z = values["sheet_t"] + z_amp * warp_info["sheet_bottom_z"]

            initial_vertical_lines.set_segments(masked_edge_segments(lattice["positions"], lattice["edges"], vertical_mask))
            initial_angled_lines.set_segments(masked_edge_segments(lattice["positions"], lattice["edges"], angled_mask))
            top_deformed_vertical_lines.set_segments(masked_edge_segments(deformed_positions, lattice["edges"], vertical_mask))
            top_deformed_angled_lines.set_segments(masked_edge_segments(deformed_positions, lattice["edges"], angled_mask))
            side_initial_vertical_lines.set_segments(
                side_segments(lattice["positions"], side_infill_initial_z, lattice["edges"], vertical_mask)
            )
            side_initial_angled_lines.set_segments(
                side_segments(lattice["positions"], side_infill_initial_z, lattice["edges"], angled_mask)
            )
            side_deformed_vertical_lines.set_segments(
                side_segments(deformed_positions, side_infill_deformed_z, lattice["edges"], vertical_mask)
            )
            side_deformed_angled_lines.set_segments(
                side_segments(deformed_positions, side_infill_deformed_z, lattice["edges"], angled_mask)
            )
            initial_scatter.set_offsets(lattice["positions"])
            top_deformed_scatter.set_offsets(deformed_positions)
            side_initial_scatter.set_offsets(np.column_stack([lattice["positions"][:, 0], side_infill_initial_z]))
            side_deformed_scatter.set_offsets(np.column_stack([deformed_positions[:, 0], side_infill_deformed_z]))
            iso_scale = values["iso_height"]
            iso_initial_vertical_lines.set_segments(
                iso_segments(lattice["positions"], np.full(len(lattice["positions"]), 1.5 * values["sheet_t"] * iso_scale), lattice["edges"], vertical_mask)
            )
            iso_initial_angled_lines.set_segments(
                iso_segments(lattice["positions"], np.full(len(lattice["positions"]), 1.5 * values["sheet_t"] * iso_scale), lattice["edges"], angled_mask)
            )
            iso_deformed_vertical_lines.set_segments(
                iso_segments(deformed_positions, iso_scale * side_infill_deformed_z, lattice["edges"], vertical_mask)
            )
            iso_deformed_angled_lines.set_segments(
                iso_segments(deformed_positions, iso_scale * side_infill_deformed_z, lattice["edges"], angled_mask)
            )
            iso_initial_scatter._offsets3d = (
                lattice["positions"][:, 0],
                lattice["positions"][:, 1],
                np.full(len(lattice["positions"]), 1.5 * values["sheet_t"] * iso_scale),
            )
            iso_deformed_scatter._offsets3d = (
                deformed_positions[:, 0],
                deformed_positions[:, 1],
                iso_scale * side_infill_deformed_z,
            )
            flat_reference_line.set_data(warp_info["sheet_bottom_x"], np.zeros_like(warp_info["sheet_bottom_x"]))
            sheet_bottom_line.set_data(warp_info["sheet_bottom_x"], side_sheet_bottom_z)
            sheet_top_line.set_data(warp_info["sheet_top_x"], side_sheet_top_z)

            y_front = min(float(lattice["positions"][:, 1].min()), float(deformed_positions[:, 1].min()))
            y_back = max(float(lattice["positions"][:, 1].max()), float(deformed_positions[:, 1].max()))
            y_mid = 0.5 * (y_front + y_back)
            x_sheet = warp_info["sheet_bottom_x"]
            z_bottom_front = iso_scale * z_amp * evaluate_warp_z(x_sheet, np.full_like(x_sheet, y_front), warp_info)
            z_bottom_mid = iso_scale * z_amp * evaluate_warp_z(x_sheet, np.full_like(x_sheet, y_mid), warp_info)
            z_bottom_back = iso_scale * z_amp * evaluate_warp_z(x_sheet, np.full_like(x_sheet, y_back), warp_info)
            z_top_front = z_bottom_front + iso_scale * values["sheet_t"]
            z_top_mid = z_bottom_mid + iso_scale * values["sheet_t"]
            z_top_back = z_bottom_back + iso_scale * values["sheet_t"]
            iso_sheet_bottom_front.set_data_3d(x_sheet, np.full_like(x_sheet, y_front), z_bottom_front)
            iso_sheet_bottom_mid.set_data_3d(x_sheet, np.full_like(x_sheet, y_mid), z_bottom_mid)
            iso_sheet_bottom_back.set_data_3d(x_sheet, np.full_like(x_sheet, y_back), z_bottom_back)
            iso_sheet_top_front.set_data_3d(x_sheet, np.full_like(x_sheet, y_front), z_top_front)
            iso_sheet_top_mid.set_data_3d(x_sheet, np.full_like(x_sheet, y_mid), z_top_mid)
            iso_sheet_top_back.set_data_3d(x_sheet, np.full_like(x_sheet, y_back), z_top_back)
            iso_sheet_left.set_data_3d(
                [x_sheet[0], x_sheet[0], x_sheet[0], x_sheet[0]],
                [y_front, y_front, y_back, y_back],
                [z_bottom_front[0], z_top_front[0], z_top_back[0], z_bottom_back[0]],
            )
            iso_sheet_right.set_data_3d(
                [x_sheet[-1], x_sheet[-1], x_sheet[-1], x_sheet[-1]],
                [y_front, y_front, y_back, y_back],
                [z_bottom_front[-1], z_top_front[-1], z_top_back[-1], z_bottom_back[-1]],
            )
            y_rib = np.linspace(y_front, y_back, 48)
            x_mid = np.full_like(y_rib, x_sheet[len(x_sheet) // 2])
            x_tip = np.full_like(y_rib, x_sheet[-1])
            z_rib_mid_bottom = iso_scale * z_amp * evaluate_warp_z(x_mid, y_rib, warp_info)
            z_rib_tip_bottom = iso_scale * z_amp * evaluate_warp_z(x_tip, y_rib, warp_info)
            iso_sheet_mid_rib_bottom.set_data_3d(x_mid, y_rib, z_rib_mid_bottom)
            iso_sheet_tip_rib_bottom.set_data_3d(x_tip, y_rib, z_rib_tip_bottom)
            iso_sheet_mid_rib_top.set_data_3d(x_mid, y_rib, z_rib_mid_bottom + iso_scale * values["sheet_t"])
            iso_sheet_tip_rib_top.set_data_3d(x_tip, y_rib, z_rib_tip_bottom + iso_scale * values["sheet_t"])
            iso_flat_front.set_data_3d(x_sheet, np.full_like(x_sheet, y_front), np.zeros_like(x_sheet))
            iso_flat_back.set_data_3d(x_sheet, np.full_like(x_sheet, y_back), np.zeros_like(x_sheet))

            fixed = pinned_nodes_for_mode(lattice["boundaries"], values["boundary_mode"], num_nodes=len(lattice["positions"]))
            if len(fixed):
                initial_fixed_scatter.set_offsets(lattice["positions"][fixed])
                deformed_fixed_scatter.set_offsets(np.column_stack([deformed_positions[fixed, 0], side_infill_deformed_z[fixed]]))
                iso_fixed_scatter._offsets3d = (
                    deformed_positions[fixed, 0],
                    deformed_positions[fixed, 1],
                    iso_scale * side_infill_deformed_z[fixed],
                )
            else:
                initial_fixed_scatter.set_offsets(np.empty((0, 2)))
                deformed_fixed_scatter.set_offsets(np.empty((0, 2)))
                iso_fixed_scatter._offsets3d = ([], [], [])

            update_axes_limits(ax_initial, ax_initial, lattice["positions"], deformed_positions)
            side_x = np.concatenate([warp_info["sheet_bottom_x"], deformed_positions[:, 0], lattice["positions"][:, 0]])
            side_z = np.concatenate([side_sheet_bottom_z, side_sheet_top_z, side_infill_deformed_z, side_infill_initial_z])
            ax_deformed.set_xlim(side_x.min() - 0.1, side_x.max() + 0.1)
            ax_deformed.set_ylim(min(0.0, side_z.min()) - 0.1, side_z.max() + 0.2)
            ax_deformed.grid(True, alpha=0.15, lw=0.6)
            ax_deformed.set_xlabel("x (mm)")
            ax_deformed.set_ylabel("z (mm)")
            update_iso_axes_limits(ax_iso, lattice["positions"], deformed_positions, warp_info, values["sheet_t"], iso_scale, z_amp)
            metrics_artist.set_text(format_metrics(metrics, diagnostics, warp_info))

            status_text.set_text(
                f"Inverted-corner hexagon | {values['boundary_mode']} | L={int(round(values['length_mm']))} mm | W={int(round(values['width_mm']))} mm | Z={values['z_amp']:.2f}x | V={values['vertical_shrink']:.4f} | A={values['angled_shrink']:.4f} | Bar={values['vertical_bar_scale']:.2f} | Grade={values['transverse_angle_bias']:.2f} | t={values['sheet_t']:.2f} mm | k={values['spring_k']:.1f} N/mm | Anchor={values['anchor_k']:.1f} N/mm"
            )
            state["last_key"] = lattice_key
            state["last_positions"] = deformed_positions.copy()
            state["last_velocities"] = diagnostics["velocities"]
            fig.canvas.draw_idle()
        finally:
            state["updating"] = False
            if state["redraw_queued"]:
                queue_redraw()

    def queue_redraw(_=None):
        if state["updating"]:
            state["redraw_queued"] = True
            return
        redraw_timer.stop()
        redraw_timer.callbacks.clear()
        redraw_timer.add_callback(redraw)
        redraw_timer.start()

    def reset_controls(_event):
        for slider in controls["sliders"].values():
            slider.reset()
        controls["boundary_radio"].set_active(1)

    for slider in controls["sliders"].values():
        slider.on_changed(queue_redraw)
    controls["boundary_radio"].on_clicked(redraw)
    controls["reset_button"].on_clicked(reset_controls)

    redraw()
    plt.show(block=True)


if __name__ == "__main__":
    main()
