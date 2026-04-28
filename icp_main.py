#!/usr/bin/env python3
"""
Integrated Pose Estimation Pipeline with RealSense Camera Support (ICP Version)
Input: RealSense camera capture or image file path (PNG)
Processing: Segmentation -> point cloud generation -> ICP registration
Output: Displacement, rotation angles, and visualizations

This file is responsible for the execution entry point and pipeline orchestration.
Camera, SAM, and ICP details are separated into modules under src/.
"""

import argparse
import copy
import os

import numpy as np
import open3d as o3d
from PIL import Image

from src.icp_matching import (
    compute_fpfh_features,
    draw_geometries_no_light,
    extract_transform_params,
    print_representative_position,
    run_global_registration,
    run_icp_registration,
    shift_z_min_to_zero,
    transform_path_points,
    visualize_path_transformation,
    visualize_point_cloud,
)
from src.realsense_camera import (
    REALSENSE_AVAILABLE,
    capture_from_realsense,
    load_intrinsics,
    select_bypass_image,
    show_startup_menu,
)
from src.sam_processing import (
    create_point_cloud_from_depth,
    load_sam2_model,
    save_segmented_reference,
    segment_image,
    select_sam_prompt_points,
    visualize_sam_result,
)


DEFAULT_REF_PLY_PATH = "data/ref/segmented_ref.ply"
DEFAULT_REF_OUTPUT_PREFIX = "data/ref/segmented_ref"
DEFAULT_RESULTS_DIR = "results"


def load_intrinsics_payload(intr_path):
    """Load the raw intrinsics payload so reference data preserves the original format."""
    intr_raw = np.load(intr_path, allow_pickle=True)
    if getattr(intr_raw, "dtype", None) == object:
        return intr_raw.item()
    return intr_raw


def select_reference_ply(reference_dir="data/ref", current_reference_path=None):
    """Find PLY files under the reference directory and let the user select one."""
    candidates = []
    if os.path.isdir(reference_dir):
        # Search subdirectories so both existing and newly captured reference PLY files appear.
        for root, _, files in os.walk(reference_dir):
            for filename in files:
                if filename.lower().endswith(".ply"):
                    candidates.append(os.path.join(root, filename))
    candidates = sorted(candidates)

    print("\n" + "="*70)
    print("REFERENCE PATH SETTING")
    print("="*70)
    if current_reference_path:
        print(f"Current reference: {current_reference_path}")
    print(f"Reference directory: {reference_dir}")
    print("="*70 + "\n")

    if candidates:
        for idx, path in enumerate(candidates, start=1):
            marker = "  [current]" if path == current_reference_path else ""
            print(f"  [{idx}] {path}{marker}")
    else:
        print("  No PLY files found in the reference directory.")

    print("\n  [m] Enter PLY path manually")
    print("  [0] Cancel")
    print("="*70)

    while True:
        choice = input("\nSelect reference PLY: ").strip()
        if choice == "0":
            return None
        if choice.lower() == "m":
            manual_path = input("Enter reference PLY path: ").strip()
            if not manual_path:
                print("Path is empty.")
                continue
            if not manual_path.lower().endswith(".ply"):
                print("Reference file must be a .ply file.")
                continue
            if not os.path.exists(manual_path):
                print(f"Reference PLY not found: {manual_path}")
                continue
            return manual_path
        try:
            idx = int(choice)
        except ValueError:
            print("Enter a number, m, or 0.")
            continue
        if 1 <= idx <= len(candidates):
            return candidates[idx - 1]
        print(f"Invalid choice. Enter 1-{len(candidates)}, m, or 0.")


def run_reference_capture_mode(capture_dir, output_prefix, reference_scale=0.0001,
                               visualize=True, output_dir=DEFAULT_RESULTS_DIR):
    """
    Workflow for creating a new reference.

    Captures RGB/depth/intrinsics from RealSense, uses the user-clicked point as
    a SAM prompt, segments the target region, saves segmented RGB/depth/mask and
    PLY files, then returns the saved PLY path for the next ICP run.
    """
    print("\n" + "="*70)
    print("REFERENCE CAPTURE MODE")
    print("="*70)
    print("Step 1: RealSense stream opens. Press S to capture the reference scene.")
    print("Step 2: Left click the captured target area to create the SAM prompt.")
    print("Step 3: Segmented RGB/depth data and PLY are saved as the active reference.")
    print("="*70)

    capture_path = capture_from_realsense(save_dir=capture_dir)
    if capture_path is None:
        print("Reference capture cancelled.")
        return None

    depth_path = capture_path.replace(".png", ".npy")
    intr_path = capture_path.replace(".png", "_intrinsics.npy")
    if not os.path.exists(depth_path):
        raise FileNotFoundError(f"Captured depth file not found: {depth_path}")
    if not os.path.exists(intr_path):
        raise FileNotFoundError(f"Captured intrinsics file not found: {intr_path}")

    image_np = np.array(Image.open(capture_path).convert("RGB"))
    depth_raw = np.load(depth_path)
    intrinsics, depth_scale = load_intrinsics(intr_path)
    intrinsics_payload = load_intrinsics_payload(intr_path)

    # auto_confirm=True makes the first left click immediately become the SAM prompt.
    prompt_points = select_sam_prompt_points(image_np, auto_confirm=True)
    if prompt_points is None:
        print("Reference SAM prompt selection cancelled.")
        return None

    print("\nRunning SAM segmentation for reference...")
    predictor = load_sam2_model()
    mask, score, input_points = segment_image(
        predictor,
        image_np,
        input_points=prompt_points
    )
    print(f"  Segmentation score: {score:.3f}")
    print(f"  Masked pixels: {np.sum(mask)} / {mask.size} ({100*np.sum(mask)/mask.size:.1f}%)")

    if visualize:
        os.makedirs(output_dir, exist_ok=True)
        sam_output_name = os.path.basename(f"{output_prefix}_sam.png")
        visualize_sam_result(
            image_np,
            mask,
            score,
            input_points,
            save_path=os.path.join(output_dir, sam_output_name)
        )

    point_depth = depth_raw.astype(np.float32)
    if depth_scale != 0 and depth_scale != 1.0:
        # RealSense depth is saved in raw units, so convert it before point cloud generation.
        point_depth = point_depth / depth_scale

    print("\nCreating reference point cloud...")
    reference_pcd = create_point_cloud_from_depth(
        image_np,
        point_depth,
        intrinsics,
        mask,
        flip_x=False,
        flip_y=True,
        flip_z=True
    )

    if reference_scale != 1.0:
        # New references are compared directly with targets, so apply the target scale.
        print(f"  Applying reference capture scale: {reference_scale}")
        scaled_points = np.asarray(reference_pcd.points) * reference_scale
        reference_pcd.points = o3d.utility.Vector3dVector(scaled_points)

    paths = save_segmented_reference(
        image_np=image_np,
        depth=depth_raw,
        intrinsics_payload=intrinsics_payload,
        mask=mask,
        pcd=reference_pcd,
        output_prefix=output_prefix
    )

    print("\nReference saved and set:")
    print(f"  RGB: {paths['rgb']}")
    print(f"  Depth: {paths['depth']}")
    print(f"  Intrinsics: {paths['intrinsics']}")
    print(f"  Mask: {paths['mask']}")
    print(f"  Point cloud: {paths['ply']}")

    if visualize:
        # Reload the PLY from disk so the displayed cloud verifies the saved result.
        print("\nVisualizing saved reference point cloud...")
        saved_reference_pcd = o3d.io.read_point_cloud(paths["ply"])
        if not saved_reference_pcd.has_points():
            print("Warning: saved reference point cloud is empty; visualizing in-memory reference instead.")
            saved_reference_pcd = reference_pcd
        visualize_point_cloud(
            saved_reference_pcd,
            window_name="Saved Reference Point Cloud"
        )

    return paths["ply"]


# ==================== Main Pipeline ====================

def run_integrated_pipeline(image_path, ref_ply_path=DEFAULT_REF_PLY_PATH,
                           ref_scale=1.0, target_scale=0.0001,
                           ref_downsample=None, ref_max_points=None,
                           target_downsample=None, target_max_points=None,
                           visualize=True, save_output=True,
                           output_dir=DEFAULT_RESULTS_DIR,
                           path_csv="data/ref/path.csv",
                           target_offset=np.array([-60.0, 160.0, 0.0]),
                           flip_z=True,
                           visualize_path=False,
                           ref_cad_model="data/ref/ref_cad.usdc",
                           path_sphere_radius=2.0):
    """
    Integrated pipeline: image -> segmentation -> point cloud -> ICP matching

    Processing flow:
    1. Load depth/intrinsics files with the same basename as the input image.
    2. Segment the target region with SAM.
    3. Build the target point cloud from the segmentation mask and depth.
    4. Load the reference point cloud.
    5. Estimate an initial pose with global registration (FPFH/RANSAC), then refine with ICP.
    6. If available, transform the Tool-coordinate path CSV using the ICP result.

    Args:
        image_path: Input image path (PNG).
        ref_ply_path: Reference PLY file path.
        ref_scale: Scale factor for the reference point cloud.
        target_scale: Scale factor for the target point cloud.
        ref_downsample: Reference downsampling voxel size.
        ref_max_points: Maximum number of reference points.
        target_downsample: Target downsampling voxel size.
        target_max_points: Maximum number of target points.
        visualize: Whether to visualize point cloud registration results.
        save_output: Whether to save result files.
        output_dir: Directory for generated result files.
        path_csv: CSV path containing Tool-coordinate path points.
        target_offset: Target origin in Tool coordinates [x, y, z].
        flip_z: True when Target z-axis matches negative Tool z-axis.
            Enabled by default because camera point cloud generation uses flip_z=True.
        visualize_path: Whether to visualize transformed path points with the CAD model.
        ref_cad_model: Reference CAD model file path (.usdc, .ply, etc.).
        path_sphere_radius: Sphere radius for path point visualization.
    """
    print("="*70)
    print("INTEGRATED POSE ESTIMATION PIPELINE")
    print("="*70)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Results directory: {output_dir}")
    
    # ===== Step 1: Load and validate files =====
    print("\n[Step 1] Loading input files...")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    depth_path = image_path.replace('.png', '.npy')
    intr_path = image_path.replace('.png', '_intrinsics.npy')
    
    if not os.path.exists(depth_path):
        raise FileNotFoundError(f"Depth file not found: {depth_path}")
    if not os.path.exists(intr_path):
        raise FileNotFoundError(f"Intrinsics file not found: {intr_path}")
    
    print(f"  Image: {os.path.basename(image_path)}")
    print(f"  Depth: {os.path.basename(depth_path)}")
    print(f"  Intrinsics: {os.path.basename(intr_path)}")
    
    # Load image and depth
    image = Image.open(image_path)
    image_np = np.array(image)
    depth = np.load(depth_path)
    intrinsics, depth_scale = load_intrinsics(intr_path)
    
    if depth_scale != 0 and depth_scale != 1.0:
        # Convert raw depth values when the capture file provides a depth scale.
        depth = depth / depth_scale
    
    print(f"  Image size: {image_np.shape[1]}x{image_np.shape[0]}")
    print(f"  Depth scale: {depth_scale}")
    
    # ===== Step 2: Segmentation =====
    print("\n[Step 2] Performing segmentation...")
    predictor = load_sam2_model()
    mask, score, input_points = segment_image(predictor, image_np)
    print(f"  Segmentation score: {score:.3f}")
    print(f"  Masked pixels: {np.sum(mask)} / {mask.size} ({100*np.sum(mask)/mask.size:.1f}%)")

    # Visualize segmentation result
    if visualize:
        output_name = os.path.splitext(os.path.basename(image_path))[0]
        viz_path = os.path.join(output_dir, f"sam_segmentation_{output_name}.png")
        visualize_sam_result(image_np, mask, score, input_points, save_path=viz_path)
    
    # ===== Step 3: Create Point Cloud =====
    print("\n[Step 3] Creating point cloud from depth data...")
    target_pcd = create_point_cloud_from_depth(
        image_np, depth, intrinsics, mask,
        flip_x=False, flip_y=True, flip_z=True
    )
    
    print(f"  Generated {len(target_pcd.points)} points")
    
    # Apply scale to target
    print(f"  Applying target scale: {target_scale}")
    target_points = np.asarray(target_pcd.points) * target_scale
    target_pcd.points = o3d.utility.Vector3dVector(target_points)
    
    # ===== Step 4: Load Reference Point Cloud =====
    print("\n[Step 4] Loading reference point cloud...")

    if not os.path.exists(ref_ply_path):
        raise FileNotFoundError(f"Reference not found: {ref_ply_path}")

    ref_ext = os.path.splitext(ref_ply_path)[1].lower()

    if ref_ext == '.npy':
        # Depth-map references are also supported, but require color and intrinsics files.
        ref_depth = np.load(ref_ply_path)

        ref_intr_path = ref_ply_path.replace('.npy', '_intrinsics.npy')
        if not os.path.exists(ref_intr_path):
            raise FileNotFoundError(f"Reference intrinsics not found: {ref_intr_path}")
        ref_intrinsics, ref_depth_scale = load_intrinsics(ref_intr_path)

        if ref_depth_scale != 0 and ref_depth_scale != 1.0:
            ref_depth = ref_depth / ref_depth_scale

        ref_color_path = ref_ply_path.replace('.npy', '.png')
        if os.path.exists(ref_color_path):
            ref_color = np.array(Image.open(ref_color_path))
        else:
            ref_color = np.zeros((*ref_depth.shape, 3), dtype=np.uint8)

        ref_mask = (np.isfinite(ref_depth) & (ref_depth > 0)).astype(np.uint8)

        print(f"  Reference depth: {ref_ply_path}")
        print(f"  Reference intrinsics: {ref_intr_path}")
        print(f"  Reference color: {ref_color_path if os.path.exists(ref_color_path) else '(none, using black)'}")
        print(f"  Depth scale: {ref_depth_scale}")
        print(f"  Valid depth pixels: {np.sum(ref_mask)} / {ref_mask.size}")

        ref_pcd = create_point_cloud_from_depth(
            ref_color, ref_depth, ref_intrinsics, ref_mask,
            flip_x=False, flip_y=True, flip_z=True
        )
    else:
        # The normal flow uses a PLY selected from Reference Capture Mode or Reference Path Setting.
        ref_pcd = o3d.io.read_point_cloud(ref_ply_path)
        if not ref_pcd.has_points():
            raise ValueError(f"Reference point cloud is empty: {ref_ply_path}")

    print(f"  Reference: {ref_ply_path}")
    original_ref_count = len(ref_pcd.points)
    print(f"  Original reference points: {original_ref_count}")

    # Apply scale to reference
    if ref_scale != 1.0:
        print(f"  Applying reference scale: {ref_scale}")
        ref_points_scaled = np.asarray(ref_pcd.points) * ref_scale
        ref_pcd.points = o3d.utility.Vector3dVector(ref_points_scaled)
    
    # Reference point cloud downsampling.
    if ref_downsample is not None:
        print(f"  Downsampling reference with voxel size: {ref_downsample}")
        ref_pcd = ref_pcd.voxel_down_sample(voxel_size=ref_downsample)
        downsampled_ref_count = len(ref_pcd.points)
        print(f"    Points: {original_ref_count} -> {downsampled_ref_count} ({100*downsampled_ref_count/original_ref_count:.1f}%)")
    
    if ref_max_points is not None and len(ref_pcd.points) > ref_max_points:
        print(f"  Limiting reference to {ref_max_points} points via random sampling")
        indices = np.random.choice(len(ref_pcd.points), ref_max_points, replace=False)
        ref_pcd = ref_pcd.select_by_index(indices)
        final_ref_count = len(ref_pcd.points)
        print(f"    Points: {downsampled_ref_count if ref_downsample else original_ref_count} -> {final_ref_count}")
    
    # Target point cloud downsampling.
    original_target_count = len(target_pcd.points)
    
    if target_downsample is not None:
        print(f"  Downsampling target with voxel size: {target_downsample}")
        target_pcd = target_pcd.voxel_down_sample(voxel_size=target_downsample)
        downsampled_count = len(target_pcd.points)
        print(f"    Points: {original_target_count} -> {downsampled_count} ({100*downsampled_count/original_target_count:.1f}%)")
    
    if target_max_points is not None and len(target_pcd.points) > target_max_points:
        print(f"  Limiting target to {target_max_points} points via random sampling")
        indices = np.random.choice(len(target_pcd.points), target_max_points, replace=False)
        target_pcd = target_pcd.select_by_index(indices)
        final_count = len(target_pcd.points)
        print(f"    Points: {downsampled_count if target_downsample else original_target_count} -> {final_count}")
    
    # Align minimum z values so ICP is less sensitive to unnecessary z-offset.
    shift_z_min_to_zero(ref_pcd, "Reference")
    shift_z_min_to_zero(target_pcd, "Target")
    
    print("\nRepresentative positions before alignment:")
    print_representative_position(ref_pcd, "Reference")
    print_representative_position(target_pcd, "Target")
    
    # === Pre-registration visualization ===
    if visualize:
        print("\n" + "="*50)
        print("PRE-MATCHING VISUALIZATION")
        print("="*50)
        
        # Reference visualization.
        visualize_point_cloud(ref_pcd, window_name="Reference Point Cloud", color=[0.0, 0.5, 1.0])
        
        # Target visualization.
        visualize_point_cloud(target_pcd, window_name="Target Point Cloud", color=[1.0, 0.5, 0.0])
    
    # ===== Step 5: ICP Pose Estimation =====
    print("\n" + "="*50)
    print("[Step 5] Running ICP pose estimation...")
    print("="*50)

    ref_points = np.asarray(ref_pcd.points)
    target_points = np.asarray(target_pcd.points)

    # Choose voxel size from model extent to handle point density differences.
    all_points = np.concatenate([ref_points, target_points], axis=0)
    size = np.max(all_points, axis=0) - np.min(all_points, axis=0)
    max_dim = np.max(size)
    voxel_size = max_dim * 0.02  # 2% of max dimension
    print(f"  Auto voxel size: {voxel_size:.6f}")

    # FPFH/RANSAC is faster and more stable on downsampled point clouds.
    print("\nPreparing point clouds for registration...")
    source_down = target_pcd.voxel_down_sample(voxel_size)
    target_down = ref_pcd.voxel_down_sample(voxel_size)
    print(f"  Source (target) downsampled: {len(target_pcd.points)} -> {len(source_down.points)}")
    print(f"  Target (ref) downsampled: {len(ref_pcd.points)} -> {len(target_down.points)}")

    # Estimate normals
    print("Estimating normals...")
    radius_normal = voxel_size * 2.0
    target_pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    ref_pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    source_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    target_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

    # Stage 1: Global Registration (FPFH + RANSAC)
    print("\nStage 1: Global Registration (FPFH + RANSAC)")
    source_fpfh = compute_fpfh_features(source_down, voxel_size)
    target_fpfh = compute_fpfh_features(target_down, voxel_size)

    global_result = run_global_registration(
        source_down, target_down, source_fpfh, target_fpfh, voxel_size)
    print(f"  RANSAC fitness: {global_result.fitness:.6f}")
    print(f"  RANSAC inlier RMSE: {global_result.inlier_rmse:.6f}")
    print(f"  Correspondences: {len(global_result.correspondence_set)}")

    # Stage 2: Coarse ICP (Point-to-Plane)
    print("\nStage 2: Coarse ICP (Point-to-Plane)")
    coarse_distance = voxel_size * 5.0
    coarse_result = run_icp_registration(
        target_pcd, ref_pcd, global_result.transformation, coarse_distance)
    print(f"  Coarse ICP fitness: {coarse_result.fitness:.6f}")
    print(f"  Coarse ICP inlier RMSE: {coarse_result.inlier_rmse:.6f}")

    # Stage 3: Fine ICP (Point-to-Plane)
    print("\nStage 3: Fine ICP (Point-to-Plane)")
    fine_distance = voxel_size * 1.5
    fine_result = run_icp_registration(
        target_pcd, ref_pcd, coarse_result.transformation, fine_distance)
    print(f"  Fine ICP fitness: {fine_result.fitness:.6f}")
    print(f"  Fine ICP inlier RMSE: {fine_result.inlier_rmse:.6f}")

    # Extract results
    final_transform = fine_result.transformation
    best_s3 = extract_transform_params(final_transform)
    cost3 = fine_result.inlier_rmse

    # ===== Step 6: Results =====
    print("\n" + "="*70)
    print("FINAL ESTIMATION RESULTS")
    print("="*70)
    print(f"ICP Fitness: {fine_result.fitness:.6f}")
    print(f"ICP Inlier RMSE: {cost3:.6f}")
    print(f"Displacement (Translation) [x, y, z]: {best_s3[:3]}")
    print(f"Rotation Angles (Euler ZYX) [psi, theta, phi] (rad): {best_s3[3:]}")
    print(f"Rotation Angles (deg): {np.degrees(best_s3[3:])}")
    print(f"\nTransformation Matrix:")
    print(final_transform)

    # Transform target
    final_pcd = copy.deepcopy(target_pcd)
    final_pcd.transform(final_transform)

    # ===== Step 6.5: Transform Path Points =====
    if os.path.exists(path_csv):
        print("\n" + "="*70)
        print("TRANSFORMING PATH POINTS (Tool Coordinate System)")
        print("="*70)
        print(f"Path CSV: {path_csv}")
        print(f"Target offset (Tool coords): {target_offset}")
        print(f"Z-axis flip: {'Yes (Target z = -Tool z)' if flip_z else 'No (same direction)'}")

        transformed_path_df = transform_path_points(
            path_csv,
            displacement=best_s3[:3],
            rotation=best_s3[3:],
            target_offset=target_offset,
            flip_z=flip_z
        )

        print("\nTransformed Path Points (Position):")
        print("-" * 100)
        print(f"{'Time':<6} {'Original (Tool)':<40} {'Transformed (Tool)':<40}")
        print(f"{'':6} {'X':>12} {'Y':>12} {'Z':>12} {'':4} {'X':>12} {'Y':>12} {'Z':>12}")
        print("-" * 100)

        for _, row in transformed_path_df.iterrows():
            print(f"{int(row['time']):<6} "
                  f"{row['x']:>12.2f} {row['y']:>12.2f} {row['z']:>12.2f}    "
                  f"{row['x_transformed']:>12.2f} {row['y_transformed']:>12.2f} {row['z_transformed']:>12.2f}")

        print("-" * 100)

        print("\nTransformed Path Points (Rotation - radians):")
        print("-" * 100)
        print(f"{'Time':<6} {'Original (Tool)':<40} {'Transformed (Tool)':<40}")
        print(f"{'':6} {'RX':>12} {'RY':>12} {'RZ':>12} {'':4} {'RX':>12} {'RY':>12} {'RZ':>12}")
        print("-" * 100)

        for _, row in transformed_path_df.iterrows():
            print(f"{int(row['time']):<6} "
                  f"{row['rx']:>12.4f} {row['ry']:>12.4f} {row['rz']:>12.4f}    "
                  f"{row['rx_transformed']:>12.4f} {row['ry_transformed']:>12.4f} {row['rz_transformed']:>12.4f}")

        print("-" * 100)

        print("\nTransformed Path Points (Rotation - degrees):")
        print("-" * 100)
        print(f"{'Time':<6} {'Original (Tool)':<40} {'Transformed (Tool)':<40}")
        print(f"{'':6} {'RX':>12} {'RY':>12} {'RZ':>12} {'':4} {'RX':>12} {'RY':>12} {'RZ':>12}")
        print("-" * 100)

        for _, row in transformed_path_df.iterrows():
            print(f"{int(row['time']):<6} "
                  f"{np.degrees(row['rx']):>12.2f} {np.degrees(row['ry']):>12.2f} {np.degrees(row['rz']):>12.2f}    "
                  f"{np.degrees(row['rx_transformed']):>12.2f} {np.degrees(row['ry_transformed']):>12.2f} {np.degrees(row['rz_transformed']):>12.2f}")

        print("-" * 100)

        # Calculate displacement in Tool coordinate system
        position_displacements = transformed_path_df[['x_transformed', 'y_transformed', 'z_transformed']].values - \
                                 transformed_path_df[['x', 'y', 'z']].values

        rotation_displacements = transformed_path_df[['rx_transformed', 'ry_transformed', 'rz_transformed']].values - \
                                 transformed_path_df[['rx', 'ry', 'rz']].values

        print("\nPosition Displacements (Tool Coordinate System):")
        print("-" * 70)
        print(f"{'Time':<6} {'ΔX':>12} {'ΔY':>12} {'ΔZ':>12} {'Magnitude':>12}")
        print("-" * 70)

        for i, (_, row) in enumerate(transformed_path_df.iterrows()):
            dx, dy, dz = position_displacements[i]
            magnitude = np.linalg.norm(position_displacements[i])
            print(f"{int(row['time']):<6} {dx:>12.2f} {dy:>12.2f} {dz:>12.2f} {magnitude:>12.2f}")

        print("-" * 70)

        print("\nRotation Displacements (radians):")
        print("-" * 70)
        print(f"{'Time':<6} {'ΔRX':>12} {'ΔRY':>12} {'ΔRZ':>12} {'Magnitude':>12}")
        print("-" * 70)

        for i, (_, row) in enumerate(transformed_path_df.iterrows()):
            drx, dry, drz = rotation_displacements[i]
            magnitude = np.linalg.norm(rotation_displacements[i])
            print(f"{int(row['time']):<6} {drx:>12.4f} {dry:>12.4f} {drz:>12.4f} {magnitude:>12.4f}")

        print("-" * 70)

        print("\nRotation Displacements (degrees):")
        print("-" * 70)
        print(f"{'Time':<6} {'ΔRX':>12} {'ΔRY':>12} {'ΔRZ':>12} {'Magnitude':>12}")
        print("-" * 70)

        for i, (_, row) in enumerate(transformed_path_df.iterrows()):
            drx_deg, dry_deg, drz_deg = np.degrees(rotation_displacements[i])
            magnitude_deg = np.linalg.norm(np.degrees(rotation_displacements[i]))
            print(f"{int(row['time']):<6} {drx_deg:>12.2f} {dry_deg:>12.2f} {drz_deg:>12.2f} {magnitude_deg:>12.2f}")

        print("-" * 70)

        # Visualize path transformation if requested
        if visualize_path:
            visualize_path_transformation(
                transformed_path_df,
                displacement=best_s3[:3],
                rotation=best_s3[3:],
                target_offset=target_offset,
                ref_model_path=ref_cad_model,
                sphere_radius=path_sphere_radius,
                flip_z=flip_z
            )
    else:
        print(f"\nWarning: Path CSV file not found: {path_csv}")
        transformed_path_df = None

    # ===== Step 7: Save results =====
    if save_output:
        output_name = os.path.splitext(os.path.basename(image_path))[0]

        # Save aligned point cloud
        output_path = os.path.join(output_dir, f"icp_aligned_target_{output_name}.ply")
        o3d.io.write_point_cloud(output_path, final_pcd)
        print(f"\nSaved aligned target to '{output_path}'")

        # Save transformed path points
        if transformed_path_df is not None:
            path_output = os.path.join(output_dir, f"transformed_path_{output_name}.csv")
            transformed_path_df.to_csv(path_output, index=False)
            print(f"Saved transformed path to '{path_output}'")
    
    # ===== Step 8: Visualization =====
    if visualize:
        print("Visualizing result... (Close window to continue)")
        ref_temp = copy.deepcopy(ref_pcd)
        target_temp = copy.deepcopy(final_pcd)
        
        ref_temp.paint_uniform_color([0.5, 0.5, 0.5])  # Gray
        target_temp.paint_uniform_color([1, 0, 0])     # Red
        
        # Combine point clouds for axis calculation
        combined_pcd = ref_temp + target_temp
        
        bbox = combined_pcd.get_axis_aligned_bounding_box()
        extent = np.linalg.norm(bbox.get_extent())
        axis_size = max(0.05, extent * 0.1)
        axis_origin = combined_pcd.get_center()
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size, origin=axis_origin)
        
        draw_geometries_no_light(
            [ref_temp, target_temp, axis],
            window_name="Registration Result",
            width=1280,
            height=720
        )

    return best_s3, cost3, transformed_path_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Integrated Pose Estimation Pipeline with ICP Registration",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Camera or file input
    parser.add_argument("image", nargs='?', default=None,
                       help="Path to input image file (PNG), or use --capture to capture from camera")
    parser.add_argument("--capture", action="store_true",
                       help="Capture image from RealSense camera instead of loading from file")
    parser.add_argument("--capture_dir", default="./data/captured_data",
                       help="Directory to save captured data (default: ./data/captured_data)")
    parser.add_argument("--bypass_dir", default="images",
                       help="Directory for bypass images (default: images)")

    # Reference and processing parameters
    parser.add_argument("--ref_ply_path", default=DEFAULT_REF_PLY_PATH,
                       help=f"Reference PLY path (default: {DEFAULT_REF_PLY_PATH})")
    parser.add_argument("--reference_dir", default="data/ref",
                       help="Directory used by Reference Path Setting (default: data/ref)")
    parser.add_argument("--reference_capture_dir", default="./data/reference_captures",
                       help="Directory to save raw reference captures (default: ./data/reference_captures)")
    parser.add_argument("--reference_output_prefix", default=DEFAULT_REF_OUTPUT_PREFIX,
                       help=f"Output prefix for Reference Capture Mode (default: {DEFAULT_REF_OUTPUT_PREFIX})")
    parser.add_argument("--output_dir", default=DEFAULT_RESULTS_DIR,
                       help=f"Directory to save generated results (default: {DEFAULT_RESULTS_DIR})")
    parser.add_argument("--ref_scale", type=float, default=1.0,
                       help="Scale factor for reference point cloud (default: 1.0)")
    parser.add_argument("--target_scale", type=float, default=0.0001,
                       help="Scale factor for target point cloud (default: 0.0001)")
    parser.add_argument("--ref_downsample", type=float, default=None,
                       help="Downsample reference point cloud with voxel size")
    parser.add_argument("--ref_max_points", type=int, default=None,
                       help="Maximum number of points in reference")
    parser.add_argument("--target_downsample", type=float, default=None,
                       help="Downsample target point cloud with voxel size")
    parser.add_argument("--target_max_points", type=int, default=None,
                       help="Maximum number of points in target")

    # Visualization and output
    parser.add_argument("--no-visualize", action="store_true",
                       help="Disable visualization")
    parser.add_argument("--no-save", action="store_true",
                       help="Disable saving output files")

    # Path transformation parameters
    parser.add_argument("--path_csv", default="data/ref/path.csv",
                       help="Path to CSV file with path points in Tool coordinates (default: data/ref/path.csv)")
    parser.add_argument("--target_offset", nargs=3, type=float, default=[-60.0, 160.0, 0.0],
                       metavar=('X', 'Y', 'Z'),
                       help="Target coordinate system origin in Tool coordinates (default: -60 160 0)")
    parser.add_argument("--no-flip_z", action="store_true",
                       help="Disable z-axis flip between Tool and Target coordinate systems (default: flip is enabled)")
    parser.add_argument("--visualize_path", action="store_true",
                       help="Visualize transformed path points with reference CAD model")
    parser.add_argument("--ref_cad_model", default="data/ref/ref_cad.usdc",
                       help="Path to reference CAD model file (default: data/ref/ref_cad.usdc)")
    parser.add_argument("--path_sphere_radius", type=float, default=2.0,
                       help="Radius of spheres at path points for visualization (default: 2.0)")

    args = parser.parse_args()

    reference_ply_path = args.ref_ply_path
    image_path = None

    # Determine image path
    if args.image is not None:
        # Direct file path provided via CLI
        image_path = args.image
    elif args.capture:
        # Capture-only mode (no interactive menu)
        if not REALSENSE_AVAILABLE:
            print("Error: RealSense library not available.")
            print("Install with: pip install pyrealsense2 opencv-python")
            exit(1)
        image_path = capture_from_realsense(save_dir=args.capture_dir)
        if image_path is None:
            print("No image captured. Exiting.")
            exit(0)
    else:
        # Default: interactive startup menu
        while True:
            mode = show_startup_menu(current_reference_path=reference_ply_path)

            if mode == 0:
                print("Exiting.")
                exit(0)
            elif mode == 1:
                # Live camera mode
                if not REALSENSE_AVAILABLE:
                    print("Error: RealSense library not available.")
                    print("Install with: pip install pyrealsense2 opencv-python")
                    continue
                image_path = capture_from_realsense(save_dir=args.capture_dir)
                if image_path is None:
                    print("No image captured.")
                    continue
                break
            elif mode == 2:
                # Bypass mode - no camera needed
                bypass_path = select_bypass_image(bypass_dir=args.bypass_dir)
                if bypass_path is None:
                    print("No image selected.")
                    continue
                image_path = bypass_path
                print(f"\n[BYPASS MODE] Using image directly: {image_path}")
                print("Skipping camera connection.\n")
                break
            elif mode == 3:
                # Reference Capture Mode
                if not REALSENSE_AVAILABLE:
                    print("Error: RealSense library not available.")
                    print("Install with: pip install pyrealsense2 opencv-python")
                    continue
                new_reference = run_reference_capture_mode(
                    capture_dir=args.reference_capture_dir,
                    output_prefix=args.reference_output_prefix,
                    reference_scale=args.target_scale,
                    visualize=not args.no_visualize,
                    output_dir=args.output_dir
                )
                if new_reference is not None:
                    reference_ply_path = new_reference
                continue
            elif mode == 4:
                # Reference Path Setting
                selected_reference = select_reference_ply(
                    reference_dir=args.reference_dir,
                    current_reference_path=reference_ply_path
                )
                if selected_reference is not None:
                    reference_ply_path = selected_reference
                    print(f"\nReference set to: {reference_ply_path}")
                continue

    # Flip z by default, disable only if --no-flip_z is specified
    flip_z = not args.no_flip_z

    # Convert target_offset list to numpy array
    target_offset = np.array(args.target_offset)

    try:
        run_integrated_pipeline(
            image_path,
            ref_ply_path=reference_ply_path,
            ref_scale=args.ref_scale,
            target_scale=args.target_scale,
            ref_downsample=args.ref_downsample,
            ref_max_points=args.ref_max_points,
            target_downsample=args.target_downsample,
            target_max_points=args.target_max_points,
            visualize=not args.no_visualize,
            save_output=not args.no_save,
            output_dir=args.output_dir,
            path_csv=args.path_csv,
            target_offset=target_offset,
            flip_z=flip_z,
            visualize_path=args.visualize_path,
            ref_cad_model=args.ref_cad_model,
            path_sphere_radius=args.path_sphere_radius
        )
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

'''
Example usage (ICP version):

==================================================
0. DEFAULT: INTERACTIVE MODE
==================================================

# Launch interactive menu (default, no flags needed)
python icp_main.py

# With custom bypass directory
python icp_main.py --bypass_dir images

# With path visualization enabled
python icp_main.py --visualize_path

==================================================
1. CAPTURE FROM REALSENSE CAMERA
==================================================

# Capture from RealSense camera and run calibration
python icp_main.py --capture --visualize_path

# Capture with custom save directory
python icp_main.py --capture --capture_dir ./my_captures

==================================================
2. USE EXISTING IMAGE FILE
==================================================

# Default usage (with z-axis flip enabled by default)
python icp_main.py calibration_images/images3/pos5_1769008647.036321.png \
    --path_csv data/ref/path.csv \
    --target_offset -60 160 0

# With path visualization
python icp_main.py calibration_images/images3/pos5_1769008647.036321.png \
    --path_csv data/ref/path.csv \
    --target_offset -60 160 0 \
    --visualize_path

==================================================
'''
