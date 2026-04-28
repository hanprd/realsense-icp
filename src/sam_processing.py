"""
SAM2 segmentation and segmented point-cloud generation utilities.

This module creates target masks from images and builds Open3D point clouds from
mask/depth/intrinsics data. It also handles mouse prompt selection and segmented
reference saving for Reference Capture Mode.
"""

import os

import numpy as np
import open3d as o3d
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

try:
    import cv2  # noqa: F401
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


def load_sam2_model(checkpoint_path="checkpoints/sam2.1_hiera_large.pt",
                    config_path="configs/sam2.1/sam2.1_hiera_l.yaml"):
    """Load the SAM2 checkpoint/config and return an image predictor."""
    print("Loading SAM2 model...")
    sam2_model = build_sam2(config_path, checkpoint_path, device="cuda")
    predictor = SAM2ImagePredictor(sam2_model)
    return predictor


def segment_image(predictor, image_np, input_points=None, input_labels=None):
    """Use SAM prompt points and select the highest-scoring segmentation mask."""
    if input_points is None:
        # Keep the existing fixed prompt for the normal ICP run.
        height, width = image_np.shape[:2]
        center_x = width // 2
        center_y = height // 2

        input_points = np.array([
            [center_x + 200, center_y - 200],
            [center_x + 400, center_y - 100],
            [center_x + 600, center_y - 150]
        ])
    else:
        # Reference Capture Mode passes user-clicked coordinates as prompts.
        input_points = np.asarray(input_points, dtype=np.float32)
        if input_points.ndim == 1:
            input_points = input_points.reshape(1, 2)

    if input_labels is None:
        input_labels = np.ones(len(input_points), dtype=np.int32)
    else:
        input_labels = np.asarray(input_labels, dtype=np.int32)

    predictor.set_image(image_np)
    masks, scores, _ = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        multimask_output=True,
    )

    best_mask_idx = np.argmax(scores)
    best_mask = masks[best_mask_idx]
    best_score = scores[best_mask_idx]

    return best_mask, best_score, input_points


def select_sam_prompt_points(image_np, window_name="Reference Prompt Selection",
                             auto_confirm=False):
    """Select SAM positive prompt points with the mouse in an OpenCV window."""
    if not CV2_AVAILABLE:
        raise RuntimeError("OpenCV is required for mouse-based prompt selection.")

    import cv2

    points = []
    confirmed = False
    base_display = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    display = base_display.copy()

    def redraw():
        nonlocal display
        display = base_display.copy()
        instruction = "Left click target area to segment" if auto_confirm else \
            "Left click target area. Enter/S: segment, R: reset, Q/Esc: cancel"
        cv2.putText(display, instruction,
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        for idx, (x, y) in enumerate(points, start=1):
            cv2.drawMarker(display, (x, y), (0, 0, 255), markerType=cv2.MARKER_STAR,
                           markerSize=28, thickness=2)
            cv2.putText(display, str(idx), (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    def on_mouse(event, x, y, flags, param):
        nonlocal confirmed
        if event == cv2.EVENT_LBUTTONDOWN:
            # In auto-confirm mode, the first click immediately starts segmentation.
            points.append((x, y))
            redraw()
            if auto_confirm:
                confirmed = True

    redraw()
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    print("\nReference prompt selection:")
    print("  Left click target area to add SAM positive points.")
    if auto_confirm:
        print("  SAM segmentation starts immediately after the first left click.")
        print("  Press Q/Esc to cancel before clicking.")
    else:
        print("  Press Enter or S to run SAM segmentation.")
        print("  Press R to reset points, Q/Esc to cancel.")

    try:
        while True:
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF

            if confirmed and points:
                return np.array(points, dtype=np.float32)
            if key in (13, ord('s')):
                if points:
                    return np.array(points, dtype=np.float32)
                print("Select at least one target point before running SAM.")
            elif key == ord('r'):
                points.clear()
                redraw()
            elif key in (27, ord('q')):
                return None
    finally:
        try:
            cv2.destroyWindow(window_name)
        except cv2.error:
            pass


def save_segmented_reference(image_np, depth, intrinsics_payload, mask, pcd,
                             output_prefix="data/ref/segmented_ref"):
    """Save Reference Capture Mode outputs as RGB/depth/mask/intrinsics/PLY files."""
    output_dir = os.path.dirname(output_prefix)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    mask_bool = mask.astype(bool)
    # Keep the original resolution and zero only RGB/depth values outside the mask.
    segmented_rgb = np.zeros_like(image_np)
    segmented_rgb[mask_bool] = image_np[mask_bool]

    segmented_depth = np.zeros_like(depth)
    segmented_depth[mask_bool] = depth[mask_bool]

    rgb_path = f"{output_prefix}.png"
    depth_path = f"{output_prefix}.npy"
    intrinsics_path = f"{output_prefix}_intrinsics.npy"
    mask_path = f"{output_prefix}_mask.npy"
    mask_png_path = f"{output_prefix}_mask.png"
    ply_path = f"{output_prefix}.ply"

    Image.fromarray(segmented_rgb).save(rgb_path)
    np.save(depth_path, segmented_depth)
    np.save(intrinsics_path, intrinsics_payload)
    np.save(mask_path, mask.astype(np.uint8))
    Image.fromarray((mask_bool.astype(np.uint8) * 255)).save(mask_png_path)
    o3d.io.write_point_cloud(ply_path, pcd)

    return {
        "rgb": rgb_path,
        "depth": depth_path,
        "intrinsics": intrinsics_path,
        "mask": mask_path,
        "mask_png": mask_png_path,
        "ply": ply_path,
    }


def visualize_sam_result(image_np, mask, score, input_points, save_path=None):
    """
    Visualize SAM segmentation result

    Args:
        image_np: Original image (RGB)
        mask: Segmentation mask
        score: Segmentation score
        input_points: Input prompt points
        save_path: Optional path to save visualization
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Original image
    axes[0].imshow(image_np)
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Mask overlay
    axes[1].imshow(image_np)
    # Create colored mask overlay
    mask_overlay = np.zeros((*mask.shape, 4))
    mask_bool = mask.astype(bool)  # Convert to boolean type
    mask_overlay[mask_bool] = [0, 1, 0, 0.5]  # Green with 50% transparency
    axes[1].imshow(mask_overlay)

    # Draw input points
    axes[1].scatter(input_points[:, 0], input_points[:, 1],
                   c='red', s=200, marker='*', edgecolors='white', linewidths=2)
    axes[1].set_title(f'Segmentation Result (Score: {score:.3f})',
                     fontsize=14, fontweight='bold')
    axes[1].axis('off')

    # Mask only
    axes[2].imshow(mask, cmap='gray')
    axes[2].set_title('Segmentation Mask', fontsize=14, fontweight='bold')
    axes[2].axis('off')

    # Add statistics
    masked_pixels = np.sum(mask)
    total_pixels = mask.size
    coverage = 100 * masked_pixels / total_pixels

    fig.suptitle(f'SAM2 Segmentation Result\n'
                f'Masked pixels: {masked_pixels:,} / {total_pixels:,} ({coverage:.1f}%)',
                fontsize=16, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved segmentation visualization to: {save_path}")

    plt.show(block=False)
    plt.pause(2)  # Show for 2 seconds

    # Ask user if they want to keep the window open
    if CV2_AVAILABLE:
        try:
            import cv2
            print("\nPress any key in the matplotlib window to continue, or close the window...")
            plt.waitforbuttonpress(timeout=10)
        except:
            pass

    plt.close('all')

    plt.close(fig)


def create_point_cloud_from_depth(image_np, depth, intrinsics, mask, 
                                  flip_x=False, flip_y=True, flip_z=True,
                                  nb_neighbors=80, std_ratio=2.0):
    """Back-project masked depth pixels through camera intrinsics into a point cloud."""
    sign_x = -1.0 if flip_x else 1.0
    sign_y = -1.0 if flip_y else 1.0
    sign_z = -1.0 if flip_z else 1.0
    
    height, width = image_np.shape[:2]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    
    valid_mask = (mask > 0) & np.isfinite(depth) & (depth > 0)
    if not np.any(valid_mask):
        raise ValueError("No valid depth points after masking")
    
    # Convert pixel coordinates (u, v) and depth z into 3D points with a pinhole model.
    v_coords, u_coords = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    u = u_coords[valid_mask]
    v = v_coords[valid_mask]
    z = depth[valid_mask]
    
    x = sign_x * (u - cx) * z / fx
    y = sign_y * (v - cy) * z / fy
    z = sign_z * z
    
    points = np.stack([x, y, z], axis=1)
    colors = image_np[valid_mask].reshape(-1, 3) / 255.0
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Statistical Outlier Removal reduces depth noise and isolated mask-edge points.
    print(f"  Applying Statistical Outlier Removal (nb_neighbors={nb_neighbors}, std_ratio={std_ratio})")
    inlier_cloud, inlier_indices = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    
    print(f"  Points: {len(points)} -> {len(inlier_indices)} "
          f"(removed {len(points) - len(inlier_indices)} outliers)")
    
    return inlier_cloud
