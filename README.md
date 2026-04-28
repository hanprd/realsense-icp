# ICP Pose Estimation Pipeline

This project estimates target pose by combining RealSense RGB-D capture, SAM2 segmentation, point cloud generation, and ICP registration. It can run from a live RealSense camera or from previously saved RGB/depth/intrinsics files.

## Prerequisites

- Python 3.11
- CUDA-capable environment for SAM2
- Intel RealSense camera for live capture modes

```bash
pip install https://github.com/facebookresearch/sam2.git
pip install https://github.com/Stable-X/StableDelight.git
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
pip install usd-core open3d pyrealsense2 opencv-python numpy==1.26.4 pandas pillow matplotlib
```

## File Structure

```text
0105-Codes/
  icp_main.py                  # Entry point, startup menu, and pipeline orchestration
  src/
    realsense_camera.py         # RealSense streaming/capture, startup menu, intrinsics loading
    sam_processing.py           # SAM2 segmentation, prompt selection, depth-based point cloud generation
    icp_matching.py             # FPFH/RANSAC/ICP, coordinate transforms, path transforms, Open3D visualization
  data/ref/
    segmented_ref.ply           # Default reference point cloud
    path.csv                    # Path points in the Tool coordinate system
    ref_cad.usdc                # CAD model used for path visualization
  results/                      # Generated output files
```

## Main Workflow

`icp_main.py` runs the following pipeline:

1. Load an RGB image, depth `.npy`, and `_intrinsics.npy` file with the same basename.
2. Segment the target area with SAM2.
3. Back-project the masked depth pixels into a target point cloud.
4. Load the selected reference point cloud.
5. Estimate an initial transform with FPFH/RANSAC.
6. Refine the transform with coarse and fine point-to-plane ICP.
7. Apply the ICP transform to `path.csv` in the Tool coordinate system.
8. Save generated PLY/CSV/segmentation outputs under `results/`.

## Startup Menu

Run without arguments to open the interactive startup menu.

```bash
python icp_main.py
```

Menu items:

- `[1] Live Camera Mode`: Stream from RealSense, press `S` to capture, then run ICP.
- `[2] Bypass Mode`: Select a saved PNG/depth/intrinsics set from `images/`, then run ICP.
- `[3] Reference Capture Mode`: Capture a new reference with RealSense and SAM2.
- `[4] Reference Path Setting`: Select an existing PLY file from `data/ref/` as the current reference.
- `[0] Exit`: Quit the program.

## Reference Capture Mode

Reference Capture Mode creates a new reference point cloud.

Steps:

1. A RealSense streaming window opens.
2. Press `S` to save the current RGB/depth/intrinsics capture under `data/reference_captures/`.
3. Left-click the target area in the captured image.
4. The clicked point is used as a SAM positive prompt, and segmentation starts immediately.
5. Segmented RGB/depth/mask/intrinsics/PLY files are saved as `data/ref/segmented_ref.*`.
6. `data/ref/segmented_ref.ply` is set as the active reference.
7. The saved reference point cloud is visualized in an Open3D window.

Generated reference files:

```text
data/ref/segmented_ref.png
data/ref/segmented_ref.npy
data/ref/segmented_ref_intrinsics.npy
data/ref/segmented_ref_mask.npy
data/ref/segmented_ref_mask.png
data/ref/segmented_ref.ply
results/segmented_ref_sam.png
```

## Reference Path Setting

Reference Path Setting lets you select an existing PLY file as the active reference.

Default search directory:

```text
data/ref/
```

You can select a numbered PLY file from the menu or enter `m` to type a path manually. The selected reference is used later in the same session when you run Live Camera Mode or Bypass Mode.

You can also pass a reference path directly from the command line.

```bash
python icp_main.py images/example.png --ref_ply_path data/ref/segmented_ref.ply
```

## Common Commands

Capture from RealSense and run ICP:

```bash
python icp_main.py --capture
```

Run ICP from an existing image:

```bash
python icp_main.py images/1769621562.9711416.png
```

Run without visualization windows:

```bash
python icp_main.py images/1769621562.9711416.png --no-visualize
```

Change the output directory:

```bash
python icp_main.py images/1769621562.9711416.png --output_dir results
```

Run with transformed path visualization:

```bash
python icp_main.py images/1769621562.9711416.png --visualize_path
```

## Input File Convention

If the input image is:

```text
images/example.png
```

The following files must exist in the same directory:

```text
images/example.npy
images/example_intrinsics.npy
```

`example.npy` is the depth image. `example_intrinsics.npy` is either a 3x3 camera matrix or the RealSense intrinsics dictionary saved by the capture code.

## Output Files

The default output directory is `results/`.

```text
results/sam_segmentation_<input>.png
results/icp_aligned_target_<input>.ply
results/transformed_path_<input>.csv
```

`sam_segmentation_*.png` is the SAM mask preview image. `icp_aligned_target_*.ply` is the target point cloud aligned to the reference. `transformed_path_*.csv` is the Tool-coordinate path after applying the ICP transform.

## Module Notes

### `icp_main.py`

Composes the full workflow and owns the command-line interface.

- `run_reference_capture_mode()`: Captures a new reference, runs SAM segmentation, saves reference data, and visualizes the saved PLY.
- `run_integrated_pipeline()`: Runs image loading, SAM, point cloud generation, ICP, path transform, and output saving.
- `select_reference_ply()`: Lets the user select an existing reference PLY.

### `src/realsense_camera.py`

Contains RealSense and capture-related utilities.

- `initialize_realsense()`: Initializes the RealSense pipeline, depth scale, and color-depth alignment.
- `capture_from_realsense()`: Streams camera frames and saves RGB/depth/intrinsics when `S` is pressed.
- `show_startup_menu()`: Prints the interactive startup menu.
- `select_bypass_image()`: Selects a saved PNG/depth/intrinsics set.
- `load_intrinsics()`: Normalizes an intrinsics file into a 3x3 camera matrix and depth scale.

### `src/sam_processing.py`

Contains SAM2 and segmented point cloud utilities.

- `load_sam2_model()`: Loads the SAM2 checkpoint and config.
- `segment_image()`: Generates a mask from prompt points.
- `select_sam_prompt_points()`: Uses an OpenCV window for mouse-based prompt selection.
- `create_point_cloud_from_depth()`: Converts masked depth pixels into an Open3D point cloud.
- `save_segmented_reference()`: Saves segmented RGB/depth/mask/intrinsics/PLY files.

### `src/icp_matching.py`

Contains registration and coordinate transform utilities.

- `compute_fpfh_features()`: Computes FPFH descriptors for global registration.
- `run_global_registration()`: Estimates an initial transform with FPFH/RANSAC.
- `run_icp_registration()`: Runs point-to-plane ICP.
- `extract_transform_params()`: Extracts translation and Euler angles from a 4x4 transform.
- `transform_path_points()`: Applies the ICP transform to Tool-coordinate path CSV data.
- `visualize_point_cloud()`, `visualize_path_transformation()`: Open3D visualization helpers.

## Coordinate and Scale Notes

- Camera-derived point clouds are created with `flip_y=True` and `flip_z=True`.
- The default `target_scale` is `0.0001`.
- Reference Capture Mode applies the same scale as `target_scale` to newly generated reference PLY files.
- Existing reference PLY files are assumed to already use the correct scale, so `ref_scale=1.0` by default.
- The Tool/Target z-axis flip is enabled by default. Use `--no-flip_z` to disable it.

## Troubleshooting

- `pyrealsense2 or cv2 not available`: Camera modes are unavailable. Check `pyrealsense2` and `opencv-python` installation.
- `Reference point cloud is empty`: The selected PLY is empty or invalid. Recreate it with Reference Capture Mode or select another PLY.
- `Depth file not found`: The input PNG requires a matching `.npy` depth file.
- `Intrinsics file not found`: The input PNG requires a matching `_intrinsics.npy` file.
- SAM2 CUDA errors: Check CUDA/PyTorch installation and the checkpoint path `checkpoints/sam2.1_hiera_large.pt`.
