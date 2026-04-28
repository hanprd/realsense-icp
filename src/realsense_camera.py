"""
RealSense camera capture and camera metadata utilities.

This module handles camera streaming, RGB/depth/intrinsics capture, the startup
menu, and bypass image selection. Camera-related imports are optional so file
based processing can still run without pyrealsense2 or OpenCV.
"""

import os
import time

import numpy as np

try:
    import pyrealsense2 as rs
    import cv2
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False
    print("Warning: pyrealsense2 or cv2 not available. Camera capture will be disabled.")


# RealSense stream settings. Color/depth are captured at the same resolution and aligned.
RS_WIDTH, RS_HEIGHT = 1280, 720
RS_FPS = 30
RS_DEPTH_PRESET_INDEX = 3  # High Accuracy
RS_DEPTH_ALPHA = 0.03


def initialize_realsense():
    """Initialize the RealSense pipeline, stream config, depth scale, and align object."""
    if not REALSENSE_AVAILABLE:
        raise RuntimeError("RealSense library not available. Install with: pip install pyrealsense2 opencv-python")

    pipeline = rs.pipeline()
    config = rs.config()

    # Get device and configure depth sensor
    pipeline_wrapper = rs.pipeline_wrapper(pipeline)
    pipeline_profile = config.resolve(pipeline_wrapper)
    device = pipeline_profile.get_device()

    # Configure depth sensor preset
    depth_sensor = device.first_depth_sensor()
    depth_sensor.set_option(rs.option.visual_preset, RS_DEPTH_PRESET_INDEX)

    # Check for RGB camera
    if not any(s.get_info(rs.camera_info.name) == 'RGB Camera' for s in device.sensors):
        raise RuntimeError("The system requires Depth camera with Color sensor")

    # Configure streams
    config.enable_stream(rs.stream.color, RS_WIDTH, RS_HEIGHT, rs.format.bgr8, RS_FPS)
    config.enable_stream(rs.stream.depth, RS_WIDTH, RS_HEIGHT, rs.format.z16, RS_FPS)

    # Start pipeline
    pipeline.start(config)

    # Get profile and depth scale
    profile = pipeline.get_active_profile()
    depth_scale = depth_sensor.get_depth_scale()

    # Create align object
    align = rs.align(rs.stream.color)

    print(f"RealSense initialized successfully")
    print(f"  Resolution: {RS_WIDTH}x{RS_HEIGHT}")
    print(f"  Depth scale: {depth_scale}")

    return pipeline, profile, depth_scale, align


def capture_from_realsense(save_dir='./captured_data', bypass_image_path=None):
    """
    Capture images from RealSense camera

    Args:
        save_dir: Directory to save captured data
        bypass_image_path: If set, camera streams for display only and this
                          path is returned when 's' is pressed (bypass mode)

    Returns:
        Path to the captured image file (or bypass image path)
    """
    if not REALSENSE_AVAILABLE:
        if bypass_image_path:
            print("[BYPASS MODE] Camera not available, using bypass image directly.")
            return bypass_image_path
        raise RuntimeError("RealSense library not available")

    os.makedirs(save_dir, exist_ok=True)

    print("\n" + "="*70)
    if bypass_image_path:
        print("REALSENSE CAMERA STREAM (BYPASS MODE)")
        print(f"Processing will use: {os.path.basename(bypass_image_path)}")
    else:
        print("REALSENSE CAMERA CAPTURE MODE")
    print("="*70)
    print("Press 's' to " + ("proceed with bypass image" if bypass_image_path else "capture and save"))
    print("Press 'q' to quit without saving")
    print("="*70 + "\n")

    # Create the align object during initialization so color/depth share the same frame.
    pipeline, profile, depth_scale, align = initialize_realsense()

    if bypass_image_path:
        window_title = 'RealSense Camera [BYPASS] - Press S to proceed, Q to quit'
    else:
        window_title = 'RealSense Camera - Press S to capture, Q to quit'
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)

    captured_path = None

    try:
        while True:
            # Get frames
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)

            aligned_depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not aligned_depth_frame or not color_frame:
                continue

            # Convert to numpy arrays
            depth_image = np.asanyarray(aligned_depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            # Create visualization
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=RS_DEPTH_ALPHA),
                cv2.COLORMAP_JET
            )
            visualization = np.hstack((color_image, depth_colormap))

            # Add bypass mode overlay
            if bypass_image_path:
                cv2.putText(visualization, "[BYPASS MODE]", (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                bypass_name = os.path.basename(bypass_image_path)
                cv2.putText(visualization, f"File: {bypass_name}", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow(window_title, visualization)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s'):
                if bypass_image_path:
                    # Bypass mode: use pre-saved image
                    captured_path = bypass_image_path
                    print(f"\n[BYPASS MODE] Using pre-saved image:")
                    print(f"  Image: {bypass_image_path}")
                    print("\nReturning to main pipeline...\n")
                    break
                else:
                    # Normal mode: save current frame
                    timestamp = time.time()
                    # timestamp = 'temp'

                    # Convert BGR to RGB for saving
                    color_image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)

                    # RGB, depth, and intrinsics share the same timestamp basename.
                    image_path = f'{save_dir}/{timestamp}.png'
                    depth_path = f'{save_dir}/{timestamp}.npy'
                    intrinsics_path = f'{save_dir}/{timestamp}_intrinsics.npy'

                    cv2.imwrite(image_path, color_image)  # Save as BGR (OpenCV format)
                    np.save(depth_path, depth_image)

                    # depth_scale is required later to convert raw depth to physical units.
                    color_intrinsics = rs.video_stream_profile(
                        profile.get_stream(rs.stream.color)
                    ).get_intrinsics()

                    intrinsics_data = {
                        'width': color_intrinsics.width,
                        'height': color_intrinsics.height,
                        'fx': color_intrinsics.fx,
                        'fy': color_intrinsics.fy,
                        'ppx': color_intrinsics.ppx,
                        'ppy': color_intrinsics.ppy,
                        'depth_scale': depth_scale
                    }
                    np.save(intrinsics_path, intrinsics_data)

                    captured_path = image_path

                    print(f"\nCaptured and saved:")
                    print(f"  Image: {image_path}")
                    print(f"  Depth: {depth_path}")
                    print(f"  Intrinsics: {intrinsics_path}")
                    print("\nReturning to main pipeline...\n")
                    break

            elif key == ord('q'):
                print("\nCapture cancelled by user")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        cv2.destroyAllWindows()
        pipeline.stop()

    return captured_path


def show_startup_menu(current_reference_path=None):
    """Show the execution mode menu and the current reference PLY path."""
    print("\n" + "="*70)
    print("POSE ESTIMATION PIPELINE - STARTUP MENU")
    print("="*70)
    if current_reference_path:
        print(f"\n  Current reference: {current_reference_path}")
    print("\n  [1] Live Camera Mode (capture and use RealSense frames)")
    print("  [2] Bypass Mode (camera streams, but use saved images for processing)")
    print("  [3] Reference Capture Mode (capture and save a new reference)")
    print("  [4] Reference Path Setting (select reference PLY file)")
    print("  [0] Exit")
    print("\n" + "="*70)

    while True:
        try:
            choice = int(input("\nSelect mode: "))
            if choice in [0, 1, 2, 3, 4]:
                return choice
            print("Invalid choice. Enter 0, 1, 2, 3, or 4.")
        except ValueError:
            print("Please enter a number.")


def select_bypass_image(bypass_dir='images'):
    """Select an image from bypass_dir and show whether matching depth/intrinsics exist."""
    if not os.path.exists(bypass_dir):
        print(f"Error: Bypass directory not found: {bypass_dir}")
        return None

    png_files = sorted([f for f in os.listdir(bypass_dir) if f.endswith('.png')])
    if not png_files:
        print(f"Error: No PNG files found in {bypass_dir}")
        return None

    print("\n" + "="*70)
    print("SELECT BYPASS IMAGE")
    print(f"Directory: {bypass_dir}")
    print("="*70 + "\n")

    for i, f in enumerate(png_files, 1):
        base = os.path.splitext(f)[0]
        has_depth = os.path.exists(os.path.join(bypass_dir, f'{base}.npy'))
        has_intr = os.path.exists(os.path.join(bypass_dir, f'{base}_intrinsics.npy'))
        status = "[OK]" if (has_depth and has_intr) else "[MISSING depth/intrinsics]"
        print(f"  [{i}] {f}  {status}")

    print(f"\n  [0] Cancel")
    print("="*70)

    while True:
        try:
            choice = int(input("\nSelect image number: "))
            if choice == 0:
                return None
            if 1 <= choice <= len(png_files):
                selected = os.path.join(bypass_dir, png_files[choice - 1])
                print(f"\nSelected: {selected}")
                return selected
            print(f"Invalid choice. Enter 1-{len(png_files)} or 0 to cancel.")
        except ValueError:
            print("Please enter a number.")


def load_intrinsics(intr_path):
    """Normalize supported intrinsics .npy formats into a 3x3 K matrix and depth scale."""
    try:
        intr_raw = np.load(intr_path, allow_pickle=True)
    except Exception as e:
        raise ValueError(f"Failed to load intrinsics: {e}")
    
    intr = None
    depth_scale = 1.0
    
    if intr_raw.dtype == object:
        intr_obj = intr_raw.item()
        if isinstance(intr_obj, dict):
            # Dict format saved by RealSense capture: fx/fy/ppx/ppy/depth_scale.
            if {"fx", "fy", "ppx", "ppy"}.issubset(intr_obj.keys()):
                fx = float(intr_obj["fx"])
                fy = float(intr_obj["fy"])
                cx = float(intr_obj["ppx"])
                cy = float(intr_obj["ppy"])
                intr = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
                depth_scale = float(intr_obj.get("depth_scale", 1.0))
            elif "K" in intr_obj:
                intr = np.array(intr_obj["K"])
            elif "intrinsics" in intr_obj:
                intr = np.array(intr_obj["intrinsics"])
            else:
                raise ValueError(f"Unsupported intrinsics dict keys: {list(intr_obj.keys())}")
        else:
            intr = np.array(intr_obj)
    else:
        intr = intr_raw
    
    if intr.shape != (3, 3):
        raise ValueError(f"Unexpected intrinsics shape {intr.shape}; expected (3, 3)")
    
    return intr, depth_scale
