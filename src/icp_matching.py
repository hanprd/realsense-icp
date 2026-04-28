"""
ICP registration, coordinate transforms, and ICP visualization utilities.

This module handles point cloud registration and applies registration results to
path data in Tool/Target coordinate systems. icp_main.py composes these helpers
to run the full pipeline.
"""

import copy
import os

import numpy as np
import open3d as o3d
import pandas as pd


def euler_to_rotation_matrix(psi, theta, phi):
    """Convert ZYX Euler angles (psi, theta, phi) to a rotation matrix."""
    Rz = np.array([
        [np.cos(psi), -np.sin(psi), 0],
        [np.sin(psi), np.cos(psi), 0],
        [0, 0, 1]
    ])
    Ry = np.array([
        [np.cos(theta), 0, np.sin(theta)],
        [0, 1, 0],
        [-np.sin(theta), 0, np.cos(theta)]
    ])
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(phi), -np.sin(phi)],
        [0, np.sin(phi), np.cos(phi)]
    ])
    return Rz @ Ry @ Rx


def rotation_matrix_to_euler(R):
    """
    Convert rotation matrix to Euler angles (ZYX)

    Args:
        R: 3x3 rotation matrix

    Returns:
        psi, theta, phi: Euler angles in radians
    """
    # Check for gimbal lock
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)

    singular = sy < 1e-6

    if not singular:
        psi = np.arctan2(R[1, 0], R[0, 0])
        theta = np.arctan2(-R[2, 0], sy)
        phi = np.arctan2(R[2, 1], R[2, 2])
    else:
        psi = np.arctan2(-R[1, 2], R[1, 1])
        theta = np.arctan2(-R[2, 0], sy)
        phi = 0

    return psi, theta, phi


def apply_transform(points, s):
    """Apply a [tx, ty, tz, psi, theta, phi] pose to a point set."""
    t = s[:3]
    R = euler_to_rotation_matrix(s[3], s[4], s[5])
    return (points @ R.T) + t


def tool_to_target_coords(points_tool, target_offset, flip_z=False):
    """
    Convert points from Tool coordinate system to Target coordinate system

    Args:
        points_tool: Points in Tool coordinate system (Nx3)
        target_offset: Target origin position in Tool coordinate system [x, y, z]
        flip_z: If True, flip z-axis direction (Target z = -Tool z)

    Returns:
        Points in Target coordinate system
    """
    # Subtract the Target origin in Tool coordinates, then optionally flip z.
    points_target = points_tool - target_offset
    if flip_z:
        points_target[:, 2] = -points_target[:, 2]
    return points_target


def target_to_tool_coords(points_target, target_offset, flip_z=False):
    """
    Convert points from Target coordinate system to Tool coordinate system

    Args:
        points_target: Points in Target coordinate system (Nx3)
        target_offset: Target origin position in Tool coordinate system [x, y, z]
        flip_z: If True, flip z-axis direction (Tool z = -Target z)

    Returns:
        Points in Tool coordinate system
    """
    # Inverse of tool_to_target_coords. Copy on flip so the input array is preserved.
    if flip_z:
        points_target = points_target.copy()
        points_target[:, 2] = -points_target[:, 2]
    return points_target + target_offset


def load_reference_model(model_path):
    """
    Load reference CAD model from various formats

    Args:
        model_path: Path to the model file (.ply, .obj, .stl, .usdc, etc.)

    Returns:
        Open3D geometry object (TriangleMesh or PointCloud)
    """
    if not os.path.exists(model_path):
        print(f"Warning: Reference model not found: {model_path}")
        return None

    ext = os.path.splitext(model_path)[1].lower()

    try:
        if ext == '.usdc' or ext == '.usd':
            # Try to convert USD to mesh using pxr library
            try:
                from pxr import Usd, UsdGeom

                stage = Usd.Stage.Open(model_path)
                meshes = []

                for prim in stage.Traverse():
                    if prim.IsA(UsdGeom.Mesh):
                        mesh_geom = UsdGeom.Mesh(prim)
                        points = mesh_geom.GetPointsAttr().Get()
                        face_vertex_counts = mesh_geom.GetFaceVertexCountsAttr().Get()
                        face_vertex_indices = mesh_geom.GetFaceVertexIndicesAttr().Get()

                        # Convert to numpy arrays
                        vertices = np.array(points)

                        # Convert face indices to triangles
                        faces = []
                        idx = 0
                        for count in face_vertex_counts:
                            if count == 3:
                                faces.append([face_vertex_indices[idx],
                                            face_vertex_indices[idx+1],
                                            face_vertex_indices[idx+2]])
                            elif count == 4:  # Quad to triangles
                                faces.append([face_vertex_indices[idx],
                                            face_vertex_indices[idx+1],
                                            face_vertex_indices[idx+2]])
                                faces.append([face_vertex_indices[idx],
                                            face_vertex_indices[idx+2],
                                            face_vertex_indices[idx+3]])
                            idx += count

                        faces = np.array(faces)

                        # Create Open3D mesh
                        mesh = o3d.geometry.TriangleMesh()
                        mesh.vertices = o3d.utility.Vector3dVector(vertices)
                        mesh.triangles = o3d.utility.Vector3iVector(faces)
                        mesh.compute_vertex_normals()
                        meshes.append(mesh)

                if meshes:
                    # Combine all meshes
                    combined_mesh = meshes[0]
                    for mesh in meshes[1:]:
                        combined_mesh += mesh
                    return combined_mesh
                else:
                    print(f"Warning: No meshes found in USD file")
                    return None

            except ImportError:
                print("Warning: USD support requires 'pxr' library. Install with: pip install usd-core")
                print("Trying alternative file format...")
                # Try to find PLY version
                ply_path = model_path.replace('.usdc', '.ply').replace('.usd', '.ply')
                if os.path.exists(ply_path):
                    print(f"Using PLY file instead: {ply_path}")
                    return o3d.io.read_triangle_mesh(ply_path)
                return None

        elif ext in ['.ply', '.obj', '.stl', '.off', '.gltf', '.glb']:
            # Open3D supported formats
            mesh = o3d.io.read_triangle_mesh(model_path)
            if not mesh.has_triangles():
                # Try as point cloud
                pcd = o3d.io.read_point_cloud(model_path)
                if pcd.has_points():
                    return pcd
                else:
                    print(f"Warning: Failed to load model as mesh or point cloud")
                    return None
            mesh.compute_vertex_normals()
            return mesh
        else:
            print(f"Warning: Unsupported file format: {ext}")
            return None

    except Exception as e:
        print(f"Error loading reference model: {e}")
        return None


def create_path_spheres(path_points, radius=1.0, color=[1.0, 0.0, 0.0]):
    """
    Create spheres at path points for visualization

    Args:
        path_points: Nx3 array of point coordinates
        radius: Sphere radius
        color: RGB color [r, g, b]

    Returns:
        List of sphere meshes
    """
    spheres = []
    for point in path_points:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        sphere.translate(point)
        sphere.paint_uniform_color(color)
        sphere.compute_vertex_normals()
        spheres.append(sphere)
    return spheres


def visualize_path_transformation(transformed_df, displacement, rotation, target_offset,
                                  ref_model_path="data/ref/ref_cad.usdc",
                                  sphere_radius=2.0, flip_z=True):
    """
    Visualize the path transformation result

    Args:
        transformed_df: DataFrame with transformed path points
        displacement: Translation vector
        rotation: Rotation angles
        target_offset: Target coordinate system origin
        ref_model_path: Path to reference CAD model
        sphere_radius: Radius of spheres at path points
        flip_z: Whether z-axis is flipped
    """
    print("\n" + "="*70)
    print("PATH TRANSFORMATION VISUALIZATION")
    print("="*70)

    geometries = []

    # Load reference model
    print(f"Loading reference model: {ref_model_path}")
    ref_model = load_reference_model(ref_model_path)

    if ref_model is not None:
        # Apply the same coordinate rules as the path transform to inspect one scene.
        ref_position_tool = target_offset.copy()
        ref_position_target = tool_to_target_coords(ref_position_tool.reshape(1, -1), target_offset, flip_z=flip_z)[0]

        # Apply displacement and rotation
        transform_params = np.concatenate([displacement, rotation])
        ref_position_transformed_target = apply_transform(ref_position_target.reshape(1, -1), transform_params)[0]

        # Convert back to Tool coords
        ref_position_transformed_tool = target_to_tool_coords(ref_position_transformed_target.reshape(1, -1),
                                                               target_offset, flip_z=flip_z)[0]

        # Create rotation matrix and apply to model
        R = euler_to_rotation_matrix(rotation[0], rotation[1], rotation[2])

        # Handle z-axis flip for rotation
        if flip_z:
            # Create flip matrix
            flip_matrix = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1]])
            R = flip_matrix @ R @ flip_matrix

        # Transform the model
        ref_model_transformed = copy.deepcopy(ref_model)
        ref_model_transformed.rotate(R, center=(0, 0, 0))
        ref_model_transformed.translate(ref_position_transformed_tool)

        # Color the model
        if isinstance(ref_model_transformed, o3d.geometry.TriangleMesh):
            ref_model_transformed.paint_uniform_color([0.7, 0.7, 0.7])  # Gray
        else:
            ref_model_transformed.paint_uniform_color([0.7, 0.7, 0.7])

        geometries.append(ref_model_transformed)
        print(f"  Reference model positioned at: {ref_position_transformed_tool}")

    # Create spheres at transformed path points
    print(f"Creating spheres at {len(transformed_df)} path points...")
    path_points = transformed_df[['x_transformed', 'y_transformed', 'z_transformed']].values
    spheres = create_path_spheres(path_points, radius=sphere_radius, color=[1.0, 0.0, 0.0])
    geometries.extend(spheres)
    print(f"  Created {len(spheres)} red spheres (radius={sphere_radius})")

    # Add coordinate frame at origin
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=50.0, origin=[0, 0, 0])
    geometries.append(coord_frame)

    # Add coordinate frame at target offset
    target_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=30.0, origin=target_offset)
    geometries.append(target_frame)

    print("\nVisualization legend:")
    print("  - Gray model: Reference CAD model at transformed position")
    print("  - Red spheres: Transformed path points")
    print("  - Large frame (origin): Tool coordinate system origin")
    print("  - Small frame: Target coordinate system origin (before transformation)")
    print("\nClose the window to continue...")

    # Visualize
    o3d.visualization.draw_geometries(
        geometries,
        window_name="Path Transformation Visualization",
        width=1280,
        height=720,
        mesh_show_back_face=True
    )


def transform_path_points(csv_path, displacement, rotation, target_offset, flip_z=True):
    """
    Transform path points from CSV file using displacement and rotation

    Args:
        csv_path: Path to CSV file with columns [time, x, y, z, rx, ry, rz]
        displacement: Translation vector [tx, ty, tz]
        rotation: Rotation angles [psi, theta, phi] in radians
        target_offset: Target origin position in Tool coordinate system [x, y, z]
        flip_z: If True, Target z-axis is opposite to Tool z-axis (default: True)

    Returns:
        DataFrame with original and transformed coordinates in Tool coordinate system
    """
    # Load CSV
    df = pd.read_csv(csv_path)

    # Extract points in Tool coordinate system
    points_tool = df[['x', 'y', 'z']].values

    # Convert Tool -> Target (position)
    points_target = tool_to_target_coords(points_tool, target_offset, flip_z=flip_z)

    # Apply transformation in Target coordinate system (position)
    transform_params = np.concatenate([displacement, rotation])
    points_transformed_target = apply_transform(points_target, transform_params)

    # Convert Target -> Tool (position)
    points_transformed_tool = target_to_tool_coords(points_transformed_target, target_offset, flip_z=flip_z)

    # Positions are transformed Tool -> Target -> ICP transform -> Tool.
    # Rotations convert CSV rx/ry/rz to a ZYX matrix, then pre-multiply the ICP rotation.
    R_transform = euler_to_rotation_matrix(rotation[0], rotation[1], rotation[2])

    transformed_rotations = []
    for _, row in df.iterrows():
        rx_orig, ry_orig, rz_orig = row['rx'], row['ry'], row['rz']

        # Convert original rotation angles to rotation matrix
        R_original = euler_to_rotation_matrix(rz_orig, ry_orig, rx_orig)  # ZYX order

        # Apply transformation: R_final = R_transform @ R_original
        R_final = R_transform @ R_original

        # Convert back to Euler angles
        psi_new, theta_new, phi_new = rotation_matrix_to_euler(R_final)

        # Store as [rx, ry, rz] in ZYX convention
        transformed_rotations.append([phi_new, theta_new, psi_new])

    transformed_rotations = np.array(transformed_rotations)

    # Create result DataFrame
    result_df = df.copy()
    result_df['x_transformed'] = points_transformed_tool[:, 0]
    result_df['y_transformed'] = points_transformed_tool[:, 1]
    result_df['z_transformed'] = points_transformed_tool[:, 2]
    result_df['rx_transformed'] = transformed_rotations[:, 0]
    result_df['ry_transformed'] = transformed_rotations[:, 1]
    result_df['rz_transformed'] = transformed_rotations[:, 2]

    return result_df


def draw_geometries_no_light(geometries, window_name, width=1280, height=720):
    """Visualize geometries without lighting"""
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=width, height=height)
    for geom in geometries:
        vis.add_geometry(geom)
    render_opt = vis.get_render_option()
    render_opt.light_on = False
    vis.run()
    vis.destroy_window()


def compute_fpfh_features(pcd, voxel_size):
    """Compute FPFH descriptors for RANSAC global registration."""
    radius_normal = voxel_size * 2.0
    radius_feature = voxel_size * 5.0

    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))

    return fpfh


def run_global_registration(source, target, source_fpfh, target_fpfh, voxel_size):
    """Find the initial ICP transform with FPFH feature matching and RANSAC."""
    distance_threshold = voxel_size * 1.5

    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source, target, source_fpfh, target_fpfh,
        mutual_filter=True,
        max_correspondence_distance=distance_threshold,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999)
    )
    return result


def run_icp_registration(source, target, initial_transform, max_correspondence_distance):
    """Run point-to-plane ICP starting from the initial transform."""
    result = o3d.pipelines.registration.registration_icp(
        source, target,
        max_correspondence_distance,
        initial_transform,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200)
    )
    return result


def extract_transform_params(transformation_matrix):
    """
    Extract displacement and Euler angles from 4x4 transformation matrix

    Args:
        transformation_matrix: 4x4 homogeneous transformation matrix

    Returns:
        params: [tx, ty, tz, psi, theta, phi] array
    """
    R = transformation_matrix[:3, :3]
    t = transformation_matrix[:3, 3]
    psi, theta, phi = rotation_matrix_to_euler(R)
    return np.array([t[0], t[1], t[2], psi, theta, phi])


def shift_z_min_to_zero(pcd, name):
    """Set the minimum z of reference/target clouds to zero before registration."""
    points = np.asarray(pcd.points)
    if points.size == 0:
        print(f"{name} z-shift skipped (empty)")
        return
    z_min = points[:, 2].min()
    if np.isfinite(z_min):
        pcd.translate([0.0, 0.0, -z_min])
        print(f"{name} z-shifted by {-z_min:.4f} to set min Z = 0")


def print_representative_position(pcd, name):
    """Print the centroid and bounding-box center of a point cloud."""
    points = np.asarray(pcd.points)
    if points.size == 0:
        print(f"{name} representative position: (empty)")
        return
    centroid = points.mean(axis=0)
    bbox = pcd.get_axis_aligned_bounding_box()
    bbox_center = bbox.get_center()
    print(f"{name} representative position:")
    print(f"  Centroid: [{centroid[0]:.4f}, {centroid[1]:.4f}, {centroid[2]:.4f}]")
    print(f"  BBox center: [{bbox_center[0]:.4f}, {bbox_center[1]:.4f}, {bbox_center[2]:.4f}]")


def visualize_point_cloud(pcd, window_name="Point Cloud Viewer", color=None):
    """Visualize a single point cloud with a scale-aware coordinate frame."""
    print(f"\nVisualizing: {window_name}")
    print("Close the window to continue...")
    
    pcd_temp = copy.deepcopy(pcd)
    if color is not None:
        pcd_temp.paint_uniform_color(color)
    
    # Print point cloud statistics.
    points = np.asarray(pcd_temp.points)
    print(f"Number of points: {len(points)}")
    print(f"Bounding box:")
    print(f"  X: [{points[:, 0].min():.4f}, {points[:, 0].max():.4f}]")
    print(f"  Y: [{points[:, 1].min():.4f}, {points[:, 1].max():.4f}]")
    print(f"  Z: [{points[:, 2].min():.4f}, {points[:, 2].max():.4f}]")
    center = points.mean(axis=0)
    print(f"Center: [{center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f}]")
    
    # Add a coordinate frame sized relative to the point cloud extent.
    bbox = pcd_temp.get_axis_aligned_bounding_box()
    extent = np.linalg.norm(bbox.get_extent())
    axis_size = max(0.05, extent * 0.1)
    axis_origin = pcd_temp.get_center()
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size, origin=axis_origin)
    
    draw_geometries_no_light(
        [pcd_temp, axis],
        window_name=window_name,
        width=1280,
        height=720
    )
