"""Validation for authorized ScanNet SensReader exports."""
from pathlib import Path

from .cli_progress import progress_iter

def validate_scene(scene: Path, *, progress=None) -> dict[str, int]:
    import cv2
    import numpy as np

    if scene.is_symlink():
        raise ValueError(f"unsafe ScanNet scene directory: {scene}")
    for kind in ("color", "depth", "pose", "intrinsic"):
        directory = scene / kind
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"missing or unsafe ScanNet {kind}/ in {scene}")

    def frame_ids(directory: Path, suffix: str) -> set[str]:
        result = set()
        for path in directory.iterdir():
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"unexpected or unsafe ScanNet export entry: {path}")
            if path.suffix == suffix:
                result.add(path.stem)
        return result

    colors = frame_ids(scene / "color", ".jpg")
    depths = frame_ids(scene / "depth", ".png")
    poses = frame_ids(scene / "pose", ".txt")
    if not colors or colors != depths or colors != poses:
        raise ValueError(f"ScanNet color, depth, and pose frame IDs differ in {scene}")
    if colors != {str(index) for index in range(len(colors))}:
        raise ValueError(f"ScanNet frame IDs must be consecutive from zero in {scene}")
    color_sizes = set()
    valid_poses = invalid_poses = 0
    for frame in progress_iter(sorted(colors), progress, f"Validating ScanNet frames in {scene.name}", len(colors)):
        color_path, depth_path = scene / "color" / f"{frame}.jpg", scene / "depth" / f"{frame}.png"
        color = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        pose = np.loadtxt(scene / "pose" / f"{frame}.txt", dtype=np.float64)
        if (color is None or color.dtype != np.uint8 or color.ndim != 3 or
                depth is None or depth.dtype != np.uint16 or depth.shape != (480, 640) or
                pose.shape != (4, 4)):
            raise ValueError(f"invalid ScanNet image, raw depth or pose at frame {frame}")
        color_sizes.add(tuple(map(int, color.shape[:2])))
        if np.isneginf(pose).all():
            invalid_poses += 1  # official SensReader sentinel for tracking loss
        elif (np.isfinite(pose).all() and
              np.allclose(pose[3], [0, 0, 0, 1], rtol=0, atol=1e-8) and
              np.linalg.det(pose[:3, :3]) > 0):
            valid_poses += 1
        else:
            raise ValueError(f"invalid ScanNet camera pose at frame {frame}")
    if len(color_sizes) != 1:
        raise ValueError(f"ScanNet color frame dimensions differ in {scene}")
    matrices = {}
    for name in ("intrinsic_color.txt", "extrinsic_color.txt", "intrinsic_depth.txt", "extrinsic_depth.txt"):
        matrix_path = scene / "intrinsic" / name
        if matrix_path.is_symlink() or not matrix_path.is_file():
            raise ValueError(f"missing or unsafe ScanNet calibration matrix {matrix_path}")
        matrix = np.loadtxt(matrix_path, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"invalid ScanNet calibration matrix {matrix_path}")
        matrices[name] = matrix
    for name in ("intrinsic_color.txt", "intrinsic_depth.txt"):
        matrix = matrices[name]
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            raise ValueError(f"invalid ScanNet focal lengths in {scene / 'intrinsic' / name}")
    if not np.allclose(np.linalg.inv(matrices["extrinsic_color.txt"]) @
                       matrices["extrinsic_depth.txt"], np.eye(4), rtol=0, atol=1e-8):
        raise ValueError(f"ScanNet color and depth extrinsics differ in {scene}")
    return {"frames": len(colors), "valid_poses": valid_poses, "invalid_poses": invalid_poses}
