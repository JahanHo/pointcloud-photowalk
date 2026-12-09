"""Project the visible points into the exact marked camera frame."""

import json
import struct
import zlib

import numpy as np


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_png(path, pixels):
    height, width, channels = pixels.shape

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2 if channels == 3 else 0, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in pixels)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows, 3)) + chunk(b"IEND", b""))


def project(points, colors, shot):
    """Use a small point footprint with a nearest-depth test at each output pixel."""
    width, height = shot["width"], shot["height"]
    pose = np.asarray(shot["camera_to_world"], dtype=np.float32)
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    in_depth = (camera[:, 2] >= shot["near"]) & (camera[:, 2] <= shot["far"])
    camera, colors = camera[in_depth], colors[in_depth]
    k = np.asarray(shot["K"], dtype=np.float32)
    projected = (camera @ k.T)[:, :2] / camera[:, 2:3]
    in_frame = ((projected >= 0) & (projected < [width, height])).all(axis=1)
    x, y = projected[in_frame].astype(np.int32).T
    depths, colors = camera[in_frame, 2], colors[in_frame]
    if not len(x):
        raise ValueError("No points are visible in this camera frame.")

    indices = y * width + x
    order = np.lexsort((depths, indices))
    unique, first = np.unique(indices[order], return_index=True)
    winner = order[first]
    z_centers = np.full(width * height, np.inf, dtype=np.float32)
    rgb_centers = np.zeros((width * height, 3), dtype=np.uint8)
    z_centers[unique] = depths[winner]
    rgb_centers[unique] = colors[winner]
    z_centers = z_centers.reshape(height, width)
    rgb_centers = rgb_centers.reshape(height, width, 3)

    z = z_centers.copy()
    rgb = rgb_centers.copy()
    offsets = [
        (dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)
        if 0 < dy * dy + dx * dx <= 5
    ]
    for dy, dx in offsets:
        source_y = slice(max(0, -dy), min(height, height - dy))
        source_x = slice(max(0, -dx), min(width, width - dx))
        target_y = slice(max(0, dy), min(height, height + dy))
        target_x = slice(max(0, dx), min(width, width + dx))
        source = z_centers[source_y, source_x]
        target = z[target_y, target_x]
        closer = source < target
        target[closer] = source[closer]
        rgb[target_y, target_x][closer] = rgb_centers[source_y, source_x][closer]

    valid = np.isfinite(z)
    rgb[~valid] = (27, 30, 35)
    near, far = np.percentile(z[valid], [2, 98])
    depth = np.zeros_like(z, dtype=np.uint8)
    depth[valid] = 16 + np.rint(239 * (1 - np.clip((z[valid] - near) / max(far - near, 1e-5), 0, 1))).astype(np.uint8)
    z[~valid] = 0
    return rgb, depth, z, {
        "in_frame_points": int(len(x)),
        "observed_pixels": int(valid.sum()),
        "depth_preview_range": [float(near), float(far)],
    }


def save_capture(folder, points, colors, shot):
    rgb, depth, z, stats = project(points, colors, shot)
    save_png(folder / "point-preview.png", rgb)
    save_png(folder / "depth-preview.png", depth[:, :, None])
    np.save(folder / "depth.npy", z)
    save_json(folder / "capture.json", {**shot, **stats})
