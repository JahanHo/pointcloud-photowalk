"""Generate the original CC0 colored point cloud used in the example."""

from pathlib import Path
import sys

import numpy as np


rng = np.random.default_rng(1217)
parts = []


def surface(axis, value, bounds, color, grain=None):
    axes = [i for i in range(3) if i != axis]
    dimensions = [high - low for low, high in bounds]
    nu, nv = [max(2, round(size / .022)) for size in dimensions]
    uv = np.stack(np.meshgrid(np.linspace(*bounds[0], nu), np.linspace(*bounds[1], nv)), axis=-1).reshape(-1, 2)
    uv += rng.uniform(-.008, .008, uv.shape)
    xyz = np.full((len(uv), 3), value, dtype=np.float32)
    xyz[:, axes] = uv
    shade = .89 + .11 * np.sin(.66 * xyz[:, 0] + .43 * xyz[:, 1])
    if grain == "oak":
        shade *= .92 + .10 * np.sin(xyz[:, 0] * 35 + np.sin(xyz[:, 1] * 8)) ** 2
        shade *= np.where((xyz[:, 0] + 20) % .19 < .012, .67, 1)
    elif grain == "rug":
        stripe = np.minimum((uv[:, 0] - bounds[0][0]) % .22, (uv[:, 1] - bounds[1][0]) % .22)
        shade *= np.where(stripe < .016, .73, 1)
    rgb = np.clip(np.asarray(color) * shade[:, None] + rng.normal(0, 2.4, (len(uv), 1)), 0, 255)
    parts.append((xyz, rgb.astype(np.uint8)))


def box(low, high, rgb):
    for axis in range(3):
        bounds = [(low[i], high[i]) for i in range(3) if i != axis]
        for j, value in enumerate((low[axis], high[axis])):
            factor = (.81, .96) if axis != 2 else (.72, 1.0)
            surface(axis, value, bounds, tuple(channel * factor[j] for channel in rgb))


def plant(x, y, z):
    box((x - .18, y - .18, z), (x + .18, y + .18, z + .28), (160, 109, 83))
    for _ in range(30):
        theta, height = rng.uniform(0, 2 * np.pi), rng.uniform(.24, .64)
        extension = np.array([np.cos(theta), np.sin(theta), rng.uniform(.1, .4)])
        tangent = np.array([-np.sin(theta), np.cos(theta), 0.])
        u, v = rng.uniform(0, 1, 95), rng.uniform(-1, 1, 95)
        xyz = np.array([x, y, z + height]) + .34 * u[:, None] * extension
        xyz += (.065 * np.sin(np.pi * u) * v)[:, None] * tangent
        xyz[:, 2] += .05 * np.sin(np.pi * u)
        rgb = np.tile(rng.uniform([45, 98, 43], [105, 149, 74]).astype(np.uint8), (len(xyz), 1))
        parts.append((xyz.astype(np.float32), rgb))


warm = (226, 218, 192)
surface(2, 0., [(-2.8, 2.0), (0, 7.8)], (176, 132, 91), "oak")
surface(0, -2.8, [(0, 7.8), (0, 2.85)], warm)
surface(0, 2.0, [(0, 7.8), (0, 2.85)], (219, 227, 217))
surface(1, 0., [(-2.8, 2.0), (0, 2.85)], warm)
surface(1, 7.8, [(-2.8, 2.0), (0, 2.85)], (181, 196, 160))
for x0, x1, z0 in [(-2.8, -.9, 0), (.55, 2., 0), (-.9, .55, 2.22)]:
    box((x0, 4.05, z0), (x1, 4.22, 2.85), (229, 218, 190))
for x0, x1, z0, z1 in [(-.95, -.87, 0., 2.26), (.52, .60, 0., 2.26), (-.95, .60, 2.18, 2.27)]:
    box((x0, 4.0, z0), (x1, 4.26, z1), (127, 95, 62))

surface(2, .017, [(-2.35, -.25), (1.15, 3.38)], (183, 93, 64), "rug")
box((-2.35, 2.65, .40), (-.85, 3.32, .49), (153, 107, 70))
for x in (-2.27, -.99):
    for y in (2.72, 3.22):
        box((x, y, .02), (x + .055, y + .055, .4), (117, 83, 55))
for x in (-2.24, -1.84, -1.44):
    box((x, 2.91, .491), (x + .29, 3.19, .53), (122, 151, 131))

box((.94, .9, .22), (1.92, 2.02, .48), (85, 119, 109))
box((1.74, .9, .42), (1.92, 2.02, 1.05), (88, 129, 111))
for y in (.89, 1.87):
    box((.93, y, .44), (1.92, y + .16, .71), (94, 126, 113))
plant(.98, 3.52, 0)

surface(2, .018, [(-1.35, 1.2), (5.25, 7.44)], (136, 146, 106), "rug")
box((-.72, 6.38, .30), (.39, 7.17, .53), (163, 109, 72))
box((-.72, 7.04, .44), (.39, 7.20, 1.16), (179, 117, 76))
for x in (-.78, .32):
    box((x, 6.37, .49), (x + .16, 7.20, .72), (148, 95, 68))
box((.94, 6.32, .39), (1.55, 6.91, .45), (167, 130, 85))
box((1.19, 6.54, 0), (1.25, 6.60, .40), (97, 76, 49))
plant(1.24, 6.60, .45)
box((-2.63, 6.18, .0), (-2.48, 7.58, 1.96), (110, 86, 62))
for z in (.17, .67, 1.15, 1.64):
    box((-2.60, 6.18, z), (-2.24, 7.58, z + .055), (162, 126, 85))
    for y in np.arange(6.27, 7.40, .105):
        color = tuple(rng.uniform([90, 93, 62], [165, 153, 126]))
        box((-2.50, y, z + .06), (-2.28, y + .073, z + rng.uniform(.22,.41)), color)

box((-.95, 7.72, 1.48), (.84, 7.77, 2.53), (114, 91, 70))
surface(1, 7.718, [(-.87, .76), (1.55, 2.46)], (171, 206, 215))
for x in (-.10, -.04):
    surface(1, 7.705, [(x, x + .023), (1.55, 2.46)], (141, 120, 93))
surface(1, 7.704, [(-.87, .76), (1.90, 1.95)], (141, 120, 93))

xyz = np.concatenate([x for x, _ in parts])
rgb = np.concatenate([c for _, c in parts])
output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("reading_rooms.ply")
record = np.empty(len(xyz), dtype=[(k, "<f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")])
for key, column in zip(record.dtype.names, [*xyz.T, *rgb.T]):
    record[key] = column
header = [
    "ply", "format binary_little_endian 1.0", "comment Original Photo Walk example released under CC0 1.0",
    f"element vertex {len(record)}", "property float x", "property float y", "property float z",
    "property uchar red", "property uchar green", "property uchar blue", "end_header", "",
]
with output.open("wb") as file:
    file.write("\n".join(header).encode("ascii"))
    record.tofile(file)
print(f"{output.name}: {len(record):,} points")
