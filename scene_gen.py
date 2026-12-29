"""
Synthetic LiDAR point-cloud scene generator.

Generates procedural point clouds for three object classes (car, pedestrian,
cyclist), approximating each class's characteristic shape/point density using
parametric primitives, to serve as a clean benchmark corpus for the fault
injection study. Using procedural data (rather than downloading KITTI/nuScenes)
keeps this reproducible offline and removes licensing/download friction.

Each object is a set of 3D points centered at origin, with class-consistent
dimensions and point density loosely modeled on real LiDAR return statistics.
"""
import numpy as np

RNG = np.random.default_rng(42)

CLASS_SPECS = {
    "car":        dict(dims=(4.2, 1.9, 1.6), n_points=(300, 600)),
    "pedestrian": dict(dims=(0.6, 0.6, 1.7), n_points=(40, 100)),
    "cyclist":    dict(dims=(1.8, 0.6, 1.6), n_points=(80, 180)),
}
CLASSES = list(CLASS_SPECS.keys())


def _sample_box_surface(dims, n_points, rng):
    """Sample points on the surface of a box (LiDAR returns come from surfaces)."""
    l, w, h = dims
    pts = []
    faces = ["x+", "x-", "y+", "y-", "z+", "z-"]
    per_face = max(1, n_points // len(faces))
    for f in faces:
        u = rng.uniform(-0.5, 0.5, per_face)
        v = rng.uniform(-0.5, 0.5, per_face)
        if f[0] == "x":
            x = np.full(per_face, 0.5 * l * (1 if f[1] == "+" else -1))
            y, z = u * w, v * h
        elif f[0] == "y":
            y = np.full(per_face, 0.5 * w * (1 if f[1] == "+" else -1))
            x, z = u * l, v * h
        else:
            z = np.full(per_face, 0.5 * h * (1 if f[1] == "+" else -1))
            x, y = u * l, v * w
        pts.append(np.stack([x, y, z], axis=1))
    return np.concatenate(pts, axis=0)


def generate_object(cls, rng=None):
    rng = rng or RNG
    spec = CLASS_SPECS[cls]
    n = rng.integers(*spec["n_points"])
    pts = _sample_box_surface(spec["dims"], n, rng)
    # small shape jitter per-instance for intra-class variance
    pts += rng.normal(0, 0.02, pts.shape)
    # LiDAR range-noise (real sensors have ~1-3cm range noise)
    pts += rng.normal(0, 0.015, pts.shape)
    return pts.astype(np.float32)


def generate_dataset(n_per_class=200, rng=None):
    rng = rng or RNG
    X, y = [], []
    for ci, cls in enumerate(CLASSES):
        for _ in range(n_per_class):
            X.append(generate_object(cls, rng))
            y.append(ci)
    return X, np.array(y, dtype=np.int64)


if __name__ == "__main__":
    X, y = generate_dataset(20)
    print(f"Generated {len(X)} objects across {len(CLASSES)} classes")
    print(f"Example shapes: {[x.shape for x in X[:3]]}")
