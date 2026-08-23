"""SOT-3038 — clean-room **portable learning-side augmentation** distilled from the
competition's own *non-hack* public notebooks (role B/A, path A, cycle-9 D4).

Provenance (see ``docs/ai/sot-3038-portable-divmix-aug.md`` + ``experiment_ledger.jsonl``)
------------------------------------------------------------------------------------
The target notebook ``xiaoleilian/biohub-ct-mix-divaug`` publishes two *methods* —
**mixup** and **division augmentation** — for the biohub cell-tracking detector.
Those are general ML ideas (Zhang et al. 2017 *mixup*; "synthesise a division event"
is a domain data-augmentation), **not** replay-reconstruction, a giant fixed lookup,
or copied trace/replay bytes. Under the SOT-3038 / cycle-9 provenance gate they are
therefore **portable as a method** and re-implemented **clean-room** here (no notebook
bytes copied; only the published idea is adapted to this repo's masked-sparse
supervision). The ``*metric-hack*`` notebooks (kirneo / amanatar-improved / ravi123a)
are **excluded** as public-overfit and are NOT ported.

Design — augment ``(image, points)`` *before* target/weight rendering
---------------------------------------------------------------------
Both augmentations return an ``(image, points)`` pair in the SAME patch frame the
caller sampled. The caller then renders the detection target and masked-sparse loss
weights from the augmented **union of points** via the existing
:func:`biohub_tracking.learned_detect.gaussian_heatmap_target` /
:func:`~biohub_tracking.learned_detect.masked_sparse_loss_weights`. Supervision stays
byte-consistent with the un-augmented path: every synthetic cell contributes a
Gaussian peak and its own supervised field-of-view, so masked-sparse loss is never
taught a real cell as background.

Why these two levers, for THIS competition's wall
-------------------------------------------------
SOT-3036 isolated the true bottleneck as **density-regime generalization**, not
convergence: with only two lineages, the leave-one-LINEAGE-out fold that holds out
the *dense* 6bba lineage trains only on the *sparse* 44b6 lineage (103 GT points) and
then massively **over-detects** on dense 6bba (``adj_edge_jaccard -> 0.000``). Both
levers synthesise HIGHER-density training inputs from the sparse fold:

* **mixup** additively overlays two patches (union of their cells) → ~2× local density
  while dimming each blob (robustness to intensity), and
* **division augmentation** injects synthetic daughter cells next to real ones → local
  density bumps that also mimic the division configurations the metric's division term
  rewards.

Everything here is **pure numpy** (no torch): it runs in the torch-free CI env and is
unit-tested there. It is a training-only helper — nothing in the champion inference
path imports it, so the champion stays byte-for-byte unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "AugConfig",
    "mixup_pair",
    "division_augment",
]


@dataclass(frozen=True)
class AugConfig:
    """Opt-in augmentation schedule (all default-off-friendly via ``enabled``).

    Attributes
    ----------
    enabled:
        Master switch. When ``False`` the caller applies no augmentation and the run
        is byte-identical to the un-augmented baseline.
    mixup_prob:
        Per-training-sample probability of overlaying a second patch (mixup).
    mixup_alpha:
        Symmetric ``Beta(alpha, alpha)`` shape for the blend weight ``lam``. Larger
        ``alpha`` concentrates ``lam`` near 0.5 (both patches clearly visible → the
        density-diversity signal we want); ``alpha -> 0`` degenerates to no mixing.
    div_prob:
        Per-training-sample probability of applying division augmentation.
    div_fraction:
        Fraction of the patch's real cells that spawn a synthetic daughter (capped by
        ``div_max``).
    div_max:
        Hard cap on synthetic daughters added per patch (bounds the density bump).
    div_offset_zyx:
        Max daughter offset from its parent, in voxels (anisotropic; typically larger
        in y/x than z, matching the blob scale).
    div_copy_radius_zyx:
        Half-window (voxels) of the parent intensity blob copied to the daughter.
    """

    enabled: bool = False
    mixup_prob: float = 0.5
    mixup_alpha: float = 2.0
    div_prob: float = 0.5
    div_fraction: float = 0.3
    div_max: int = 12
    div_offset_zyx: tuple[float, float, float] = (2.0, 8.0, 8.0)
    div_copy_radius_zyx: tuple[int, int, int] = (2, 5, 5)


def _as_points(points_zyx) -> np.ndarray:
    return np.asarray(points_zyx, dtype=np.float64).reshape(-1, 3)


def mixup_pair(
    image_a: np.ndarray,
    points_a,
    image_b: np.ndarray,
    points_b,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Additive **mixup** of two same-shape patches with a *union* label set.

    ``mixed = lam * image_a + (1 - lam) * image_b`` (float32). Because both cell
    populations are physically present in the blended image, the returned point set is
    the **union** of both patches' points (in the shared patch frame) — the detector
    must find every cell, at the higher blended density. This is the mechanistically
    relevant adaptation of mixup to a detection/count target (a convex blend of the
    two *heatmaps* would instead teach half-height peaks and is not what we want).

    Parameters
    ----------
    image_a, image_b:
        ``(Z, Y, X)`` float arrays of identical shape (the sampler's fixed patch size).
    points_a, points_b:
        ``(N, 3)`` local ``(z, y, x)`` coordinates within each patch.
    lam:
        Blend weight in ``[0, 1]``.

    Returns
    -------
    (mixed_image, union_points)
    """
    a = np.asarray(image_a, dtype=np.float32)
    b = np.asarray(image_b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"mixup requires equal shapes, got {a.shape} vs {b.shape}")
    lam = float(np.clip(lam, 0.0, 1.0))
    mixed = (lam * a + (1.0 - lam) * b).astype(np.float32)
    pa, pb = _as_points(points_a), _as_points(points_b)
    union = np.vstack([pa, pb]) if (pa.size or pb.size) else pa.reshape(0, 3)
    return mixed, union


def _sample_lam(rng: np.random.Generator, alpha: float) -> float:
    if alpha <= 0:
        return 1.0
    return float(rng.beta(alpha, alpha))


def division_augment(
    image: np.ndarray,
    points_zyx,
    rng: np.random.Generator,
    *,
    fraction: float = 0.3,
    max_daughters: int = 12,
    offset_zyx: tuple[float, float, float] = (2.0, 8.0, 8.0),
    copy_radius_zyx: tuple[int, int, int] = (2, 5, 5),
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize **cell-division** events: for a random subset of real cells, spawn a
    nearby daughter by copying the parent's local intensity blob to an offset location
    and registering the daughter centroid.

    The copy is composited with an elementwise ``max`` (not a sum), so overlapping
    blobs never produce unphysical super-bright voxels. The daughter is a near-clone of
    its parent's appearance placed a short anisotropic offset away — a plausible just-
    divided pair that raises local density and division-like structure.

    Parameters
    ----------
    image:
        ``(Z, Y, X)`` float array (a standardized training patch). Not mutated in place.
    points_zyx:
        ``(N, 3)`` local ``(z, y, x)`` cell coordinates.
    rng:
        Seeded generator (keeps the A/B reproducible).
    fraction:
        Fraction of cells that spawn a daughter (``ceil`` of ``fraction * N``).
    max_daughters:
        Hard cap on synthetic daughters (bounds the density increase).
    offset_zyx:
        Max per-axis daughter offset in voxels.
    copy_radius_zyx:
        Half-window of the copied parent blob in voxels.

    Returns
    -------
    (augmented_image, augmented_points)
        ``augmented_points`` is the real points followed by the synthetic daughters.
    """
    img = np.array(image, dtype=np.float32, copy=True)
    pts = _as_points(points_zyx)
    n = len(pts)
    if n == 0 or max_daughters <= 0 or fraction <= 0:
        return img, pts

    Z, Y, X = img.shape
    rz, ry, rx = (int(r) for r in copy_radius_zyx)
    oz, oy, ox = (float(o) for o in offset_zyx)

    k = min(int(max_daughters), max(1, int(np.ceil(fraction * n))))
    parents = rng.choice(n, size=min(k, n), replace=False)

    daughters: list[tuple[float, float, float]] = []
    for pi in parents:
        pz, py, px = pts[pi]
        cz, cy, cx = int(round(pz)), int(round(py)), int(round(px))
        # source window around the parent (clipped to the patch)
        sz0, sz1 = max(0, cz - rz), min(Z, cz + rz + 1)
        sy0, sy1 = max(0, cy - ry), min(Y, cy + ry + 1)
        sx0, sx1 = max(0, cx - rx), min(X, cx + rx + 1)
        if sz0 >= sz1 or sy0 >= sy1 or sx0 >= sx1:
            continue
        blob = img[sz0:sz1, sy0:sy1, sx0:sx1]

        # daughter centroid: parent + a random signed offset within offset_zyx
        dz = pz + float(rng.uniform(-oz, oz))
        dy = py + float(rng.uniform(-oy, oy))
        dx = px + float(rng.uniform(-ox, ox))
        dcz, dcy, dcx = int(round(dz)), int(round(dy)), int(round(dx))
        if not (0 <= dcz < Z and 0 <= dcy < Y and 0 <= dcx < X):
            continue

        # paste the (same-sized) blob centered on the daughter, clipped to bounds, and
        # trimmed on the source side to match the (possibly clipped) destination.
        bz, by, bx = blob.shape
        # source offsets of the parent center within the blob window
        pcz, pcy, pcx = cz - sz0, cy - sy0, cx - sx0
        dz0, dz1 = dcz - pcz, dcz - pcz + bz
        dy0, dy1 = dcy - pcy, dcy - pcy + by
        dx0, dx1 = dcx - pcx, dcx - pcx + bx
        # clip destination to the image, tracking the matching source trims
        tz0, tz1 = max(0, dz0), min(Z, dz1)
        ty0, ty1 = max(0, dy0), min(Y, dy1)
        tx0, tx1 = max(0, dx0), min(X, dx1)
        if tz0 >= tz1 or ty0 >= ty1 or tx0 >= tx1:
            continue
        src = blob[tz0 - dz0:tz0 - dz0 + (tz1 - tz0),
                   ty0 - dy0:ty0 - dy0 + (ty1 - ty0),
                   tx0 - dx0:tx0 - dx0 + (tx1 - tx0)]
        dst = img[tz0:tz1, ty0:ty1, tx0:tx1]
        np.maximum(dst, src, out=dst)
        daughters.append((dz, dy, dx))

    if daughters:
        pts = np.vstack([pts, np.asarray(daughters, dtype=np.float64)])
    return img, pts
