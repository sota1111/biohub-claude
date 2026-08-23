"""PAC-MAP — proximity-adjusted centroid map detector with a **learned per-cell
adaptive-NMS radius** (SOT-3043, cycle 10).

Why this is a *distinct* mechanism (not another rejected detection axis)
-----------------------------------------------------------------------
The one wall the classical champion (leak-free CV micro_adj 0.6760) and every
learned-detector cycle keep hitting is the **operating-point / family-mix** wall:
a *single global* detection operating point cannot serve both the **sparse 44b6**
and the **dense 6bba** lineages at once (SOT-3036 proved this is density-regime
COVERAGE of the legal train data — hold out ALL 6bba, train only on sparse 44b6,
and the detector over-detects on dense → adj→0.0). SOT-3037 then proved a
*post-hoc* GT-free covariate cannot route between operating points either
("observability wall").

PAC-MAP attacks the wall **inside the detector's output representation** rather
than post-hoc:

* **Proximity-adjusted heatmap target.** Instead of a fixed-σ Gaussian per cell,
  each cell's peak *width* is scaled by its distance to the nearest neighbouring
  cell (`nearest_neighbor_distances_um`). Isolated cells → wide peaks; densely
  packed cells → *sharp, separable* peaks. So the detector is taught, from image
  content, that a crowded neighbourhood needs tighter localisation — the exact
  sparse/dense conflict, encoded per cell instead of as one global σ.

* **Learned adaptive-NMS radius.** A second output channel regresses a per-voxel
  **suppression radius** (µm), supervised only inside the annotated field of view.
  At inference each candidate carries its *own* predicted radius, and
  :func:`adaptive_nms` suppresses lower-confidence candidates within that radius —
  a **per-cell** suppression scale, not the fixed global NMS window every prior
  axis used. A dense cell predicts a small radius (keep close neighbours), an
  isolated cell a large one (kill duplicate ringing), from one set of weights.

Clean-room: method ported from the PAC-MAP idea in the biorxiv preprint
(2024.07.18.602066); **no notebook bytes and no borrowed weights** — the 3D U-Net
is randomly initialised and trained only on biohub-provided GT
(``experiments/sot3043/train_pacmap.py``). Contract matches
:class:`biohub_tracking.learned_detect.LearnedDetector` (``detect_centroids`` /
``detect_series``) so it is a **detection-only swap**: the champion classical
motion-model linker is held byte-fixed and only the per-voxel detector changes,
isolating the detection lever (same split-out method as SOT-3012/3038).

The pure-numpy target/NMS builders are torch-free so they unit-test in the
classical CI env; torch is imported lazily (only when a detector/arch is built).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from biohub_tracking.learned_detect import annotation_supervision_mask

# --- defaults (voxel/µm conventions match the classical detector & SOT-2993) ---
BASE_SIGMA_ZYX: tuple[float, float, float] = (1.0, 3.0, 3.0)   # heatmap half-width (voxels)
RADIUS_ZYX: tuple[float, float, float] = (4.0, 12.0, 12.0)     # supervised FOV ellipsoid (voxels)
FG_WEIGHT: float = 50.0
# proximity → heatmap-σ scaling (dimensionless multiplier on BASE_SIGMA_ZYX)
NN_REF_UM: float = 10.0        # NN distance that maps to σ-scale 1.0
SIGMA_SCALE_LO: float = 0.5    # dense cells: never sharper than half base σ
SIGMA_SCALE_HI: float = 2.0    # isolated cells: never wider than 2× base σ
# proximity → adaptive-NMS suppression radius (µm)
NMS_ALPHA: float = 0.5         # suppress within half the NN distance
NMS_R_MIN_UM: float = 2.0
NMS_R_MAX_UM: float = 12.0
R_NORM_UM: float = 10.0        # radius-channel target normaliser (keeps MSE ~ unit scale)


# ---------------------------------------------------------------------------
# Pure-numpy proximity geometry + targets (torch-free, unit-testable)
# ---------------------------------------------------------------------------
def nearest_neighbor_distances_um(
    points_zyx,
    scale: tuple[float, float, float],
) -> np.ndarray:
    """Per-point distance (µm) to the nearest *other* point in the same frame.

    ``points_zyx`` are voxel coordinates; ``scale`` is the ``(z, y, x)`` µm/voxel
    spacing (anisotropic). A lone point (or empty set) yields ``NN_REF_UM`` for
    that point so downstream scaling degenerates to the base σ (no crash).
    """
    pts = np.asarray(points_zyx, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.full(1, NN_REF_UM, dtype=np.float64)
    phys = pts * np.asarray(scale, dtype=np.float64)[None, :]
    tree = cKDTree(phys)
    # k=2: nearest is self (dist 0); take the 2nd.
    dist, _ = tree.query(phys, k=2)
    return dist[:, 1].astype(np.float64)


def _proximity_sigma_scales(nn_um: np.ndarray) -> np.ndarray:
    """Map per-point NN distance (µm) to a σ multiplier in [LO, HI]."""
    if nn_um.size == 0:
        return nn_um
    scale = nn_um / float(NN_REF_UM)
    return np.clip(scale, SIGMA_SCALE_LO, SIGMA_SCALE_HI)


def proximity_radius_um(nn_um: np.ndarray) -> np.ndarray:
    """Map per-point NN distance (µm) to the learned suppression radius target (µm)."""
    if nn_um.size == 0:
        return nn_um
    return np.clip(NMS_ALPHA * nn_um, NMS_R_MIN_UM, NMS_R_MAX_UM)


def proximity_adjusted_heatmap_target(
    shape: tuple[int, int, int],
    points_zyx,
    scale: tuple[float, float, float],
    base_sigma_zyx: tuple[float, float, float] = BASE_SIGMA_ZYX,
    nn_um: np.ndarray | None = None,
) -> np.ndarray:
    """Sum-of-Gaussians heatmap (peak 1.0) whose **per-cell width scales with the
    nearest-neighbour distance** — the PAC-MAP proximity-adjusted target.

    Dense cells (small NN) render sharp, separable peaks; isolated cells render
    wide peaks. Returns a ``(Z, Y, X)`` float32 array; empty points → all zeros.
    ``nn_um`` (per-point NN distance, µm) may be supplied precomputed on the FULL
    frame so patch-border cells get their true neighbour distance; otherwise it is
    computed from ``points_zyx`` alone.
    """
    target = np.zeros(tuple(int(s) for s in shape), dtype=np.float32)
    pts = np.asarray(points_zyx, dtype=np.float64).reshape(-1, 3)
    if pts.size == 0:
        return target
    nn = nearest_neighbor_distances_um(pts, scale) if nn_um is None else np.asarray(nn_um, dtype=np.float64).reshape(-1)
    scales = _proximity_sigma_scales(nn)
    bsz, bsy, bsx = (float(s) for s in base_sigma_zyx)
    Z, Y, X = target.shape
    for (pz, py, px), s in zip(pts, scales):
        sz, sy, sx = bsz * s, bsy * s, bsx * s
        rz, ry, rx = int(3 * sz) + 1, int(3 * sy) + 1, int(3 * sx) + 1
        cz, cy, cx = int(round(pz)), int(round(py)), int(round(px))
        z0, z1 = max(0, cz - rz), min(Z, cz + rz + 1)
        y0, y1 = max(0, cy - ry), min(Y, cy + ry + 1)
        x0, x1 = max(0, cx - rx), min(X, cx + rx + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue
        zz, yy, xx = np.ogrid[z0:z1, y0:y1, x0:x1]
        g = np.exp(
            -(((zz - pz) ** 2) / (2 * sz**2)
              + ((yy - py) ** 2) / (2 * sy**2)
              + ((xx - px) ** 2) / (2 * sx**2))
        ).astype(np.float32)
        block = target[z0:z1, y0:y1, x0:x1]
        np.maximum(block, g, out=block)
    return target


def proximity_radius_target(
    shape: tuple[int, int, int],
    points_zyx,
    scale: tuple[float, float, float],
    radius_zyx: tuple[float, float, float] = RADIUS_ZYX,
    nn_um: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-voxel **suppression-radius** target (µm) + its supervision mask.

    Inside each cell's supervised-FOV ellipsoid the target is that cell's
    proximity radius (`proximity_radius_um`); where ellipsoids overlap the *nearest*
    (smallest-radius) value wins so a crowded voxel is taught the tighter radius.
    The returned mask is ``True`` wherever any cell supervises (radius loss is
    computed there only). Empty points → zero map + all-False mask. ``nn_um`` may
    be supplied precomputed on the full frame (see
    :func:`proximity_adjusted_heatmap_target`).
    """
    shp = tuple(int(s) for s in shape)
    radius_map = np.zeros(shp, dtype=np.float32)
    filled = np.zeros(shp, dtype=bool)
    pts = np.asarray(points_zyx, dtype=np.float64).reshape(-1, 3)
    if pts.size == 0:
        return radius_map, filled
    nn = nearest_neighbor_distances_um(pts, scale) if nn_um is None else np.asarray(nn_um, dtype=np.float64).reshape(-1)
    radii = proximity_radius_um(nn)
    rz, ry, rx = (float(r) for r in radius_zyx)
    Z, Y, X = shp
    for (pz, py, px), r_um in zip(pts, radii):
        z0, z1 = max(0, int(np.floor(pz - rz))), min(Z, int(np.ceil(pz + rz)) + 1)
        y0, y1 = max(0, int(np.floor(py - ry))), min(Y, int(np.ceil(py + ry)) + 1)
        x0, x1 = max(0, int(np.floor(px - rx))), min(X, int(np.ceil(px + rx)) + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue
        zz, yy, xx = np.ogrid[z0:z1, y0:y1, x0:x1]
        ellip = ((zz - pz) / rz) ** 2 + ((yy - py) / ry) ** 2 + ((xx - px) / rx) ** 2
        sub = ellip <= 1.0
        block = radius_map[z0:z1, y0:y1, x0:x1]
        fblock = filled[z0:z1, y0:y1, x0:x1]
        # nearest wins: overwrite only where unset OR the new (this-cell) radius is
        # smaller than what is already there.
        take = sub & (~fblock | (np.float32(r_um) < block))
        block[take] = np.float32(r_um)
        fblock |= sub
    return radius_map, filled


def pacmap_loss_weights(
    shape: tuple[int, int, int],
    points_zyx,
    scale: tuple[float, float, float],
    *,
    base_sigma_zyx: tuple[float, float, float] = BASE_SIGMA_ZYX,
    radius_zyx: tuple[float, float, float] = RADIUS_ZYX,
    fg_weight: float = FG_WEIGHT,
    pos_core: float = 0.5,
    nn_um: np.ndarray | None = None,
) -> np.ndarray:
    """Per-voxel loss weights for the **heatmap** channel (masked sparse
    supervision, SOT-2993 discipline): 0 outside the annotation FOV; inside,
    ``fg_weight`` at proximity-adjusted blob cores else ``1.0``.
    """
    target = proximity_adjusted_heatmap_target(shape, points_zyx, scale, base_sigma_zyx, nn_um=nn_um)
    mask = annotation_supervision_mask(shape, points_zyx, radius_zyx)
    w = np.where(target >= float(pos_core), np.float32(fg_weight), np.float32(1.0))
    w = np.where(mask, w, np.float32(0.0))
    return w.astype(np.float32)


def adaptive_nms(
    coords_zyx: np.ndarray,
    confidences: np.ndarray,
    radii_um: np.ndarray,
    scale: tuple[float, float, float],
) -> np.ndarray:
    """Greedy **per-cell adaptive** non-max suppression.

    Candidates are visited in descending confidence; an accepted candidate
    suppresses every lower-confidence candidate within **its own predicted
    radius** (µm, anisotropic physical distance). This is the learned per-cell
    NMS: the suppression scale comes from ``radii_um`` (the model), not a fixed
    global window. Returns the kept coordinates ``(M, 3)`` ordered brightest-first.
    """
    coords = np.asarray(coords_zyx, dtype=np.float64).reshape(-1, 3)
    if coords.shape[0] == 0:
        return coords
    conf = np.asarray(confidences, dtype=np.float64).reshape(-1)
    radii = np.asarray(radii_um, dtype=np.float64).reshape(-1)
    phys = coords * np.asarray(scale, dtype=np.float64)[None, :]
    tree = cKDTree(phys)
    order = np.argsort(conf)[::-1]
    accepted = np.zeros(coords.shape[0], dtype=bool)
    suppressed = np.zeros(coords.shape[0], dtype=bool)
    kept: list[int] = []
    for i in order:
        if suppressed[i]:
            continue
        accepted[i] = True
        kept.append(int(i))
        neigh = tree.query_ball_point(phys[i], float(radii[i]))
        for j in neigh:
            if j != i and not accepted[j]:
                suppressed[j] = True
    return coords[np.asarray(kept, dtype=np.int64)]


# ---------------------------------------------------------------------------
# Torch: 2-channel PAC-MAP 3D U-Net (heatmap logit + radius regression)
# ---------------------------------------------------------------------------
def build_pacmap_arch(base: int = 16):
    """Instantiate the PAC-MAP 3D U-Net (lazy torch import).

    Same anisotropic encoder-decoder body as the SOT-2848 ``TemporalUNet3D`` port
    but a **2-channel head**: channel 0 = per-voxel centroid logit (sigmoid at
    inference), channel 1 = per-voxel suppression radius, normalised by
    ``R_NORM_UM`` (softplus at inference to keep it positive). Randomly
    initialised — no borrowed weights.
    """
    import torch
    from torch import nn

    class PacMapUNet3D(nn.Module):
        def __init__(self, base: int = 16):
            super().__init__()

            def cbr(ci: int, co: int) -> "nn.Module":
                return nn.Sequential(
                    nn.Conv3d(ci, co, 3, padding=1),
                    nn.InstanceNorm3d(co, affine=True),
                    nn.ReLU(inplace=True),
                    nn.Conv3d(co, co, 3, padding=1),
                    nn.InstanceNorm3d(co, affine=True),
                    nn.ReLU(inplace=True),
                )

            self.enc1 = cbr(1, base)
            self.enc2 = cbr(base, base * 2)
            self.enc3 = cbr(base * 2, base * 4)
            self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
            self.bottleneck = cbr(base * 4, base * 8)
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Conv3d(base * 8, base, 1),
                nn.ReLU(inplace=True),
                nn.Conv3d(base, base * 8, 1),
                nn.Sigmoid(),
            )
            self.up3 = nn.ConvTranspose3d(base * 8, base * 4, 2, stride=2)
            self.dec3 = cbr(base * 8, base * 4)
            self.up2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2)
            self.dec2 = cbr(base * 4, base * 2)
            self.up1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2)
            self.dec1 = cbr(base * 2, base)
            self.head = nn.Conv3d(base, 2, 1)  # [logit, radius/R_NORM]

        def forward(self, x):  # (B,1,Z,Y,X) -> (B,2,Z,Y,X)
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            b = self.bottleneck(self.pool(e3))
            b = b * self.se(b)
            d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.head(d1)

    return PacMapUNet3D(base=base)


def _resolve_device(device: str):
    import torch

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass(frozen=True)
class PacMapDetectorConfig:
    """Config for the PAC-MAP detector at inference."""

    base: int = 16
    threshold: float = 0.5
    peak_nms_size_zyx: tuple[int, int, int] = (1, 3, 3)  # local-max footprint floor
    device: str = "auto"
    r_min_um: float = NMS_R_MIN_UM
    r_max_um: float = NMS_R_MAX_UM


class PacMapDetector:
    """Torch PAC-MAP detector matching the classical/learned detector contract.

    ``detect_centroids(volume)`` → ``(N, 3)`` ``(z, y, x)`` voxel coords ordered by
    descending confidence; ``detect_series(zarr, max_t)`` → ``{t: (N, 3)}`` — so it
    is a drop-in for :func:`biohub_tracking.detect.detect_volume_series` and the
    champion linker/scorer are untouched (detection-only swap).
    """

    def __init__(self, config: PacMapDetectorConfig, scale: tuple[float, float, float]):
        self.config = config
        self.scale = tuple(float(s) for s in scale)
        self._model = None
        self._device = None

    def load(self, weights_path: Path | str | None = None) -> "PacMapDetector":
        import torch

        self._device = _resolve_device(self.config.device)
        model = build_pacmap_arch(self.config.base)
        if weights_path is not None:
            try:
                state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
            except Exception:  # noqa: BLE001 - rich checkpoints carry non-tensor meta
                state = torch.load(str(weights_path), map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state)
        model.eval()
        model.to(self._device)
        self._model = model
        return self

    def _forward(self, volume: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One ``(Z,Y,X)`` volume → (heatmap [0,1], radius_map µm)."""
        import torch
        import torch.nn.functional as F

        if self._model is None:
            raise RuntimeError("PacMapDetector.load() must be called before detection")
        vol = np.asarray(volume, dtype=np.float32)
        mean = float(vol.mean())
        std = float(vol.std()) or 1.0
        norm = (vol - mean) / std
        tensor = torch.from_numpy(norm)[None, None].to(self._device)
        with torch.no_grad():
            out = self._model(tensor)
            heat = torch.sigmoid(out[:, 0])
            radius = F.softplus(out[:, 1]) * float(R_NORM_UM)
        return (heat[0].detach().cpu().numpy().astype(np.float32),
                radius[0].detach().cpu().numpy().astype(np.float32))

    def detect_centroids(self, volume: np.ndarray) -> np.ndarray:
        heat, radius_map = self._forward(volume)
        footprint = np.ones([2 * s + 1 for s in self.config.peak_nms_size_zyx], dtype=bool)
        local_max = ndi.maximum_filter(heat, footprint=footprint)
        peak_mask = (heat == local_max) & (heat > self.config.threshold)
        coords = np.argwhere(peak_mask).astype(np.float64)
        if coords.size == 0:
            return coords.reshape(0, 3)
        conf = heat[peak_mask]
        radii = radius_map[peak_mask].astype(np.float64)
        radii = np.clip(radii, self.config.r_min_um, self.config.r_max_um)
        return adaptive_nms(coords, conf, radii, self.scale)

    def detect_series(self, zarr_array, max_t: int | None = None) -> dict[int, np.ndarray]:
        n_t = zarr_array.shape[0] if max_t is None else min(max_t, zarr_array.shape[0])
        return {t: self.detect_centroids(zarr_array[t]) for t in range(n_t)}
