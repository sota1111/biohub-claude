"""SOT-3043 — PAC-MAP proximity-adjusted detector unit tests.

The acceptance-critical, torch-free properties of the PAC-MAP detector:

1. **Proximity-adjusted heatmap** — a densely packed cell renders a *sharper*
   (narrower) peak than an isolated cell, so adjacent dense peaks stay separable
   (the density-mix mechanism, encoded per cell instead of one global σ).
2. **Learned adaptive-NMS radius target** — the per-voxel suppression radius is
   smaller for dense cells than isolated cells, and is masked to the annotated FOV.
3. **Adaptive NMS** — an accepted (higher-confidence) cell suppresses lower-
   confidence candidates within *its own* predicted radius, keeps ones beyond it,
   and never drops the highest-confidence candidate.

These run in the torch-free CI env; the torch arch/detector smoke is skipped when
torch is unavailable.
"""

from __future__ import annotations

import numpy as np
import pytest

from biohub_tracking.pacmap_detect import (
    NMS_R_MAX_UM,
    NMS_R_MIN_UM,
    adaptive_nms,
    nearest_neighbor_distances_um,
    proximity_adjusted_heatmap_target,
    proximity_radius_target,
    proximity_radius_um,
)

SCALE = (1.625, 0.40625, 0.40625)  # µm/voxel (z, y, x), same as the competition data


def _peak_mass(target, center, half=(2, 6, 6)):
    """Sum of target within a fixed box around a peak — a proxy for peak width."""
    cz, cy, cx = center
    hz, hy, hx = half
    return float(
        target[cz - hz:cz + hz + 1, cy - hy:cy + hy + 1, cx - hx:cx + hx + 1].sum()
    )


def test_nn_distances_um_anisotropic():
    # two points 4 voxels apart in X → 4 * 0.40625 µm; isolated fallback for a lone point
    pts = np.array([[10, 30, 30], [10, 30, 34]], dtype=np.float64)
    nn = nearest_neighbor_distances_um(pts, SCALE)
    assert nn[0] == pytest.approx(4 * 0.40625, rel=1e-6)
    assert nn[1] == pytest.approx(4 * 0.40625, rel=1e-6)
    lone = nearest_neighbor_distances_um(np.array([[5, 5, 5]], dtype=np.float64), SCALE)
    assert lone.shape == (1,)
    assert lone[0] > 0  # NN_REF_UM fallback, no crash


def test_dense_peak_is_sharper_than_isolated_peak():
    Z, Y, X = 20, 80, 80
    # dense pair (close together) vs an isolated cell far away
    dense = np.array([[10, 20, 20], [10, 20, 26]], dtype=np.float64)  # 6 vox apart in X
    isolated = np.array([[10, 60, 60]], dtype=np.float64)
    t_dense = proximity_adjusted_heatmap_target((Z, Y, X), dense, SCALE)
    t_iso = proximity_adjusted_heatmap_target((Z, Y, X), isolated, SCALE)
    # both peak ~1.0 at centre
    assert t_dense[10, 20, 20] == pytest.approx(1.0, abs=1e-3)
    assert t_iso[10, 60, 60] == pytest.approx(1.0, abs=1e-3)
    # the isolated cell spreads more mass (wider peak) than a dense one
    assert _peak_mass(t_iso, (10, 60, 60)) > _peak_mass(t_dense, (10, 20, 20))


def test_radius_target_dense_smaller_and_masked():
    Z, Y, X = 20, 80, 80
    dense = np.array([[10, 20, 20], [10, 20, 26]], dtype=np.float64)
    isolated = np.array([[10, 60, 60]], dtype=np.float64)
    r_dense, m_dense = proximity_radius_target((Z, Y, X), dense, SCALE)
    r_iso, m_iso = proximity_radius_target((Z, Y, X), isolated, SCALE)
    # supervised only inside the FOV mask; radius is 0 (and mask False) far away
    assert m_dense[10, 20, 20]
    assert not m_dense[0, 0, 0]
    assert r_dense[0, 0, 0] == 0.0
    # dense cell predicts a tighter suppression radius than an isolated one
    assert 0 < r_dense[10, 20, 20] < r_iso[10, 60, 60]
    # radii are clamped to [MIN, MAX]
    assert NMS_R_MIN_UM <= r_iso[10, 60, 60] <= NMS_R_MAX_UM


def test_proximity_radius_um_clamps():
    nn = np.array([0.1, 8.0, 100.0])
    r = proximity_radius_um(nn)
    assert r[0] == pytest.approx(NMS_R_MIN_UM)
    assert r[2] == pytest.approx(NMS_R_MAX_UM)
    assert NMS_R_MIN_UM < r[1] < NMS_R_MAX_UM


def test_adaptive_nms_per_cell_radius():
    # A: high conf, big radius (10µm) → suppresses B 3µm away; keeps C 20µm away.
    coords = np.array([
        [10, 30, 30],   # A
        [10, 30, 38],   # B: 8 vox * 0.40625 ≈ 3.25 µm from A
        [10, 90, 90],   # C: far
    ], dtype=np.float64)
    conf = np.array([0.9, 0.8, 0.7])
    radii = np.array([10.0, 10.0, 10.0])
    kept = adaptive_nms(coords, conf, radii, SCALE)
    assert len(kept) == 2  # A kept, B suppressed, C kept
    assert any(np.allclose(k, coords[0]) for k in kept)
    assert any(np.allclose(k, coords[2]) for k in kept)
    assert not any(np.allclose(k, coords[1]) for k in kept)
    # highest-confidence candidate is first (brightest-first contract)
    assert np.allclose(kept[0], coords[0])


def test_adaptive_nms_small_radius_keeps_neighbours():
    coords = np.array([[10, 30, 30], [10, 30, 38]], dtype=np.float64)
    conf = np.array([0.9, 0.8])
    radii = np.array([NMS_R_MIN_UM, NMS_R_MIN_UM])  # 2µm < 3.25µm gap → keep both
    kept = adaptive_nms(coords, conf, radii, SCALE)
    assert len(kept) == 2


def test_empty_inputs():
    empty = np.zeros((0, 3), dtype=np.float64)
    assert nearest_neighbor_distances_um(empty, SCALE).shape == (0,)
    t = proximity_adjusted_heatmap_target((4, 8, 8), empty, SCALE)
    assert t.shape == (4, 8, 8) and t.sum() == 0.0
    r, m = proximity_radius_target((4, 8, 8), empty, SCALE)
    assert r.sum() == 0.0 and not m.any()
    assert adaptive_nms(empty, np.zeros(0), np.zeros(0), SCALE).shape == (0, 3)


def test_torch_arch_two_channel_and_detector_contract():
    torch = pytest.importorskip("torch")
    from biohub_tracking.pacmap_detect import (
        PacMapDetector,
        PacMapDetectorConfig,
        build_pacmap_arch,
    )

    model = build_pacmap_arch(base=4)
    x = torch.zeros(1, 1, 16, 32, 32)
    y = model(x)
    assert y.shape == (1, 2, 16, 32, 32)  # heatmap + radius channels

    det = PacMapDetector(
        PacMapDetectorConfig(base=4, threshold=0.0, device="cpu"), scale=SCALE
    ).load()
    vol = np.zeros((3, 8, 24, 24), dtype=np.float32)
    for (z, y_, x_) in ((4, 6, 6), (4, 18, 18)):
        vol[:, z, y_, x_] = 1000.0
    series = det.detect_series(vol)
    assert set(series) == {0, 1, 2}
    for arr in series.values():
        assert arr.ndim == 2 and arr.shape[1] == 3
