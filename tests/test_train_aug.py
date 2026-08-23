"""SOT-3038 — unit tests for the clean-room portable augmentation module
(``biohub_tracking.train_aug``). Pure numpy; runs in the torch-free CI env."""

from __future__ import annotations

import numpy as np
import pytest

from biohub_tracking.train_aug import AugConfig, division_augment, mixup_pair


def test_augconfig_defaults_off():
    cfg = AugConfig()
    assert cfg.enabled is False


def test_mixup_blend_and_union_points():
    a = np.ones((4, 8, 8), dtype=np.float32)
    b = np.zeros((4, 8, 8), dtype=np.float32)
    pa = np.array([[1.0, 2.0, 3.0]])
    pb = np.array([[2.0, 4.0, 5.0], [3.0, 1.0, 1.0]])
    mixed, pts = mixup_pair(a, pa, b, pb, lam=0.25)
    # 0.25*1 + 0.75*0 = 0.25 everywhere
    assert np.allclose(mixed, 0.25)
    assert mixed.dtype == np.float32
    # union of both point sets, in the shared patch frame
    assert pts.shape == (3, 3)


def test_mixup_lam_clipped_and_symmetric_endpoints():
    a = np.full((2, 4, 4), 2.0, dtype=np.float32)
    b = np.full((2, 4, 4), 6.0, dtype=np.float32)
    # lam=1 -> pure a ; lam=0 -> pure b (clipping also covers out-of-range)
    m1, _ = mixup_pair(a, [], b, [], lam=1.5)
    m0, _ = mixup_pair(a, [], b, [], lam=-0.5)
    assert np.allclose(m1, 2.0)
    assert np.allclose(m0, 6.0)


def test_mixup_shape_mismatch_raises():
    with pytest.raises(ValueError):
        mixup_pair(np.zeros((2, 2, 2)), [], np.zeros((2, 3, 3)), [], lam=0.5)


def test_mixup_empty_points_ok():
    a = np.zeros((2, 2, 2), dtype=np.float32)
    mixed, pts = mixup_pair(a, [], a, [], lam=0.5)
    assert pts.shape == (0, 3)
    assert mixed.shape == (2, 2, 2)


def test_division_augment_adds_bounded_daughters():
    rng = np.random.default_rng(0)
    img = np.zeros((8, 32, 32), dtype=np.float32)
    # a few bright real cells
    pts = np.array([[4.0, 8.0, 8.0], [4.0, 16.0, 16.0], [4.0, 24.0, 24.0]])
    for pz, py, px in pts:
        img[int(pz), int(py), int(px)] = 5.0
    aug_img, aug_pts = division_augment(
        img, pts, rng, fraction=1.0, max_daughters=2, offset_zyx=(1.0, 4.0, 4.0)
    )
    # at most max_daughters new points appended after the originals
    assert len(aug_pts) <= len(pts) + 2
    assert len(aug_pts) >= len(pts)
    assert np.array_equal(aug_pts[: len(pts)], pts)
    # image gained intensity somewhere (a daughter blob was pasted)
    assert aug_img.sum() >= img.sum()
    # compositing is max, not sum: never exceeds the source blob peak
    assert aug_img.max() <= img.max() + 1e-6


def test_division_augment_empty_or_disabled_noop():
    rng = np.random.default_rng(1)
    img = np.zeros((4, 8, 8), dtype=np.float32)
    out_img, out_pts = division_augment(img, np.zeros((0, 3)), rng)
    assert out_pts.shape == (0, 3)
    assert np.array_equal(out_img, img)
    # max_daughters=0 is a no-op even with real points
    pts = np.array([[2.0, 4.0, 4.0]])
    _, out_pts2 = division_augment(img, pts, rng, max_daughters=0)
    assert np.array_equal(out_pts2, pts)


def test_division_augment_deterministic_given_seed():
    img = np.zeros((6, 16, 16), dtype=np.float32)
    pts = np.array([[3.0, 8.0, 8.0], [3.0, 4.0, 4.0]])
    for pz, py, px in pts:
        img[int(pz), int(py), int(px)] = 3.0
    i1, p1 = division_augment(img, pts, np.random.default_rng(7), fraction=1.0)
    i2, p2 = division_augment(img, pts, np.random.default_rng(7), fraction=1.0)
    assert np.array_equal(p1, p2)
    assert np.array_equal(i1, i2)


def test_division_augment_edge_parent_no_crash():
    rng = np.random.default_rng(2)
    img = np.zeros((4, 8, 8), dtype=np.float32)
    # parent at the very corner exercises source/destination clipping
    pts = np.array([[0.0, 0.0, 0.0], [3.0, 7.0, 7.0]])
    img[0, 0, 0] = 4.0
    img[3, 7, 7] = 4.0
    out_img, out_pts = division_augment(
        img, pts, rng, fraction=1.0, max_daughters=4, offset_zyx=(1.0, 3.0, 3.0)
    )
    assert out_img.shape == img.shape
    assert len(out_pts) >= len(pts)
