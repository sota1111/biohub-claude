"""SOT-3039 — tests for the CTC external-GT loader / provenance layer.

These tests are **data-independent**: they never require the multi-GB CTC bytes,
``tifffile`` or ``scipy`` beyond what the repo already installs, so they run in CI.
They pin the contract the training harness relies on (FamilyCache-compatible view),
the licensed provenance record, and the fetch-only graceful-degradation path.
"""

from __future__ import annotations

import numpy as np
import pytest

from biohub_tracking.external_gt import (
    CTC_DATASETS,
    CTCFamilyCache,
    discover_ctc_families,
    label_centroids,
    provenance_record,
)

tifffile = pytest.importorskip("tifffile")


def test_label_centroids_basic():
    lab = np.zeros((6, 12, 12), dtype=np.uint16)
    lab[1:3, 2:4, 2:4] = 5           # centroid ~ (1.5, 2.5, 2.5)
    lab[4:6, 8:10, 9:11] = 9         # centroid ~ (4.5, 8.5, 9.5)
    c = label_centroids(lab, min_voxels=1)
    assert c.shape == (2, 3)
    c = c[np.argsort(c[:, 0])]
    assert np.allclose(c[0], [1.5, 2.5, 2.5], atol=1e-6)
    assert np.allclose(c[1], [4.5, 8.5, 9.5], atol=1e-6)


def test_label_centroids_min_voxels_filters_tiny():
    lab = np.zeros((4, 4, 4), dtype=np.uint16)
    lab[0, 0, 0] = 1                 # 1 voxel — filtered when min_voxels=2
    lab[1:3, 1:3, 1:3] = 2           # 8 voxels — kept
    assert label_centroids(lab, min_voxels=2).shape == (1, 3)
    assert label_centroids(lab, min_voxels=1).shape == (2, 3)


def test_label_centroids_empty():
    assert label_centroids(np.zeros((3, 3, 3), np.uint16)).shape == (0, 3)


def test_provenance_record_fetch_only_and_promotion_blocked():
    # CTC "Conditions of use" (NOT CC BY): condition 5 forbids cloning =>
    # not offline-bundleable; condition 3 => non-CTC use needs organizer permission.
    rec = provenance_record("Fluo-N3DH-CE", present=True)
    assert "CC BY" not in rec["license"]
    assert rec["source_url"].endswith("Fluo-N3DH-CE.zip")
    assert rec["offline_bundleable"] is False       # condition 5 → cannot bundle
    assert rec["redistributable"] is False
    assert rec["non_ctc_use_requires_permission"] is True
    assert rec["promotion_blocked"] is True         # condition 3
    assert rec["status"].startswith("fetch-only")   # bytes never bundled/committed
    assert rec["downloaded_locally"] is True        # local research fetch is orthogonal
    assert rec["citation"]


def test_all_datasets_are_not_bundleable():
    for name, meta in CTC_DATASETS.items():
        assert "CC BY" not in meta["license"]       # corrected: CTC custom terms
        assert meta["url"].startswith("http")
        assert meta["redistributable"] is False     # condition 5 (no cloning)


def test_discover_absent_root_is_fetch_only():
    assert discover_ctc_families(None) == []
    assert discover_ctc_families("/no/such/ctc/root") == []


def _write_synthetic_ctc(tmp_path, n_frames=5, size=(8, 24, 24)):
    """Build a tiny synthetic Fluo-N3DH-CE-shaped dataset (seq 01 + 01_GT/TRA)."""
    base = tmp_path / "Fluo-N3DH-CE"
    seq, tra = base / "01", base / "01_GT" / "TRA"
    seq.mkdir(parents=True)
    tra.mkdir(parents=True)
    Z, Y, X = size
    for t in range(n_frames):
        vol = (np.random.default_rng(t).random(size).astype(np.float32) * 100).astype(np.uint16)
        lab = np.zeros(size, dtype=np.uint16)
        # density grows with t (sparse -> dense), mirroring an embryo timeline
        for k in range(1, t + 2):
            z, y, x = 2 + (k % (Z - 4)), 3 * k % (Y - 4), 2 * k % (X - 4)
            lab[z:z + 2, y:y + 2, x:x + 2] = k
        tifffile.imwrite(seq / f"t{t:03d}.tif", vol)
        tifffile.imwrite(tra / f"man_track{t:03d}.tif", lab)
    return base


def test_ctc_family_cache_is_familycache_compatible(tmp_path):
    base = _write_synthetic_ctc(tmp_path, n_frames=5)
    fams = discover_ctc_families(base, max_frames=None, preload=True, min_voxels=1)
    assert len(fams) == 1
    fam = fams[0]
    # FamilyCache duck-type surface the train harness consumes
    assert fam.name == "CTC:Fluo-N3DH-CE:01"
    assert fam.n_labels > 0
    assert set(fam.train_frames) == set(fam.gt)
    assert fam.val_frames == []                    # aux: no val split by default
    t = fam.train_frames[0]
    f = fam.frame(t)
    assert f.dtype == np.float32 and f.ndim == 3
    assert abs(float(f.mean())) < 1e-3             # z-scored to biohub intensity regime
    assert fam.gt[t].shape[1] == 3
    # density profile is monotone-ish increasing (sparse -> dense span present)
    prof = fam.density_profile()
    assert max(prof) > min(prof)


def test_ctc_max_frames_subsamples(tmp_path):
    base = _write_synthetic_ctc(tmp_path, n_frames=10)
    fam = discover_ctc_families(base, max_frames=4, preload=False, min_voxels=1)[0]
    assert len(fam.gt) <= 4


def test_provenance_record_with_families(tmp_path):
    base = _write_synthetic_ctc(tmp_path, n_frames=4)
    fams = discover_ctc_families(base, max_frames=None, preload=False, min_voxels=1)
    rec = provenance_record("Fluo-N3DH-CE", present=True, families=fams)
    assert rec["status"].startswith("fetch-only")   # never bundleable (condition 5)
    assert rec["downloaded_locally"] is True
    assert rec["sequences"][0]["n_frames"] == 4
    assert rec["sequences"][0]["density_min_max"][0] <= rec["sequences"][0]["density_min_max"][1]
