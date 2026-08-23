"""SOT-3039 — external ground-truth distillation for detector training (path A / D3).

The cycle-9 D1 result (SOT-3036) is decisive: an own-trained, borrowed-weight-free
detector's leak-free ceiling is bounded not by *convergence* (worth only ~+0.05) but
by the **density-regime coverage of the legal training data**. With biohub's two
lineages (sparse ``44b6`` / dense ``6bba``), a leave-one-LINEAGE-out detector never
sees the held-out density regime and collapses (the sparse→dense fold links to
``adj=0``). D3 relaxes exactly that constraint by adding density diversity through a
**legally-licensed external GT**: the Cell Tracking Challenge (CTC) annotated 3D
embryo datasets.

This module is the loader + biohub-zarr-regime alignment layer. It is intentionally
**dependency-lazy and data-optional**: importing it never requires ``tifffile`` /
``scipy`` nor the multi-GB CTC bytes (so ``biohub_tracking`` still imports and the
Kaggle exec-compat gate still passes with no CTC data present). If the data is
absent, :func:`discover_ctc_families` returns ``[]`` (fetch-only mode) and callers
fall back to biohub-only training.

Provenance / license (verified against the primary source, 2026-08-23)
----------------------------------------------------------------------
The Cell Tracking Challenge datasets are **NOT** CC BY licensed. Their custom
"Conditions of use of the images" (https://celltrackingchallenge.net/datasets/)
govern reuse, and the two conditions that bind this project are:

* **Condition 3** — "Any public non-CTC-related, scientific use of our datasets
  requires explicit permission from the challenge organizers." Training a detector
  on CTC ground truth to prepare a submission for a *different* (Kaggle biohub)
  competition is a public non-CTC-related scientific use, so it **requires explicit
  CTC-organizer permission, which this project does not hold.**
* **Condition 5** — "Cloning of our datasets or their parts, including reference
  annotations, is strictly forbidden." Bundling CTC bytes/annotations into an
  offline Kaggle notebook dataset is cloning, so it is **forbidden.**

Consequences recorded per-dataset in :data:`CTC_DATASETS`:
``redistributable = False`` (condition 5) and therefore ``offline_bundleable =
False`` — this axis is **fetch-only**, and the ship/promotion path is
**provenance-blocked** for this competition absent CTC-organizer permission
(condition 3). No CTC bytes are ever committed. An earlier draft of this module
mislabelled the license "CC BY 4.0"; that claim was false and has been corrected
against the primary source. (Attribution/citation is still required — condition 1.)

Regime alignment (preprocessing distillation)
--------------------------------------------
* **Intensity**: per-frame z-score (``(v-mean)/std``) — byte-identical to biohub's
  ``_standardize`` in ``experiments/sot30xx/train_lineage.py`` — so the external
  frames enter the network on the same intensity scale as biohub zarr frames.
* **Coordinates**: CTC ``man_track`` label volumes are in ``(Z, Y, X)`` voxel space,
  matching biohub GT points (which the training harness consumes as voxel indices).
* **Supervision spec**: biohub's Gaussian-target ``sigma``/``radius`` (in voxels) is
  imposed on the external patches by the caller, i.e. the biohub target spec is the
  distillation target. Per-dataset voxel spacing is recorded in :data:`CTC_DATASETS`
  so an anisotropy-aware resample can be added later if the screen warrants it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --- provenance / license (static, verifiable against the primary source) ------
# CTC data is governed by its custom "Conditions of use of the images", NOT CC BY.
# Condition 3: non-CTC-related scientific use needs explicit organizer permission.
# Condition 5: cloning of the datasets/annotations is strictly forbidden.
# => not redistributable, not offline-bundleable; fetch-only + promotion-blocked.
CTC_HOME = "http://celltrackingchallenge.net/"
CTC_LICENSE = "CTC Conditions of use (custom terms; not a Creative-Commons license) — non-CTC-related use needs organizer permission, cloning forbidden"
CTC_LICENSE_URL = "https://celltrackingchallenge.net/datasets/"  # "Conditions of use of the images"
CTC_CITATION = (
    "Ulman V. et al., 'An objective comparison of cell-tracking algorithms', "
    "Nature Methods 14:1141-1152, 2017; Maska M. et al., 'The Cell Tracking "
    "Challenge: 10 years of objective benchmarking', Nature Methods 20:1010-1020, 2023."
)

CTC_DATASETS: dict[str, dict] = {
    "Fluo-N3DH-CE": {
        "organism": "C. elegans developing embryo (nuclei)",
        "url": "http://data.celltrackingchallenge.net/training-datasets/Fluo-N3DH-CE.zip",
        "license": CTC_LICENSE,
        "license_url": CTC_LICENSE_URL,
        "citation": CTC_CITATION,
        "redistributable": False,         # condition 5 (no cloning) → cannot bundle offline
        "annotation": "TRA gold truth (full lineage markers) — dense point GT per frame",
        "voxel_spacing_um_zyx": (1.0, 0.09, 0.09),
        "note": "closest regime match to biohub (developing embryo, sparse→dense over time)",
    },
    "Fluo-N3DL-DRO": {
        "organism": "Drosophila melanogaster embryo (nuclei)",
        "url": "http://data.celltrackingchallenge.net/training-datasets/Fluo-N3DL-DRO.zip",
        "license": CTC_LICENSE,
        "license_url": CTC_LICENSE_URL,
        "citation": CTC_CITATION,
        "redistributable": False,
        "annotation": "TRA gold truth is SPARSE (subset of nuclei) — partial point GT",
        "voxel_spacing_um_zyx": (2.03, 0.406, 0.406),
        "note": "6.2GB; sparse annotation → aux only, not a dense-density substitute",
    },
    "Fluo-N3DL-TRIF": {
        "organism": "Tribolium castaneum embryo (nuclei)",
        "url": "http://data.celltrackingchallenge.net/training-datasets/Fluo-N3DL-TRIF.zip",
        "license": CTC_LICENSE,
        "license_url": CTC_LICENSE_URL,
        "citation": CTC_CITATION,
        "redistributable": False,
        "annotation": "TRA gold truth is SPARSE",
        "voxel_spacing_um_zyx": (2.03, 0.38, 0.38),
        "note": "343GB — impractical to fetch/bundle; recorded for completeness only",
    },
}

_TIF_RE = re.compile(r"t(\d+)\.tif$")
_MAN_RE = re.compile(r"man_track(\d+)\.tif$")


def label_centroids(label_vol: np.ndarray, min_voxels: int = 1) -> np.ndarray:
    """Centroids ``(z, y, x)`` (voxel coords) of every nonzero label in a CTC
    ``man_track`` volume. One row per tracked cell present in this frame.

    Uses :mod:`scipy.ndimage` when available (imported lazily), else a pure-numpy
    fallback so the function has no hard scipy dependency.
    """
    lab = np.asarray(label_vol)
    ids = np.unique(lab)
    ids = ids[ids != 0]
    if ids.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    try:
        from scipy import ndimage as ndi  # lazy

        coms = ndi.center_of_mass(np.ones(lab.shape, dtype=np.uint8), lab, list(ids))
        counts = ndi.sum(np.ones(lab.shape, dtype=np.uint8), lab, list(ids))
        out = [c for c, n in zip(coms, np.atleast_1d(counts)) if n >= min_voxels]
        return np.asarray(out, dtype=np.float64) if out else np.empty((0, 3), np.float64)
    except Exception:
        out = []
        for i in ids:
            zyx = np.argwhere(lab == i)
            if zyx.shape[0] >= min_voxels:
                out.append(zyx.mean(axis=0))
        return np.asarray(out, dtype=np.float64) if out else np.empty((0, 3), np.float64)


def _standardize(vol: np.ndarray) -> np.ndarray:
    """Per-frame z-score — identical to the biohub train harness ``_standardize``."""
    v = np.asarray(vol, dtype=np.float32)
    mean = float(v.mean())
    std = float(v.std()) or 1.0
    return (v - mean) / std


def _read_tif(path: Path) -> np.ndarray:
    import tifffile  # lazy

    return np.asarray(tifffile.imread(str(path)))


@dataclass
class CTCFamilyCache:
    """FamilyCache-compatible view over one CTC sequence (e.g. ``Fluo-N3DH-CE/01``).

    Duck-compatible with the biohub train harness ``FamilyCache``: exposes
    ``name``, ``T``, ``gt`` (``dict[int -> (N,3) zyx voxel array``), ``train_frames``,
    ``val_frames``, ``n_labels`` and ``frame(t) -> standardized (Z,Y,X) float32``.

    ``max_frames`` evenly subsamples annotated frames across the timeline (so the
    sparse→dense density span is preserved) to bound decode cost; when ``preload``
    the selected standardized frames are cached in RAM for fast repeated sampling.
    """

    dataset: str
    seq_dir: Path
    gt_tra_dir: Path
    name: str
    max_frames: int | None = 40
    preload: bool = True
    val_fraction: float = 0.0  # aux data: default no val split (val bank stays own-only)
    min_voxels: int = 3
    min_depth: int = 32  # z-pad frames to >= patch depth (CE seq 02 is only 31 deep)
    gt: dict = field(default_factory=dict, init=False)
    _frame_paths: dict = field(default_factory=dict, init=False)
    _cache: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        seq, tra = Path(self.seq_dir), Path(self.gt_tra_dir)
        tif_by_t = {}
        for p in sorted(seq.glob("t*.tif")):
            m = _TIF_RE.search(p.name)
            if m:
                tif_by_t[int(m.group(1))] = p
        man_by_t = {}
        for p in sorted(tra.glob("man_track*.tif")):
            m = _MAN_RE.search(p.name)
            if m:
                man_by_t[int(m.group(1))] = p
        annotated = sorted(set(tif_by_t) & set(man_by_t))
        if not annotated:
            raise FileNotFoundError(f"no annotated frames under {seq} / {tra}")
        if self.max_frames and len(annotated) > self.max_frames:
            idx = np.linspace(0, len(annotated) - 1, self.max_frames).round().astype(int)
            annotated = [annotated[i] for i in sorted(set(idx.tolist()))]
        gt: dict[int, np.ndarray] = {}
        for t in annotated:
            pts = label_centroids(_read_tif(man_by_t[t]), min_voxels=self.min_voxels)
            if pts.shape[0] > 0:
                gt[t] = pts
                self._frame_paths[t] = tif_by_t[t]
        if not gt:
            raise ValueError(f"no GT points extracted for {self.name}")
        self.gt = gt
        labeled = sorted(gt)
        n_val = int(round(len(labeled) * self.val_fraction))
        self.val_frames = labeled[-n_val:] if n_val > 0 else []
        self.train_frames = labeled[: len(labeled) - n_val] if n_val > 0 else labeled
        self.n_labels = sum(len(v) for v in gt.values())
        self.T = (max(labeled) + 1) if labeled else 0
        if self.preload:
            for t in labeled:
                self._cache[t] = self._pad_depth(_standardize(_read_tif(self._frame_paths[t])))

    def _pad_depth(self, f: np.ndarray) -> np.ndarray:
        """Zero-pad the z-axis (appended, so GT z-coords stay valid) to ``min_depth``
        so a fixed (pz,py,px) patch is always extractable even for shallow sequences.
        After z-scoring, zero == the frame mean, i.e. neutral background padding."""
        if self.min_depth and f.shape[0] < self.min_depth:
            pad = np.zeros((self.min_depth - f.shape[0], f.shape[1], f.shape[2]), dtype=f.dtype)
            f = np.concatenate([f, pad], axis=0)
        return f

    def frame(self, t: int) -> np.ndarray:
        f = self._cache.get(t)
        if f is None:
            f = self._pad_depth(_standardize(_read_tif(self._frame_paths[t])))
            if self.preload:
                self._cache[t] = f
        return f

    def density_profile(self) -> list[int]:
        """Per-frame cell counts (sparse→dense span) — for logging / density audit."""
        return [len(self.gt[t]) for t in sorted(self.gt)]


def discover_ctc_families(root, dataset: str = "Fluo-N3DH-CE", **kw) -> list[CTCFamilyCache]:
    """Discover CTC sequences under ``root/<dataset>`` (sequences ``01``, ``02`` with a
    ``0N_GT/TRA`` gold-truth dir). Returns ``[]`` if the data is absent (fetch-only).

    ``root`` may point either at the dataset dir itself or its parent.
    """
    if root is None:
        return []
    root = Path(root)
    base = root / dataset if (root / dataset).is_dir() else root
    if not base.is_dir():
        return []
    families: list[CTCFamilyCache] = []
    for seq in ("01", "02", "03", "04"):
        seq_dir = base / seq
        tra_dir = base / f"{seq}_GT" / "TRA"
        if seq_dir.is_dir() and tra_dir.is_dir():
            try:
                families.append(CTCFamilyCache(
                    dataset=dataset, seq_dir=seq_dir, gt_tra_dir=tra_dir,
                    name=f"CTC:{dataset}:{seq}", **kw))
            except (FileNotFoundError, ValueError):
                continue
    return families


def provenance_record(dataset: str, *, present: bool, families: list | None = None) -> dict:
    """A ledger-ready provenance dict for ``dataset`` (license + source + status)."""
    meta = CTC_DATASETS.get(dataset, {})
    rec = {
        "dataset": dataset,
        "source_url": meta.get("url"),
        "home": CTC_HOME,
        "license": meta.get("license"),
        "license_url": meta.get("license_url"),
        "citation": meta.get("citation"),
        "redistributable": meta.get("redistributable"),
        "offline_bundleable": bool(meta.get("redistributable")),
        "annotation": meta.get("annotation"),
        "voxel_spacing_um_zyx": meta.get("voxel_spacing_um_zyx"),
        # Present locally (downloaded for the leak-free research A/B) is orthogonal
        # to shippability: condition 5 forbids cloning => never bundleable; the fetch
        # is a local research use only and no CTC bytes are committed.
        "downloaded_locally": bool(present),
        "status": "fetch-only (bytes never bundled or committed)",
        # condition 3: non-CTC-related scientific use needs organizer permission.
        "non_ctc_use_requires_permission": True,
        "promotion_blocked": True,
        "promotion_blocked_reason": (
            "CTC conditions 3 (non-CTC-related scientific use needs organizer "
            "permission) & 5 (cloning/annotations forbidden) => cannot ship a "
            "CTC-trained detector to this Kaggle competition without explicit "
            "CTC-organizer permission, and cannot bundle CTC data offline."
        ),
    }
    if families:
        rec["sequences"] = [
            {"name": f.name, "n_frames": len(f.gt), "n_labels": f.n_labels,
             "density_min_max": [min(f.density_profile()), max(f.density_profile())]}
            for f in families
        ]
    return rec
