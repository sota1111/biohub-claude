# SOT-3038 — Portable learning-side augmentation (mixup + division-aug) distilled from the competition's own non-hack public notebooks

**Cycle-9 / D4 · path A (learning-side) · role B (highest leverage) + role A.**
Parent: SOT-3031. Related: SOT-3010 direction-3 (classical detection levers, REJECTED),
SOT-3036 (own-converged detector → true wall = density-regime generalization),
SOT-3015 (leave-one-LINEAGE-out leak-free CV discipline).

> **No Kaggle submission. champion byte-frozen** (`champion/config.json` sha256
> `f2b107674d870cfd8e1b667a5d487b15b994382f9de0e9c3bc66a0c05b6522fc`).

---

## 1. Goal

SOT-3010 direction-3 already showed the competition's **classical detection levers**
do not clear the 4/4 leak-free gate. This issue instead distills the **learning-side**
methods (augmentation + CV design) from the competition's *own* non-hack public
notebooks and ports **one or more** portable levers into D1's training, judged strictly
on **leave-one-LINEAGE-out leak-free CV `micro_adj`** (same-seed A/B). The lever must be
*genuine* (improves the leak-free proxy) — not a public-score fit.

## 2. Provenance gate (static audit of the target notebooks)

Per the cycle-9 provenance gate, each target notebook is audited for three
disqualifiers — ① replay-reconstruction / giant fixed lookup, ② undeclared/
non-redistributable license, ③ direct copy of external replay bytes / fixed trace.
**Any hit → verbatim adoption forbidden (fetch-only); only the adaptive logic is
clean-room re-implemented.**

| Notebook (Kaggle slug) | Nature | Verdict | Action |
| --- | --- | --- | --- |
| `xiaoleilian/biohub-ct-mix-divaug` | **method**: mixup + division augmentation for the detector | **portable-as-method** (a general ML technique — not replay-reconstruction, not a fixed lookup, not copied bytes) | **clean-room re-implement the idea** (`src/biohub_tracking/train_aug.py`); no notebook bytes copied |
| `kaiwalyaatulraut/biohub-cell-tracking-solution` | learned detector + linking pipeline (borrowed released weights) | contaminated upper bound (borrowed weights); already characterized SOT-3011/3012 | **fetch-only** (not re-adopted here; weights = optimistic-upper-bound, not leak-free) |
| `xiaoleilian/biohub-cell-tracking-classical-baseline` | classical DoG/threshold baseline | classical levers already exhausted (SOT-3010 dir-3, cycle2–6) | not ported (out of scope for the *learning-side* axis) |
| `*metric-hack*` family (kirneo / amanatar-improved / ravi123a) | public-LB fit / metric exploitation | **public-overfit — EXCLUDED** | **not ported / not champion-ized** (may be referenced only as a distinct hedge) |

**Source URLs** (recorded to `experiment_ledger.jsonl`):
`https://www.kaggle.com/code/xiaoleilian/biohub-ct-mix-divaug`,
`https://www.kaggle.com/code/kaiwalyaatulraut/biohub-cell-tracking-solution`,
`https://www.kaggle.com/code/xiaoleilian/biohub-cell-tracking-classical-baseline`.

**License note:** only the *method* (mixup — Zhang et al. 2017, ICLR; "synthesise a
division event" — a domain data-augmentation) is used, re-implemented clean-room from
the published idea. No notebook source text, weights, or fixed artifacts are copied, so
no notebook's license constrains this repo's code.

## 3. Which lever, and why it targets THIS competition's wall

SOT-3036 isolated the true bottleneck as **density-regime generalization**, not
convergence: with only two lineages, the leave-one-LINEAGE-out fold that holds out the
*dense* 6bba lineage trains only on the *sparse* 44b6 lineage (103 GT points) and then
**over-detects** on dense 6bba (`adj_edge_jaccard → 0.000`, 160k–200k detections). A
single global operating point cannot serve both regimes.

Two portable learning-side levers synthesize **higher-density training inputs** from the
sparse fold — directly attacking that wall:

- **mixup** (`mixup_pair`) — additively overlays two patches, `mixed = λ·A + (1−λ)·B`,
  with a **union** label set (both cell populations are physically present). Local
  density roughly doubles while blobs dim (intensity robustness). λ ~ `Beta(α, α)`,
  α=2.0 (concentrated near 0.5, so both patches are clearly visible).
- **division augmentation** (`division_augment`) — for a random subset of real cells,
  copy the parent's local intensity blob to a short anisotropic offset and register a
  synthetic daughter centroid (max-composited, so no unphysical super-bright voxels).
  Raises local density and mimics the just-divided configurations the metric's division
  term rewards.

Both act on `(image, points)` **before** target/weight rendering, so the existing
masked-sparse supervision (`gaussian_heatmap_target` / `masked_sparse_loss_weights` over
the **union** of points) stays byte-consistent — no synthetic cell is ever taught as
background.

## 4. Controlled A/B (the augmentation is the ONLY intervention)

`experiments/sot3038/train_aug_lineage.py` reproduces SOT-3036's converged training
verbatim (arch `temporal_unet3d`, masked_sparse loss, sigma/radius/patch, seed=1234,
batch=2, lr=1e-3, base=16, 8000-step cap + held-frame val early-stop). The
**primary-patch RNG stream is drawn exactly as the baseline** (`rng`); **all**
augmentation randomness comes from a disjoint `aug_rng` (seed+4242), so with
augmentation **disabled** the training stream is byte-identical to SOT-3036 and the aug
overlay is the sole treatment. Val loss is always measured on **clean** held-frame
patches (identical convergence signal).

- **baseline** arm = SOT-3036 `converged` weights (leave-one-LINEAGE-out, micro_adj
  **0.2749**) — reused, not retrained.
- **aug** arm = same training + mixup(p=0.5, α=2.0) + division-aug(p=0.5, frac=0.3,
  ≤12 daughters).
- Scored by `experiments/sot3038/run_ab_aug.py` on the same leak-free CV harness
  (detection-only swap, champion motion-model linker fixed), committed threshold 0.5,
  diagnostic sweep {0.3, 0.5, 0.7}. Gate: beat reference beyond the 0.003 noise band AND
  regress no single family.

## 5. Results — leave-one-LINEAGE-out leak-free CV, same-seed A/B (committed threshold 0.5)

Full artifact: `experiments/sot3038/screen_aug_ab.json` (committed CV + {0.3,0.5,0.7}
diagnostic sweep, both arms). Detection-only swap; champion motion-model linker fixed;
every video detected by the checkpoint of the fold that held out its **entire lineage**.

| Fold video (lineage) | baseline `converged` (SOT-3036) | **aug** (mixup+div) | Δ aug−baseline |
| --- | --- | --- | --- |
| `44b6_0113de3b` (sparse 44b6) | **0.8711** | 0.5122 | **−0.3589** |
| `44b6_0b24845f` (sparse 44b6) | 0.5639 | 0.5810 | +0.0171 |
| `6bba_05b6850b` (dense 6bba) | 0.0000 | 0.0000 | 0.0000 |
| `6bba_05db0fb1` (dense 6bba) | 0.4163 | 0.4136 | −0.0027 |
| **micro_adj (aggregate)** | **0.2749** | **0.257** | **−0.018** |

Reference: classical **champion** micro_adj **0.676** (byte-frozen); borrowed-weights
contaminated upper bound 0.81 (SOT-3011, not leak-free).

### Verdict — **REJECT (non-promote)**

- **aug vs baseline: REJECT.** micro_adj **0.257 < 0.2749** (Δ−0.018, beyond the ±0.003
  noise band the *wrong* way) **and** a large single-family **regression** on
  `44b6_0113de3b` (0.8711 → 0.5122). The synthetic higher-density inputs did **not**
  rescue the dense-fold over-detection (`6bba_05b6850b` stays **0.0000**) and actively
  **hurt** the sparse regime they were meant to feed — mixup's blended half-height blobs
  and injected synthetic daughters shift the detector's operating point away from the
  sparse-lineage optimum without teaching the dense regime it never sees in that fold.
- **aug vs champion: REJECT.** 0.257 ≪ 0.676 (learned detector still far below the
  classical champion; consistent with SOT-3036/3011).
- The wall is confirmed **not** an augmentation-coverable gap: the leave-one-LINEAGE-out
  split gives a fold *zero* dense examples, so no amount of density-synthesis from the
  sparse lineage manufactures the missing dense regime. The genuine lever remains
  **more lineages / external dense GT (CTC)**, not train-time density augmentation.

**Genuineness check:** this is a leak-free-CV judgment, not a public-score fit — the
lever was rejected *because* the honest proxy did not move. No `*metric-hack*` notebook
was ported or champion-ized. **champion is byte-unchanged**; the augmentation module is a
training-only helper that nothing in the inference path imports.

