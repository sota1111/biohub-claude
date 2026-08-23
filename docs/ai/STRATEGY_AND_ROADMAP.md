# biohub-claude — 統合戦略・ロードマップ (STRATEGY_AND_ROADMAP)

> **1枚で読める真実源。** これは機械可読の `docs/ai/experiment_ledger.jsonl`（114エントリ）とは別に、
> 人間が「今どこにいて・何が確定して・次に何をするか」を一読で把握するための統合記録である。
> 数値・結論はすべて台帳(ledger) と `docs/ai/sot-*.md` を正とし、両者に矛盾があれば**台帳を正**とする。
>
> - 初版作成: **2026-08-22**（SOT-3027, cycle 8 時点）
> - champion config: `champion/config.json` sha256 `f2b107674d870cfd8e1b667a5d487b15b994382f9de0e9c3bc66a0c05b6522fc`
> - このドキュメントは**文書化のみ**。champion 不変・Kaggle 提出なし。

---

## 0. コンペの性質・制約・評価指標

- **コンペ**: `biohub-cell-tracking-during-development`（Chan Zuckerberg Biohub / royerlab 3D 細胞トラッキング）。
  提出は **Notebook (Code) コンペ**限定 — 生の `submission.csv` アップロードは HTTP 400
  *"only accepts Submissions from Notebooks"* で拒否される（SOT-3020 で実証）。
- **教師(GT)非提供**: 配布されるのは **test zarr のみ**で、train 動画も GT アノテーションも与えられない。
  → 本コンペは本質的に **「学習検出器で勝つ競技」**。公開LB上位40本すべてが学習検出器で、
  **純クラシカル(古典)手法は0本**（SOT-2930 で公開ノートを走査確認）。
- **自己制約 vs コンペ制約**:
  - コンペ制約 = オフライン提出（internet off）。**GPU 使用は許可**されている。
  - 「no-GPU-weights / pure numpy」は当初の**自己制約**であって、コンペのルールではない。
    SOT-3011/3020 で、offline wheels + torch + 同梱重み + SCIP ILP + GPU が
    提出カーネル内で**完走可能**であることを実証済み（自己制約は緩められる）。
- **評価指標** (royerlab):
  `score = adjusted_edge_jaccard + 0.1 · division_jaccard`
  - 主KPI は `adjusted_edge_jaccard`（`micro_adj`）。`division_jaccard` は 0.1 の従属項で、
    現champion では実質 0.0（分裂軸は SOT-2762/2818 等で全 REJECTED）。
  - 公式 scorer は SOT-2995 で自作 clean-room 実装と**byte-exact 一致**を確認済み
    （`tracksdata` git + `--no-deps`、TrackingGraph→RustWorkXGraph in-memory 変換で乖離0）。
- **締切**: `deadline_utc = 2026-09-29T23:59Z`（初版時点で約5週間先＝explore フェーズ）。

---

## 1. 現状サマリ

- **champion**: `detect-link-dog-v4-shorttrack-motion-gain1`
  （SOT-2909 cycle-3 で two-signal ゲート発火により昇格）
  - leak-free CV `micro_adj` = **0.6760**
  - 実LB public = **0.626**（記録上の最新・reserve probe 55662947 が公式 public 0.626 を取得し
    直前champion 0.624 を上回ったことが昇格根拠）
  - config sha256 = `f2b1076…6522fc`
  - 中身: 古典 DoG 検出（byte 固定）＋ SOT-2864 ARGUS 風 motion-model 予測位置 LAP linking
    （`motion_model_link=true, motion_smooth_sigma=15.0µm, motion_gain=1.0, min_track_length=4`）。
    Pure numpy/scipy・CPU・offline・no-weights・決定論的。
- **アプローチ別 best（同一 leak-free CV `micro_adj`）**:

  | アプローチ | best `micro_adj` | 種別 | 出典 |
  | --- | --- | --- | --- |
  | 古典 (DoG 検出 + motion-link) | **0.6760** | 実champion・leak-free | SOT-2909 |
  | 自前学習 3D U-Net 検出器 | **0.6217** | **真の leak-free**（leave-one-LINEAGE-out）・学習不足 | SOT-2993 |
  | 公開重み pipe（wholesale, ILP link） | 0.8081 | **train汚染の楽観上界**（leak-free でない） | SOT-3011 |
  | 学習検出 substrate + 古典 link (hybrid) | 0.8305–0.8344 @thr0.99 | **train汚染の楽観上界** | SOT-3012 |

- **実LB public best = 0.81**（SOT-3020 learned-detect probe が実 public LB を取得。champion 0.626 から跳躍）。
  首位 public = **0.962**、ギャップ ≈ **0.152**（0.332 から縮小）。`docs/ai/kaggle/leaderboard-rank.jsonl`
  observedAt `2026-08-23T00:00:16Z`。**ただし提出物は借り物公開重み pipe であり local champion は不変**（下記）。
- **最終更新**: 2026-08-23（**cycle 10 探索 SOT-3041 起案** — explore-first 分解run。**律速だった「出荷可能な外部GT」が primary-source 調査で決定的に解決**（Zenodo 6460303/5942575 CC-BY-4.0 C.elegans胚 3D+t + BBBC050 CC-BY-3.0＝CTC の再配布可analog）。構造独立4方向 E1-E4 を子Issue化（下記 cycle-10 節）。champion 不変・本run提出なし）。
  - （前回）2026-08-23（**cycle 9 親集約 SOT-3031** — path-A 構造独立4方向 D1-D4 全 REJECT・champion 不変・提出なし。壁の正体＝density-regime coverage ＋ 純 operating-point。次軸＝D2-on-CTC-aux-substrate ＋ 外部GT licensing）。

> ✅ **≈0.81 の解釈 — 実 public LB で確定（2026-08-23）**:
> SOT-3011/3012 の内部 ≈0.81 は **train 汚染の楽観上界**（released split_0 重みが 4 CV family を学習データに含む）
> だが、それとは独立した非汚染信号 = **実 public LB もこの probe で 0.626→0.81 へ跳ねた**（§2(D)）。
> ⇒ **学習検出は hidden test へ genuinely 転移する**（内部の跳ねは汚染「だけ」ではない）と確定。
> 真の自前 leave-one-LINEAGE-out leak-free は依然 **0.6217**（SOT-2993, 学習不足）で、0.62→0.81 が
> **借り物重みなしで埋めるべきギャップ**。**public 0.81 単独では champion 化しない**（rogii 規律：
> 借り物 pipe は sparse 44b6 過検出で 4/4 leak-free ゲート未通過＝private 毀損リスクが具体的に存在）。

---

## 2. 試行錯誤の履歴と結果（フェーズ別）

### (A) 古典期 — cycle2〜6：DoG 検出 + linking の各レバー → **density-mix 壁**で 0.676 頭打ち

古典 DoG 検出と linking のあらゆるレバーを同一シード leak-free A/B で試したが、いずれも
**4/4 per-dataset 非退行ゲート**を通せず 0.676 が天井になった。壁の本質は
**dense (6bba) vs sparse (44b6) family の混在**：dense を上げる操作が sparse を割る（またはその逆）。

- 検出系 REJECTED: SOT-2774 multiscale-DoG / SOT-2776 quantile-norm / SOT-2775 watershed /
  SOT-2793 hessian-blobness / SOT-2791 local-MAD / SOT-2792 density-split /
  SOT-2873 recall-recovery / SOT-2884 hypothesis-select /
  SOT-3014 sub-voxel centroid refine（dense のみ +0.0138 だが sparse 微退行で 4/4 不成立）。
  → **単一 global 検出動作点が sparse family に不適合**（SOT-2921/2923 の壁）。
- linking 系 REJECTED: SOT-2762 division-aware（fork FP 損）/ SOT-2763 gap-closing（公式 edge metric 非連続破棄）/
  SOT-2818 division-overlay / SOT-2829 appearance-descriptor / SOT-2830 global min-cost-flow
  （唯一 +0.0022 非退行だが family-mix-sensitive）。
- **唯一の成功** = SOT-2864 motion-model link（gain=1.0）→ two-signal ゲート発火で現 champion に昇格
  (0.6649→0.6760, 4/4 非退行, public 0.624→0.626)。

### (B) 型E パラダイム移行 — cycle7〜8：学習検出器へ転換

古典が構造的に頭打ち（公開上位が全て学習）と判断し、**学習検出器**を主軸に据えた。

- **SOT-2993 自前学習 3D U-Net 検出器**（masked sparse loss, オフライン重み同梱）:
  真の leave-one-LINEAGE-out leak-free = **0.6217**。masked loss は PU 汚染を機構的に解消し、
  古典 champion に肉薄したが `0.6217 < 0.6760` で全 family 退行 REJECT。
  → **「学習検出の敗北」ではなく「学習不足（GT 非提供ゆえ収束不足）」**の失敗。
- **SOT-3011 公開重み wholesale**（released split_0, TemporalUNet3D 検出 + SimpleNodeTransformer + ILP）:
  内部 CV ILP **0.8081**（+0.1321）— **学習 pipe が初めて古典の集計天井を超えた**。
  しかし sparse 44b6 両 family が退行（greedy 44b6_0113de3b −0.0437 / 0b24845f −0.1113）し 4/4 ゲート不成立 REJECT。
  exec互換 = **PORTABLE 実証**（offline wheels + SCIP + GPU 完走）。**ただし train 汚染の楽観上界**。
- **SOT-3012 学習検出 substrate のみ × 古典 motion-link (hybrid)**:
  検出レバー単独を切り分け。best thr=0.999 で micro 0.676→**0.8305**、3/4 family 改善で
  **唯一 44b6_0b24845f のみ −0.0201 退行**。古典 min_track_length=4 + motion-link が
  wholesale の疎 family 過検出を回収 → **上げ幅の正体は「検出 substrate」**であることを因果確証。
  壁 = **単一 global 検出動作点が 44b6_0b24845f 1 family に不適**。同じく train 汚染上界。
- **SOT-2994 学習 cross-attention edge linking**（SimpleNodeTransformer 移植）:
  gain なし・4/4 非退行全滅 → **linking 軸は3度目の飽和確証**。伸び代は検出側にあると確定。

### (C) 汚染監査 — SOT-3015：leak-free CV の堅牢化（transfer-trust, PROMOTED）

学習候補を判定するには**学習側の holdout 規律**が必須。SOT-2993 の leave-one-VIDEO-out は
同一 embryo の兄弟動画で学習してしまう（same-lineage soft leak）。**真の leak-free =
leave-one-LINEAGE-out**（全 44b6 / 全 6bba を各 fold で完全に hold）。
provenance verdict: SOT-3011 released 重み(0.8081)=optimistic_upper_bound /
SOT-2993 leave-one-video-out(0.6217)=optimistic_upper_bound /
leave-one-LINEAGE-out retrain のみ=leak_free_retrained/promotable。
**0.62→0.81 のスプレッド＝汚染+収束ギャップ**。成果物 = `eval/leak_audit.py`（12 tests, data-free）。

### (D) 実LB 転移の切り分け — SOT-3020：learned-detect live probe（**確定: public 0.81 = 転移**）

内部 CV の 0.81 が「train 汚染で高いだけ」か「本当に転移する」かを決める唯一の手段は実 public LB。
SOT-3011 wholesale pipe を**決定論ゲート経由で1回だけ**提出
（kernel `sota1111/biohub-claude-learned-probe-sot-3020` v1, submission ref **55694001**, 2026-08-22 15:21 UTC）。

- **読み方ルール**: 実 public ≈0.62 ⇒ 内部の跳ねは汚染・学習検出はそのままでは転移しない /
  実 public 0.8-class ⇒ 学習検出は**転移**し path A に大きな伸び代がある。
- **確定（cycle-8 親集約 SOT-3010, 2026-08-23）**: deferred-capture が COMPLETE 化し、
  **実 public = 0.81**（`leaderboard-rank.jsonl` observedAt `2026-08-23T00:00:16Z`, bestPublicScore 0.81,
  topScore 0.962, gapToTop 0.152）。⇒ **0.8-class 分岐が成立 = 学習検出は hidden test へ genuinely 転移する**。
  内部 CV の跳ねは「汚染だけ」ではなく本物の検出力を含む。これで型E パラダイム転換（学習検出主軸）は
  **公開 LB で外部妥当性を得た**。
- **ただし提出物は借り物公開重み**であり (1) 4/4 leak-free ゲート未通過（sparse 44b6 過検出）、
  (2) train 汚染でCV 数値自体は信用できない ⇒ **champion 化はしない**（rogii 規律・public 単独昇格禁止）。
  0.81 submission は LB 上に**別 fingerprint の hedge/観測点**として残り、local champion（0.626/古典）は不変。

### cycle-10 (SOT-3041) 探索計画 — 律速「出荷可能な外部GT」解決 ＋ 密度適応検出（2026-08-23 起案・結果は集約時に追記）

explore-first / 行き詰まり検知（実LB 圏外で横ばい）。cycle-9 で壁の正体は **density-regime coverage ＋ 純 operating-point** と確定し、D3（CTC外部GT aux）が唯一の正しいレバー（+0.294 無汚染）だが **CTC 非CC-BY・許諾未取得・複製禁止＝出荷不能**が律速だった。cycle-10 は primary-source web 調査（2スレッド・8サブエージェント）でこの律速を**決定的に解決**し、構造独立な 4 方向を子Issue化する（各方向はそれ自身の leak-free CV で評価・現champion 変種にしない）。

- **web 調査の確定事実（出典URLは台帳 SOT-3041 エントリ）**:
  - **出荷可能な外部GT（再配布可＝offline-bundle可、CTCと違い primary-source で検証）**:
    `Zenodo 6460303` **CC-BY-4.0**（mskcc-confocal C.elegans **胚 3D+time・full tracks/lineage**＝タスク完全一致・CTC Fluo-N3DH-CE系統の再配布可analog）/ `Zenodo 5942575` **CC-BY-4.0**（C.elegans L1 3D 密instance masks）/ `BBBC050` **CC-BY-3.0 商用可**（mouse胚 3D+time masks・分裂多め）/ `BBBC035` **CC-BY-3.0**（MitoGen合成 3D+t）/ `EmbedSeg` 3D data **CC-BY-4.0**。生成fallback = **MitoGen（GPL）をローカル実行→自前出力を同梱**。
  - **非出荷（検証済）**: CTC real（unverifiable/制限）/ Cellpose weights **CC-BY-NC** / Allen・OpenCell 独自NC / PlantSeg OSF license=null / CTC-SIM 未検証。
  - **未着手の可搬手法**: `ultrack` multi-hypothesis ILP linking（royerlab 自前lib・offline CBC/HiGHS solver＝Gurobi不要・bundle可）/ `PAC-MAP` proximity-adjusted heatmap + 学習型 per-cell adaptive-NMS / foreground+contour 2ch / StarDist-3D / NuDetect conformal per-image threshold / TTA。
  - **公式baseline（royerlab）**: TemporalUNet3D 単ch検出+local-max + SimpleNodeTransformer・**外部データ非使用・sparse supervision・例3ep「収束前」**。コンペdataset は **CC0**（Biohub）。metric = adjusted_edge_jaccard(a=0.1)+0.1·division_jaccard・node match 7µm。
- **E1【SOT-3042・律速解消/最優先】出荷可能な外部GT aux**: D3(SOT-3039) の mix 実験の aux を CTC → **CC-BY C.elegans胚(Zenodo 6460303/5942575) + BBBC050** に差し替え、leak-free CV で密度coverage修復を再現しつつ **offline-bundle exec-compat** を確認。**初めて昇格可能かつ提出可能な >0.676 leak-free 候補**を狙う（データ軸）。
- **E2【SOT-3043】PAC-MAP 密度適応検出**: 近傍距離で振幅を変える centroid heatmap ＋ **学習型 per-cell adaptive-NMS**（clean-room 3D U-Net・重みなし）。残差の operating-point/family-mix 壁を**検出器の内部で**解く（SOT-3037 の post-hoc covariate 選択＝観測不能性で REJECT とは別機序）。
- **E3【SOT-3044】ultrack multi-hypothesis ILP linking**: foreground+contour 2ch substrate 上で、閾値階層＋ILP 時間整合の**同時選択**により単一動作点への commit を回避（royerlab-native・未着手）。RISK: CBC ILP の 3D+t runtime → windowing を早期検証。
- **E4【SOT-3045・高リスク】per-sequence GT-free 検出品質の観測信号**: 時系列 count 安定性 / track 連続性 / 検出↔linking 自己整合を直接推定し動作点/古典fallback を選択。SOT-3037 が要求した「別軸観測信号」を、**密度固定の外部GT substrate（E1）上で** 再挑戦（新signal＋新substrate＝再試行の新根拠）。

昇格・提出規律は不変（private-anchored 二信号ゲート・public 単独昇格禁止・champion byte-frozen・本 run では Kaggle 提出なし）。**失敗帰属の規律**: rejected は同seed A/B か発火記録つき単独アブレーション必須、無ければ inconclusive 止まり。

#### cycle-10 結果（順次追記）

（子Issue完了後の集約時に追記）

---

## 3. 確定した結論

1. **古典は 0.676 天井**。density-mix 壁（単一 global 検出動作点が sparse/dense 両立不能）により
   4/4 非退行を通せない。公開上位40本すべて学習検出・純 classical 0本という外部事実とも整合。
2. **勝ち筋は「学習検出 substrate」**。linking は3度飽和（SOT-2841/2870/2994）、伸び代は検出側。
   SOT-3012 で「上げ幅の正体は検出 substrate」を因果的に切り分け済み。
3. **≈0.81 は借り物の公開重みの楽観上界であり、真の実力ではない**。
   我々の**自前学習は 0.6217 止まり（GT 非提供ゆえの学習不足）**。
   律速＝**外部 GT を使った本格的な自前学習**（借り物なしで再現できる leak-free スコア）。
4. **転移は公開 LB で確証済み**（SOT-3020 → public **0.81**, 2026-08-23）。0.8-class 分岐成立 ＝
   学習検出は hidden test へ genuinely 転移する。型E（学習検出主軸）は外部妥当性を得たので、
   path A（自前収束学習で借り物なしの ≥0.81 leak-free）に**確信を持って全振り**してよい。
   残る唯一の壁は sparse 44b6 の過検出（4/4 leak-free ゲート）で、これが private 毀損リスクの実体。

---

## 4. 今後の方針（path A・自力）

**方針: 外部 GT で 3D U-Net をきちんと自前学習し、借り物なしで ≥0.81 leak-free を目指す。**
（`kaggle-private-anchored-two-signal-gate` / 型E paradigm doctrine に沿う。）

- **外部 GT の取得**: Cell Tracking Challenge (CTC) 等の**注釈済み 3D 顕微鏡データ**を学習源にする。
  これは「配布 GT が無い」制約を、コンペ外の公開注釈データで埋める合法な path A（借り物重みでなく自前学習）。
- **学習**: released arch/schedule（TemporalUNet3D）を参考に、**外部 GT で収束まで学習**。
  借り物重みへの依存を断ち、SOT-2993 の「学習不足 0.6217」を収束で押し上げる。
- **評価**: 判定は必ず **leave-one-LINEAGE-out leak-free CV**（SOT-3015）で行い、
  train 汚染の楽観上界（SOT-3011/3012 の 0.81）に騙されない。reinforced holdout
  （lineage/regime no-regression guardrail, SOT-3015/2929）を副ゲートに使う。
- **4/4 非退行ゲートの残る障壁 = sparse family 44b6 の過検出是正**:
  per-lineage / regime-conditional な検出動作点（mad_k / peak threshold の family 条件化）、
  または classical fallback を 44b6 に適用（SOT-3012 の localized wall を閉じる）。
- **hedge の温存**: 古典 champion **0.676**（byte-frozen, 提出用の安全網）と、
  参照として公開重み pipe **≈0.81 内部CV**（借り物・提出リスク評価済み）を保持。
  champion pointer は leak-free で 4/4 を通す真の候補が出るまで動かさない。

**cycle-10 go-forward（cycle-9 集約より確定）**: cycle-9 は density-regime coverage が壁の主因と決定的に確証した（D3 外部GT aux で +0.294）。次は **D2 regime-conditional / per-lineage 検出動作点（＋sparse-44b6 古典fallback）を D3 の CTC-aux substrate の上で**評価する（密度崩壊は D3 で既に解消済 ⇒ 残差は純 operating-point 問題で、D2 単独では非分離だった covariate 前提が変わる）。並行して **外部GT の出荷経路を解く**（CTC 主催者許諾の取得 or CC/再配布可な注釈済み3Dソースの探索）——これが無いと >0.676 の leak-free 候補が出ても提出できない（D3 の promotion-block を恒久解消する律速）。副次: per-sequence 検出品質の GT-free 直接推定（D2 が要求した別軸観測信号）。

**cycle-10 go-forward（SOT-3041 explore で確定・上記「cycle-10 探索計画」節に詳細）**: cycle-9 の律速だった **「外部GT の出荷経路」は解決済**（primary-source 調査で Zenodo 6460303/5942575 CC-BY-4.0 C.elegans胚 3D+t・BBBC050 CC-BY-3.0＝CTC の再配布可analog を確認）。よって M1（外部GT 取得）は「出荷可能ソースへの差し替え」に具体化（E1/SOT-3042）。併せて残差 operating-point 壁を**検出器内部で**解く密度適応検出（E2 PAC-MAP / E3 ultrack ILP）を並行探索し、SOT-3037 の観測不能性を新signal+新substrate で再挑戦（E4）。**M4（44b6 過検出是正）と M2/M3 を、単一 global 動作点に依存しない density-adaptive 定式化で置換する**のが cycle-10 の主眼。

### マイルストーン（path A）

1. **[M0] ✅ 完了 (2026-08-23)** — SOT-3020 probe 公開スコア = **0.81**（0.8-class ＝転移確定）。
   → path A に全振りの根拠を得た。以降 M1〜M5 を実行。
2. **[M1] 外部 GT 取得・前処理** — CTC 等の注釈済みデータを biohub の zarr regime に整合させる。
3. **[M2] 自前学習（収束）** — 外部 GT で 3D U-Net を学習、借り物重み非依存。
4. **[M3] leak-free 検証** — leave-one-LINEAGE-out CV で真値を測定（目標: 0.6217 を明確に超える）。
5. **[M4] 44b6 過検出是正 → 4/4 ゲート通過** — per-family/regime 動作点で per-dataset 非退行を成立。
6. **[M5] 提出（converge フェーズ）** — 決定論ゲート経由で LB 検証し、two-signal ゲートで昇格判断。
   converge mode（締切近傍）では新軸を開かず、検証済み候補の最終2枠選抜に集中。

### cycle-9 (SOT-3031) 探索計画 — path A 全振り（2026-08-23 起案・結果は集約時に追記）

explore-first / 行き詰まり検知バナー発火（実LB 順位が横ばい・圏外）。ただし path A は SOT-3020 で
**公開 LB 転移が確定（public 0.81）**しており、古典 champion の小改変ではなく**学習検出パラダイム内の
構造独立な 4 方向ポートフォリオ**を子Issue化して探索する（各方向はそれ自身の leak-free CV で評価）。

- **web 調査（実施済み・台帳へ出典記録）**: 公式 royerlab baseline は
  「released model は**収束前**・より長く学習すれば伸びる」と明記（`royerlab/kaggle-cell-tracking-competition`）。
  外部 GT = Cell Tracking Challenge の注釈済み 3D 胚データ（Fluo-N3DH-CE / N3DL-DRO / N3DL-TRIF）が合法に利用可能。
  コンペ公開ノート: `xiaoleilian/biohub-ct-mix-divaug`(学習側 mixup/分裂aug), `kaiwalyaatulraut/*-solution`,
  `xiaoleilian/biohub-cell-tracking-classical-baseline`。⚠`*metric-hack*` 系は public 過学習疑い＝champion 化禁止。
- **D1【最有力・SOT-3036 完了 → REJECT/真値確定】自前 TemporalUNet3D を収束学習**（leave-one-LINEAGE-out・借り物重み非依存・GPU）。
  新根拠: 公式 repo「収束前」明言 + public 0.81 転移確定 ⇒ SOT-2993 の 0.6217（学習不足）を収束で押し上げる。
  **結果（下記 cycle-9 結果参照）: 収束は本物だが真 leak-free ≈0.27 止まり。壁は収束でなく密度regime汎化 ⇒ D3/D2 へ主軸移動。**
- **D2 regime-conditional 検出動作点**で sparse 44b6 過検出を是正（学習検出 substrate 上・SOT-3012 の localized wall を閉じ 3/4→4/4）。
- **D3 外部 GT（CTC）を補助学習データ**として蒸留（可搬データ・非重み・license を provenance 記録）。
- **D4 コンペ自身の非hack公開ノートから可搬な学習側手法（div-aug/mixup）+ CV設計**を移植（provenance ゲート）。

昇格・提出規律は不変（private-anchored 二信号ゲート・public 単独昇格禁止・champion byte-frozen・本 run では Kaggle 提出なし）。

#### cycle-9 結果（順次追記）

- **D1【SOT-3036】自前収束 TemporalUNet3D × leave-one-LINEAGE-out leak-free CV → REJECT（真値測定＝成果）** — 2026-08-23。
  借り物重みバイト非依存の自前収束学習（converged: 8000-step上限+val early-stop / undertrained: 1500-step、
  split は真 leak-free の leave-one-LINEAGE-out・他は SOT-2993 と byte一致）。**真の leak-free `micro_adj`**:
  | arm | micro_adj | 44b6 videos | 6bba videos |
  | --- | --- | --- | --- |
  | champion(古典) | **0.6760** | 0.908 / 0.694 | 0.575 / 0.748 |
  | converged(自前) | **0.2749** | 0.871 / 0.564 | **0.000** / 0.416 |
  | undertrained(自前) | 0.2235 | 0.885 / 0.593 | **0.000** / 0.327 |
  - **収束は本物だが小さい**（val loss 0.056→0.041 / micro +0.0514）。**真 leak-free ≈0.27 は leaky video-out 0.6217 を大幅に下回る**
    ＝ SOT-2993 の 0.6217 は same-lineage leak 由来の過大評価と確定（SOT-3015 の仮説を定量確証）。
  - **真の壁は収束でなく密度regime汎化**: 2 lineage しかないため hold-6bba fold は sparse 44b6（GT 103件）のみで学習→dense 6bba で過検出（16-20万検出）→
    `6bba_05b6850b` adj=0.000（両 arm 不可逆）。閾値 sweep でも単一 global 動作点なし（thr0.7 で 6bba 回復も 44b6 崩壊）＝family-mix 壁を学習 substrate 上で再現。
  - **含意**: 借り物 0.81 の主因は「対象密度regime を学習データに含む（=汚染）」であり収束ではない。⇒ 次の主軸は **D3 外部GT（CTC）で密度多様性を補い leak-free 検出器に両regimeを見せる** + **D2 regime-conditional/per-lineage 動作点 + sparse 44b6 古典fallback** で単一global動作点の壁を破る。収束は「両密度が揃った後の無料 +0.05 成分」として保持。

- **D2【SOT-3037】学習検出 substrate 上の regime-conditional 検出動作点 → REJECT（観測不能性の壁を確定）** — 2026-08-23。
  SOT-3012 の借り物重み学習検出 substrate（× champion 古典 motion-link）上で、唯一の退行 family `44b6_0b24845f`（global learned@0.999: **−0.0201**、他3family +0.0595/+0.2913/+0.0590）を
  **GT-free 観測 covariate** 条件付き動作点（古典fallback / より保守的閾値）で救い 3/4→4/4 を狙った。同一seed直接A/B（`experiments/sot3037/run_ab.py` / `screen_regime_ab.json`、champion micro_adj=**0.6760** 完全再現）。
  - **すべての GT-free covariate が非分離**（lineage margin 全て負）: median_knn_um 古典cloud margin −1.039（44b6 8.45–8.54 が 6bba 7.45–9.49 に内包）/ 学習cloud −1.454 / 学習↔古典 over-detection 比 −0.276（退行 family r=0.502 が **最大 gainer** 6bba_05b6850b r=0.483 より下）。
  - **どの固定原則政策も leave-one-LINEAGE-out fit も 4/4 を閉じない（全て ≤3/4）**: median_knn(閾値9.017) は最大 gainer 6bba_05b6850b を誤って古典側へ送り退行 family は学習側のまま / over-detection τ∈{1.0,1.25,1.5} は全学習=3/4 / LOFO fit は 44b6-held-out fold で dense-only(6bba) 学習に退行例が無く all-learned に退化。sparse 側を保守閾値にする案は **崖**（44b6_0b24845f が thr0.9999 で det 21119→372・adj 0.6737→**0.000**）。
  - **ラベル既知の ORACLE は 4/4 を閉じる（micro_adj +0.1557、44b6_0b24845f→古典・他→学習）** ⇒ 壁は **観測不能性（observability）** であって政策表現力ではない。退行 family は全観測 covariate 上で改善 family と区別不能で、**同一 lineage の姉妹 44b6_0113de3b（+0.0595 改善）とも乖離**する。
  - **含意**: 密度regime covariate（median_knn/over-detection 比）では family-mix 壁は破れない。**per-sequence の検出品質（誤検出/取りこぼしの直接推定）** という別軸の GT-free 信号が要る。加えて借り物重みは汚染（真 leak-free=SOT-3036 0.2749≪0.676）なので 4/4 が閉じても昇格根拠にならない。champion byte 不変（sha256 `f2b1076…6522fc`）・Kaggle 提出なし。詳細: `docs/ai/sot-3037-regime-conditional-detect.md` / `experiments/sot3037/`。
  - champion byte 不変（sha256 `f2b1076…6522fc`）。Kaggle 提出なし。詳細: `docs/ai/sot-3036-converged-detector-lineage-cv.md` / `experiments/sot3036/`。

- **D3【SOT-3039】CTC 外部 GT（Fluo-N3DH-CE）を補助学習データに蒸留 → REJECT（champion 未達）だが D3 仮説を決定的に確証** — 2026-08-23。
  D1 harness を **import して byte 一致再利用**（`experiments/sot3039/train_mix.py`←`sot3036/train_lineage.py`）。同一seed A/B の唯一変数 `--aux-frac`:
  OFF(0.0)=biohub のみ＝D1 baseline / ON(0.35)=CTC aux（C. elegans 胚・疎→密 span、40frame×2seq＝**9699 aux labels/fold**、密度 **2→362 cells/frame**）。OFF は D1 を **完全再現**（micro 0.2749）。
  | arm | micro_adj | 44b6_0113de3b | 44b6_0b24845f | 6bba_05b6850b | 6bba_05db0fb1 |
  | --- | --- | --- | --- | --- | --- |
  | champion(古典) | **0.6760** | 0.908 | 0.694 | 0.575 | 0.748 |
  | mix_off(D1) | 0.2749 | 0.871 | 0.564 | **0.000** | 0.416 |
  | mix_on(CTC aux) | **0.5687** | 0.792 | 0.482 | **0.551** | 0.576 |
  | Δ ON−OFF | **+0.294** | −0.079 | −0.082 | **+0.551** | +0.160 |
  - **D3 は効く・機序は予測通り**: CTC aux で leak-free micro が**約2倍**（0.2749→0.5687 = +0.294）。主因は **密度崩壊の修復** 6bba_05b6850b **0.000→0.551**（検出数 **169302→27724**）＋ 6bba_05db0fb1 +0.16。D1 の壁＝学習データ密度coverage を定量確証。
  - **champion 未達 → REJECT（byte 不変）**: 0.5687<0.676、かつ疎 44b6 を退行（単一 global 動作点が密度側へ寄る＝**coverage 問題を除いた後の純 operating-point 壁**）。D1→champion gap の **~73%**、汚染 borrowed-weights 上界 0.81 への **~40%** を **無汚染（自前・leak-free・借り物重みなし）**で回収。
  - **license/exec（是正）**: Fluo-N3DH-CE は **CC BY ではない**（一次情報 celltrackingchallenge.net/datasets/「Conditions of use」を再確認、"CC BY" 記載なし）。**条件3=非CTC科学利用は主催者の明示許諾が必要（未取得）／条件5=データ・注釈の複製禁止** ⇒ 本コンペでは **fetch-only かつ promotion-blocked**（redistributable=False / offline-bundleable=False）。3.43GB のローカルDLは leak-free 研究A/B計測のみで CTC bytes は非commit・非同梱。champion 不変で exec_compat gate pass、loader は dependency-lazy＋data-optional。この是正は REJECT を**強化**（CVが勝っても許諾なしでは出荷不可）。
  - **含意 / 次軸**: D3 は正しいレバーとして**保持**。次は **D2 regime-conditional/per-lineage 動作点（＋sparse 44b6 古典fallback）を CTC-aux substrate の上で**（密度崩壊は既に解消＝残差は純動作点問題）。副次: 外部GT 増量・CTC voxel 異方性の biohub spacing への resample。
  - champion byte 不変（sha256 `f2b1076…6522fc`）。Kaggle 提出なし。詳細: `docs/ai/sot-3039-ctc-external-gt.md` / `src/biohub_tracking/external_gt.py` / `experiments/sot3039/`。

- **D4【SOT-3038】コンペ非hack公開ノートから可搬な学習側手法（mixup + division-aug）を clean-room 移植 → REJECT（CV 悪化）** — 2026-08-23。
  対象 `xiaoleilian/biohub-ct-mix-divaug`(▲235) を provenance ゲート通過（method=mixup[Zhang 2017 ICLR]+domain division-aug、replay再構成/固定lookup/bytesコピーいずれも非該当＝**portable-as-method**）で clean-room 実装（`src/biohub_tracking/train_aug.py`、ノートのbytesは非コピー）。狙いは D1 の壁＝sparse fold のみ学習→dense 過検出を、高密度合成入力（mixup 局所2倍化＋合成娘細胞）で緩和すること。
  - **結果（leave-one-LINEAGE-out leak-free CV, thr=0.5, 同seed A/B・detection-only swap＋champion linker固定; `experiments/sot3038/screen_aug_ab.json`）**: aug ON micro_adj=**0.257** < baseline(SOT-3036 converged OFF) **0.2749**（Δ −0.018、0.003 ノイズ帯の**逆側**）＝**REJECT**。合成密度は真の density-regime coverage を代替せず（分布シフトを増やすだけ）、hold-out dense lineage への汎化を上げない。
  - **hack系ノート**（kirneo/amanatar-improved/ravi123a）は public 過学習疑い＝**champion 化せず**（性質の異なる hedge 言及のみ）。`kaiwalyaatulraut/*-solution`=借り物重み＝fetch-only（再採用せず）。champion byte 不変（sha256 `f2b1076…6522fc`）・Kaggle 提出なし。詳細: `docs/ai/sot-3038-portable-divmix-aug.md`。

#### cycle-9 親集約・提出判定（SOT-3031, 2026-08-23）

- **4方向すべて REJECT。champion byte 不変**（sha256 `f2b1076…6522fc`, leak-free CV **0.6760** / public 0.626）。leak-free micro_adj 一覧: champion **0.676** > D3(CTC-aux) 0.5687 > D1(収束自前) 0.2749 > D4(aug) 0.257。二信号ゲートを通す候補ゼロ ⇒ **昇格なし**。
- **提出判定 = 本 run では Kaggle 提出なし（disciplined HOLD）**。プローブ枠は due（前回提出 08-22 15:21Z, >8h, 実効枠4残）だが:
  - 二信号ゲート: leak-free CV で champion を超える候補が無い ⇒ 昇格提出の対象なし。
  - プローブ枠: **構造独立な fingerprint を持つ唯一の候補 D3(0.5687) は license/provenance でブロック**（CTC は CC BY でない・条件3許諾未取得・条件5複製禁止 ⇒ 出荷不能）。D1(0.2749)/D4(0.257) は既に LB 上にある2 artifact（古典champion public 0.626 ＋ 借り物 probe public 0.81・いずれも 08-22 提出済）に**厳密劣後**＝提出しても情報ゼロ・枠の浪費。
  - ⇒ **提出可能な新規 admissible artifact が存在しない ⇒ 見送り**（private-anchored 規律・「見送りは失敗ではない」）。
- **収束的な確定事実（D1+D2+D3 で一致）**: biohub の壁 = **学習データの density-regime coverage** ＋ その除去後に残る **純 operating-point / family-mix 壁**。**D3（外部GT aux）は正しいレバーとして保持**（無汚染で D1→champion gap の ~73% を回収）。壁は「収束不足」でも「政策表現力不足」でもなく、**両密度regimeを見せる学習データ**と**観測可能な per-sequence 検出品質信号**の不在。

---

## 5. 参照

- **機械可読台帳**: `docs/ai/experiment_ledger.jsonl`（123 エントリ・全軸の result/hypothesis/evidence）
- **champion**: `champion/config.json`（sha256 `f2b1076…6522fc`）, `champion/README.md`
- **主要 sot-*.md**:
  - 学習検出: `sot-2993`（自前学習 0.6217）※本文中では sot-2848/2863 の検出器 A/B も参照
  - 公開重み wholesale: `sot-3011-royerlab-released-weights-wholesale.md`（内部 0.8081）
  - 学習検出 substrate × 古典 link: `sot-3012-learned-detection-substrate-classical-link.md`（0.8305–0.8344）
  - regime-conditional 検出動作点（観測不能性の壁）: `sot-3037-regime-conditional-detect.md`（oracle 4/4 +0.1557 も GT-free 政策は全て ≤3/4）
  - 汚染監査 / leak-free 堅牢化: `sot-3015-cv-trust-learned-candidates.md`（leave-one-LINEAGE-out）
  - live probe: `sot-3020-learned-detect-live-probe.md`（ref 55694001, PENDING）
  - 公式 scorer 忠実性: `sot-2995`（byte-exact）/ 公開古典基盤: `sot-2930`
- **実LB 観測**: `docs/ai/kaggle/leaderboard-rank.jsonl`（control-plane 側, 日次）

> **保守ルール**: 本ファイルは新サイクルの主要な結論確定時に追記更新する。数値は台帳を正とし、
> 台帳へ追記した軸の要点のみをここへ人間可読で反映する（台帳の全文コピーはしない）。
