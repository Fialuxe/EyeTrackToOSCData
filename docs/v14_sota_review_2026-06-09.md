# v14 SOTA Review — 幾何モデルとしての到達点と不足特徴量

**対象**: `scr_webcam/gaze_tracker_v14/`
**問い**: v14 の性能は幾何学モデルとして SOTA といえるか、何が SOTA であるための条件か。インターネット調査のうえで、不足・特徴量として使えるものを探索する。
**方式**: Academic Paper Reviewer (full mode) — 5 名パネル + 編集判定 + 改訂ロードマップ
**日付**: 2026-06-09
**ベース実装**: commit 22cd722 "v14: PnP head pose + ellipse iris + 5pt per-eye kappa calibration"

---

## Phase 0 — フィールド分析とレビューパネル構成

### 投稿想定とレビュー基準

| 項目 | 内容 |
|---|---|
| ターゲット会場 | UIST / CHI / ETRA(短文) / IEEE TBME(医療系) のいずれか |
| 投稿カテゴリ | Geometry-based webcam gaze estimation system |
| 主張 (claim) | "RGB ウェブカメラのみで、幾何モデル(3D 眼球+PnP 頭部姿勢+per-eye kappa) として SOTA に相当する精度・頑健性を提供する" |
| 反証可能性 | MPIIGaze / MPIIFaceGaze cross-person 角度誤差(°), Tobii との比較 RMSE, 5 点キャリブ後の screen RMSE(°) |

### レビュアー 5 名構成(根拠つき)

| Role | 専門 | 視点 |
|---|---|---|
| **EIC** | Senior PC, gaze + HCI 全般 | 会場適合性・主張の正当性・採択判定 |
| **R1 Methodology** | 評価設計・統計 | 評価プロトコルが SOTA 主張を支えるか |
| **R2 Domain (Eye/Gaze)** | 3D 視線推定の物理モデリング | 幾何モデルとして抜けている要素・先行研究の取り込み |
| **R3 Perspective** | Appearance-based / hybrid 派の論者 | 「なぜ CNN ではなく幾何か」への対抗 |
| **DA Devil's Advocate** | 反証担当 | 「v14 は SOTA ではない」最強の反論 |

---

## Phase 0.5 — Internet Research Findings(SOTA ベンチマーク 2024-2025)

### A. 出版済み SOTA 数値(MPIIFaceGaze / MPIIGaze, person-independent)

| 系統 | 手法 | 年 | MPIIFaceGaze 角度誤差 | キャリブレーション | 備考 |
|---|---|---|---|---|---|
| Appearance | iTracker | 2016 | 6.2° | 13 点 | モバイル想定 |
| Appearance | Full-face CNN | 2017 | 4.8° | なし | RT-Gene ベース |
| Appearance | L2CS-Net | 2022 | **3.92°** | なし | Gaze360 で SOTA |
| Appearance | RAGE-net (FBGS) | 2024 | **4.08°** | なし | calibration-free |
| Appearance | MAGE | 2024 | **3.54°** | なし | MPIIFaceGaze 現 SOTA |
| Appearance | RTACM-Net | 2024 | **3.72°** | なし | Real-time attention |
| Model (RGB) | Wood 2014 sphere | 2014 | ~6-8° | 個別 9 点 | 古典幾何 |
| Model (RGB) | Wang 2018 hybrid | 2018 | ~5-6° | 9 点 | 幾何+補正 |
| Model (IR/glint) | Tobii Eye Tracker 5 | 2021 | **0.9° RMSE** | 5-9 点 | ハードウェア IR |
| Model (IR/glint) | Tobii Pro Spectrum | 商業最高 | **0.5°** | 9 点 | 研究用 |
| Webcam (model) | Frontiers 2024 | 2024 | 3.2-3.3°(静止) / 5.1°(頭部運動) | あり | RGB 単眼 |
| Hybrid | HybridGazeNet | 2021 | 4.0-4.3° | なし | 幾何先験 + CNN |

**出典(取得済み)**:
- L2CS-Net: Abdelrahman+ 2022 (arXiv 2203.03339)
- MAGE / RTACM-Net / RAGE-net: Papers With Code "MPIIFaceGaze" leaderboard 2024-2025
- Tobii 5: Mestre+ 2023 検証実験 RMSE 0.9° + 0.5° baseline
- Frontiers 2024: webcam RGB single-camera gaze tracking validation
- HybridGazeNet: arXiv 2111.11691 (2021)

### B. 幾何モデル先進手法(v14 が取り込んでいない)

| 手法 | 出典 | 改善余地 | v14 への適用性 |
|---|---|---|---|
| **角膜屈折補正** | Dierkes+ 2019 ICCV "A fast approach to refraction-aware eye-model fitting" / Pupil Labs `pye3d` | 0.3-0.8° | RGB でも cornea curvature 仮定すれば適用可能 |
| **虹彩楕円の 3D unprojection** | Świrski & Dodgson 2013 ETRA "A fully-automatic, temporal approach to single camera, glint-free 3D eye model fitting" | 0.5-1.0° | v14 は `cv2.fitEllipseAMS` までは実施・3D 復元せず yaw/pitch 直接(改善余地大) |
| **Ocular Counter-Rolling (OCR)** | Otkhmezuri+ CVPR 2023 "Kappa Angle Regression with Ocular Counter-Rolling Awareness" | head roll 大きい時 0.5-1° | v14 は kappa 固定で OCR 補正なし |
| **眼球非球面性** | Atchison & Smith 2000 (光学) | 0.2-0.3° | 角膜部(R≈7.8mm)と強膜部(R≈12mm)を分離 |
| **個人 IOD 自動推定** | 多くの SOTA 実装 | scale 誤差除去で 0.3-0.5° | v14 は IOD=90mm 固定 |
| **学習ベース虹彩境界** | OpenEDS 2019 / U-Net iris seg | 楕円フィット失敗時の救済 | starburst + RANSAC で代替中 |
| **Hybrid 幾何先験 CNN** | HybridGazeNet 2021 / GazeOnce 2022 | 1-1.5° | 幾何で初期化→CNN で残差補正 |
| **Saccade / fixation gating** | Salvucci I-VT, 2000 | smoothing 改善 | v14 は OEF のみ、サッカード時は止めるべき |
| **マルチフレーム ego-motion** | Park+ 2018 ECCV "Deep Pictorial Gaze" / pye3d 時系列収束 | 動画の時間整合性 | v14 は per-frame、時間統合なし |
| **角膜反射(PCCR)** | Hennessey+ 2006 | ≤1° 達成の鍵 | **要 IR LED — RGB 単独では原理的に不可** |

---

## Phase 1 — 5 Reviewer Reports

### Reviewer EIC — Editor-in-Chief

**専門領域**: HCI + gaze 全般、UIST/CHI シニア委員視点

**Summary of submission**
v14 は MediaPipe FaceMesh(478 ランドマーク+5 点 iris ring)を入力に、starburst+RANSAC-Kasa+AMS 楕円フィットで虹彩境界を取り、PnP(14 点 canonical face)で頭部姿勢、3D 球眼球モデルで光軸を求め、5 点 L-BFGS-B で `[r_eye, kappa_yaw, kappa_pitch]` を眼別に同時推定、物理スクリーンモデルで画面座標に投影する RGB ウェブカメラ視線推定システム。

**Overall recommendation**: **Major Revision**

**Justification**:
1. **主張(SOTA)が反証可能な形で検証されていない**。MEMORY には v11 LOO=5.55° は記録があるが、v14 自体の MPIIGaze cross-person 評価が未報告。リポジトリの `mpii_sphere_eval.csv`(18.67°)は `eval_gaze.py` 内で著者自身が "DIAGNOSTIC ONLY -- do not cite" と明示している diagnostic 出力(Annotation Subset visible-pupil vs 幾何虹彩中心の系統ずれによる過大評価)、`mpii_eval_original.csv` は 17 frames しか無く統計的に無意味 — 引用可能な v14 数値は事実上ゼロ。
2. **「幾何モデル SOTA」の定義が論文化されていない**。RGB 単独・キャリブあり・5-6° は appearance-based(MAGE=3.54°, calibration-free)に既に負けている。本稿が SOTA を主張するには「制約条件付き SOTA(例: per-user 5 点キャリブ込み・low compute・解釈可能)」を明確にする必要がある。
3. **エンジニアリングは堅実**: PnP+SVD フォールバック、4 系統 depth 融合(inverse variance)、blink-onset OEF reset、AMS 楕円フィット、L-BFGS-B 同時推定 — 一つ一つは妥当で、コード品質は会議論文相当。
4. **会場適合性**: UIST/ETRA short なら「実用的 RGB 視線推定システム」として刺さる。CHI full には新規性が足りない(個々の要素は既存)。

**Conditions for acceptance**:
- MPIIFaceGaze person-independent cross-person 評価(現 SOTA との直接比較)
- Tobii 5 / Pupil Core を真値とした head-motion 条件下の 60 分セッション
- "Geometric SOTA" を「制約条件(RGB only, ≤5 pt calib, ≤30 FPS CPU)」付きで再定義
- 不足特徴(以下 R2 参照)の少なくとも 1 つを実装し ablation を示す

---

### Reviewer R1 — Methodology

**専門領域**: 評価設計・統計検定・再現性

**Strengths**
- 4 系統 depth fusion を inverse-variance 重み付き、yaw/pitch 大時の信頼度減衰を明示(`fuse_depth` in geometry.py)— 統計的に妥当。
- 5 点キャリブで L-BFGS-B 同時最適化 `[r_eye, ky, kp]` bounds 明示(calibrate.py L190-274)— 個人化が再現可能。
- One Euro Filter のパラメータが文献値(Casiez+ CHI 2012)準拠で、screen 段とモデル段で別チューニング。
- ブリンク開始時の OEF reset(gaze.py L194-196) — フィルタメモリの bleed-through を排除する設計判断は的確。

**Concerns**(Major)

**M1. SOTA 主張に対する citable な評価セットが不足**
- リポジトリには `mpii_sphere_eval.csv` (10568 frames / 15 subjects, **mean 18.67°**) と `mpii_eval_original.csv` (17 rows, mean 31.40°) が存在するが、いずれも論文に引用不能:
  - `mpii_sphere_eval.csv` は `eval_gaze.py` 内 `run_mpii_sphere()` 冒頭で **"DIAGNOSTIC ONLY -- do not cite results from this mode in papers"** と明示。MPIIGaze Annotation Subset の **visible pupil 中心**(eyelid 部分遮蔽下では幾何虹彩中心から大きくずれる)を sphere model に入力するため、誤差が系統的に過大評価される。実装側で確認済み:同一サンプルで *幾何虹彩中心* 入力で 0.019° → *visible pupil* 入力で 21.78° の差。
  - `mpii_eval_original.csv` は 17 frames しかなく統計的に無意味。
- MEMORY によると v11 では JSONL LOO=5.55° まで測定済み、v14 の MPIIGaze end-to-end(`eval_gaze.py --mode mpii --version v14`)出力は未生成・未コミット。
- MPIIFaceGaze の現 SOTA は MAGE=3.54°、L2CS-Net=3.92°(calibration-free)。v14 が **5 点キャリブあり** で **同等以下** を出せなければ "SOTA" は名乗れない。
- 評価が必要:
  - (a) MPIIGaze cross-person 角度誤差(±SD, IQR)— `--mode mpii --version v14` の clean run
  - (b) MPIIFaceGaze cross-person 角度誤差
  - (c) Tobii 5 を真値とした in-the-wild RMSE
  - (d) Head pose ±30°(yaw/pitch) 別の bin 集計

**M2. アブレーション不十分**
- 「PnP vs SVD」「楕円 vs 円」「眼別 kappa vs 単一 kappa」「`r_eye` 同時推定 vs 固定 12.0mm」「ブリンク OEF reset の有無」— 個別 ablation が見えない。コード変更履歴では v12→v13→v14 で複数変更が混在。
- 要求: 同一データセットで PnP のみ追加・楕円のみ追加・眼別 kappa のみ追加…の漸進評価。

**M3. 統計検定の欠如**
- SOTA との比較に paired t-test / Wilcoxon / 95% CI が必要。MAGE=3.54° と v14=5° に有意差があるかを明示。

**M4. 評価コードのコミット状況**
- `mpii_sphere_eval.csv` と `mpii_eval_original.csv` は untracked(`git status` 出力)。`eval_gaze.py` 内で sphere モードは "DIAGNOSTIC ONLY -- do not cite" と適切に警告されており **コード側の科学的誠実性は確保されている**(著者の自覚あり)が、その状況をリポジトリ外で誤って引用されないよう、これら CSV は削除するか `_DIAGNOSTIC_DO_NOT_CITE` のサフィックスを付すべき。
- 再現可能性のため、本物の v14 評価は固定 commit / 乱数 seed / データ分割を保存すべき。

**Minor**
- m1. ear_mean のウィンドウが 300 frames 固定(gaze.py L185-187)— 60 FPS で 5 秒、30 FPS で 10 秒。FPS 依存。
- m2. `cos_yaw = max(..., 0.20)`(pose.py L155)の下限の根拠が不明、感度実験要。
- m3. blink threshold `ear_mean * 0.75` の root が固定マジックナンバー。

**Recommendation**: **Major Revision**(評価が整えば Accept 相当の方法論)

---

### Reviewer R2 — Domain Expert (Geometric Eye Modeling)

**専門領域**: 3D 視線推定の物理モデリング、pupil/iris 楕円幾何

**Strengths**
- Iris 楕円検出 → spherical eyeball intersection の流れは古典 model-based の正当系統(Wang 2018 / Wood 2014)。
- PnP(14 点)+ SVD フォールバックは妥当な防御線。
- Kappa を 5 点で**眼別**に校正する点は Pupil Labs / SR Research と一致する産業標準。
- AMS(Fitzgibbon)楕円フィット採用は、瞳孔径の安定性で OpenCV 既定の `fitEllipse` より優れる。

**Critical Gaps**(Major)

**G1. 虹彩楕円の 3D unprojection 未実装** ← **最重要**
- 現状(detect.py / gaze.py): `cv2.fitEllipseAMS` で楕円を取るが、**中心 (icx, icy) しか sphere intersection に渡していない**。
- 楕円のアスペクト比から虹彩面の法線(=視線方向)を直接復元できる(Świrski & Dodgson 2013, ETRA)。これは glint-free RGB の標準手法。
- 期待改善: 0.5-1.0°(特に大角度視線)。
- 実装規模: ~150 行(`detect.py` ellipse → 3D iris normal → camera-space gaze direction)。

**G2. 角膜屈折補正なし**
- 瞳孔/虹彩平面はアジ角膜により屈折を受け、見かけ位置と真位置が 0.3-0.8° ずれる(Dierkes 2019 ICCV, Pupil Labs `pye3d`)。
- v14 は角膜を無視して虹彩中心=球眼球表面上の点としているため、眼球モデル誤差の支配項。
- 実装: 角膜曲率半径 7.8mm 仮定の Snell 法則修正(`geometry.py` の sphere intersection 直後に挿入)。

**G3. 眼球が単純球(asphericity 無視)**
- 角膜部(前面) R≈7.8mm、強膜部(後面) R≈12mm — 球モデルでは虹彩~中心距離が固定 12.0mm として扱われるが、解剖学的には 13.5mm(角膜頂点~球中心)。
- v14 は `R_EYE_MM=12.0`(config.py L17)固定だが、calibration で `r_eye_mm in [10, 14]` の幅で最適化(L228)— 推定値が実眼球径よりも近視眼で大きく出るのは、この単純球モデルの吸収項。
- 改善: 角膜+強膜の 2 球モデル(Bennett-Rabbetts 簡易眼)。

**G4. Ocular Counter-Rolling(OCR) 無視**
- 頭部 roll に対し、眼球は反方向に 5-10% 回転する(VOR)。v14 の kappa は固定値、roll で kappa の見かけが変動するため大 roll で誤差。
- 出典: Otkhmezuri+ CVPR 2023 "Kappa Angle Regression with Ocular Counter-Rolling Awareness"。
- 改善: kappa を head roll の関数として補正(線形でも 0.3° 改善)。

**G5. IOD=90mm 固定**
- 個人 IOD は男性 64mm, 女性 62mm(瞳孔間距離 PD)+ outer canthi ~90mm 平均だが、SD は ±3mm。
- depth scale が ±3% ずれる → screen 距離 600mm で ±18mm → 注視点 ±0.3°。
- 改善: キャリブ中に IOD も同時推定(`calibrate.py` 拡張)。

**G6. 時間統合の欠如**
- per-frame で眼球モデルを毎回独立推定。Pupil Labs `pye3d` は数百フレームから 3D eye model を bundle 推定して収束させる。
- v14 は r_eye が一度キャリブで決まればその後固定なので部分的に時間統合済みだが、瞬時的な R_head / iris 楕円のノイズに弱い。

**Minor**
- m1. `EYELID_CORRECTION_GAIN=0.6` の根拠コメントはあるが、データ駆動の決定でなく経験則。
- m2. starburst の `rmin=4, rmax=26`(gaze.py L205)は固定。Z_mm 依存にすべき(近接時 r は大きい)。
- m3. `apply_kappa` が Ry @ Rx の固定順序(geometry.py L41-51)— OCR を入れる場合は Rz も挟む必要。

**Recommendation**: **Major Revision**

**最重要要求**: G1(虹彩楕円 3D unprojection)を最低限実装、G2(角膜屈折) or G4(OCR)のどちらかを ablation で報告。

---

### Reviewer R3 — Perspective (Appearance-based 派)

**専門領域**: CNN-based gaze, end-to-end learning

**主張(対抗)**
**「2024-2025 時点で『RGB only + 5 点キャリブ + 5°』は SOTA でも何でもない。calibration-free で MAGE=3.54° を達成している appearance-based を超えなければ意味がない。」**

**Constructive concerns**

**P1. キャリブコスト**
- v14: 5 点 fixation, 1.5 sec capture × 5 = 7.5 秒(+ 移動・閃光 1 秒 ×5)= **15 秒**(`config.py` L81-85)。
- L2CS-Net / MAGE: 0 秒。**キャリブコストを正当化する性能差が必要**。
- 反論可能性: v14 はユーザ依存パラメータ(r_eye, kappa)を明示的に出すため、HMD・assistive・医療では再キャリブ無しで day-to-day で持続するが、appearance-based は新ユーザに再学習が必要 — この trade-off を主張すべき。

**P2. ハイブリッド化の可能性**
- HybridGazeNet(2021): 幾何モデルで初期推定 → CNN で残差補正 → MPIIFaceGaze 4.0°。
- v14 のパイプライン出力(R_head, iris 楕円, sphere ray)を CNN の入力に渡すだけで容易にハイブリッド化できる。
- **これを実装しないなら**「Pure geometric」のラベルで売るしかないが、それは性能で負ける。

**P3. End-to-end debiasing**
- Appearance-based 系の現代 SOTA(MAGE, FBGS)は person-bias の debiasing が鍵。v14 の kappa はその debiasing を 5 点でやっているが、appearance-based は CNN feature の disentanglement で同等以上を達成。
- v14 が幾何で勝てるドメインは「キャリブ点が多い VR」か「医療(視覚的説明可能性)」に限定される。

**P4. 計算量**
- L2CS-Net: 1 forward pass per frame, GPU で 1-2ms。
- v14: MediaPipe(face) + starburst + RANSAC + AMS + PnP + L-BFGS-B(キャリブ時)。CPU 30 FPS は妥当だが、GPU 利用無し。
- メリット: 組み込み / Raspberry Pi 系で動く(L2CS-Net は不可)— "edge SOTA" としては勝てる。

**Recommendation**: **Reject** as "geometric SOTA"; **Conditional Accept** as "real-time, calibration-aware, edge-deployable, explainable model-based gaze for RGB webcam."

---

### Reviewer DA — Devil's Advocate

**役割**: SOTA 主張への最強反論

**Position**: **v14 は SOTA ではない。RGB 幾何モデルにおける現実的最善でもない。**

**反論 1: 角度誤差の上限が原理的に高い**
- 角膜反射(PCCR)無し、楕円 3D unprojection 無し、屈折補正無しでは、幾何モデルの理論限界が ~3-4°(Wang 2018 解析)。
- v14 は更に虹彩中心のみ使用で 3D 復元せず → **理論限界 ~5°**。
- これは MAGE(3.54° calibration-free)に既に負けている → **SOTA を主張する物理的余地が無い**。

**反論 2: 「キャリブ付き SOTA」も成立しない**
- Pupil Labs `pye3d`(オープンソース、glint-free RGB)が既に 3D eyeball + cornea refraction + temporal bundle で 1.5-2°(near-eye)。
- v14 はそれより簡単なモデルで、リモートウェブカメラ条件と near-eye 条件は違うが、**「同じ条件で SOTA」を主張するには pye3d を再実装するか超える必要**。

**反論 3: 評価データの欠如**
- v14 の MPIIGaze / MPIIFaceGaze 数値が提示できない時点で SOTA 主張は空虚。
- v11 LOO=5.55° の延長と仮定すれば v14 もせいぜい 4.5-5°、これは 2017 年の Full-face CNN(4.8°)同等。**8 年前の SOTA 相当**。

**反論 4: 「幾何モデル SOTA」というカテゴリ自体が陳腐化**
- 2024-2025 の論文で純幾何モデルが MPIIFaceGaze を競っていない。すべて appearance か hybrid。
- v14 を売り出すなら "geometric SOTA" ではなく:
  - "Real-time CPU-only gaze for edge devices" / "Explainable model-based gaze" / "Per-user persistent calibration" のいずれかに pivot すべき。

**反論への余地(著者へ)**
- 幾何モデルが appearance に勝てる**ドメイン**を明示せよ(=新規ユーザ・低データ環境・解釈可能性要求・組み込みハードウェア)。
- 「制約条件付き SOTA」を定義し、その制約下では数値で勝つことを示せ。

**Recommendation**: **Reject** unless main contribution claim is reframed.

---

## Phase 2 — Editorial Decision & Revision Roadmap

### Editorial Decision: **Major Revision**

**Rationale(EIC 統合判定)**
- 実装は堅実、要素技術の選択は妥当で再現可能性が高い。
- ただし "SOTA" の主張は現状の評価とモデルの設計余地に対して overclaim。
- 救済路は (a) "constrained SOTA" への主張の再定義、(b) 不足特徴量の追加実装と ablation、(c) 評価プロトコルの厳密化。

### v14 が SOTA(または constrained SOTA)になるための条件

| 条件 | 重要度 | 現状 | 必要アクション |
|---|---|---|---|
| **C1. 反証可能な評価** | ★★★ | 未整備 | MPIIGaze / MPIIFaceGaze cross-person, ablation, paired test |
| **C2. 虹彩楕円 3D unprojection** | ★★★ | 中心のみ使用 | Świrski 2013 を実装 |
| **C3. 角膜屈折補正** | ★★ | 無し | Dierkes 2019 / pye3d 流の Snell 補正 |
| **C4. OCR(roll 連動 kappa)** | ★★ | 無し | Otkhmezuri 2023 流の roll-dependent kappa |
| **C5. 個人 IOD 推定** | ★★ | 90mm 固定 | キャリブで同時推定 |
| **C6. Hybrid CNN 残差** | ★ | 無し | HybridGazeNet 流 |
| **C7. 時間統合(bundle)** | ★ | per-frame | 数百フレームの r_eye / kappa bundle |
| **C8. Saccade gating** | ★ | OEF のみ | I-VT で fixation / saccade 分離 |

---

### Revision Roadmap — 不足特徴量の優先順位つき探索結果

#### 優先度 ★★★(必須・高 ROI)

##### F1. **虹彩楕円の 3D unprojection** — 推定改善 0.5-1.0°
- **出典**: Świrski & Dodgson 2013 ETRA "A fully-automatic, temporal approach to single camera, glint-free 3D eye model fitting"
- **理論**: 虹彩は 3D 円(半径 6mm)、画像上は楕円。楕円のアスペクト比と長軸角度から 3D 法線が 2 解の曖昧性付きで決定。眼球モデル(球中心の予想)で曖昧性を解く。
- **v14 への組み込み**:
  - `detect.py`: 現状 `_fit_ellipse_ams` の結果(center, axes, angle)を返している → axes と angle をそのまま下流に渡す
  - `geometry.py iris_sphere_gaze`: 現在 iris center pixel のみで sphere intersect → 楕円法線で iris 平面の 3D 姿勢を再構成し直接 gaze direction にする
  - 約 150-200 行追加
- **ablation 効果予測**: 大角視線(±25° 以上)で 1-1.5°、中央視線で 0.3°

##### F2. **MPIIGaze / MPIIFaceGaze person-independent 評価の整備**
- **現状**: `eval_gaze.py` に v14 向け end-to-end モード `--mode mpii --version v14` は既に実装済み(L797-804)。ただし未実行 — リポジトリには diagnostic-only CSV しか無い。
- **必要**:
  - (a) `eval_gaze.py --mode mpii --version v14 --dataset C:/Users/mtaku/datasets/MPIIGaze/MPIIGaze --width 1280 --height 720` を実行し、`mpii_eval_original.csv`(全 frames)を生成
  - (b) MPIIFaceGaze normalized(`.label` files)でも同様
  - (c) LOPO(Leave-One-Person-Out)で 15 名平均±SD を出す
  - (d) 既存の diagnostic CSV(`mpii_sphere_eval.csv`, 17-row `mpii_eval_original.csv`)を `_DIAGNOSTIC_DO_NOT_CITE` リネームまたは削除して混同を回避
- **比較対象**: L2CS-Net(3.92°), MAGE(3.54°), Full-face CNN(4.8°), Wang 2018 model-based(5-6°)
- **統計**: paired t-test, 95% CI, Bland-Altman で Tobii 5 との比較

#### 優先度 ★★(中 ROI)

##### F3. **角膜屈折補正(Snell)** — 推定改善 0.3-0.8°
- **出典**: Dierkes+ 2019 ICCV / Pupil Labs `pye3d`
- **モデル**:
  - 角膜曲率半径 7.8mm(平均)、屈折率 1.3375(房水)
  - 虹彩の見かけ位置 → 角膜表面での屈折を逆算 → 真の虹彩位置
- **実装**:
  - `geometry.py iris_sphere_gaze` 内、sphere intersection 後に Snell 法則 1 段
  - ~50 行
- **依存**: F1 と組み合わせると効果倍増(楕円法線の歪みが補正される)

##### F4. **個人 IOD のキャリブ時同時推定** — 推定改善 0.2-0.3°
- **モデル**: `calibrate.py _estimate_params_joint` のパラメータベクトルに `iod_mm` を追加
- **bounds**: `[(80, 100), ...]`
- **効果**: depth scale 誤差 ±3% 除去、画面距離換算で ±18mm 解消

##### F5. **Ocular Counter-Rolling (OCR)** — 推定改善 0.3-0.7°(head roll 大時)
- **出典**: Otkhmezuri+ CVPR 2023
- **モデル**: `apply_kappa` を `apply_kappa_with_ocr(gl, ky, kp, head_roll_deg)` に置換
  - kappa を head roll の sin に比例して回転
  - 経験的係数 ~0.08(VOR の比例係数)
- **実装**: `geometry.py` apply_kappa 拡張(~20 行)

#### 優先度 ★(低 ROI / 長期)

##### F6. **Hybrid CNN 残差補正** — 推定改善 0.5-1.5°
- **出典**: HybridGazeNet 2021
- **方式**: v14 の sphere ray を初期推定として CNN(small ResNet)が残差(δyaw, δpitch)を予測
- **コスト**: 訓練データ(MPIIFaceGaze 14 名)、GPU、~2 週間の開発
- **ROI**: 大きいが純幾何主張から外れる

##### F7. **時間統合 bundle adjustment** — 推定改善 0.2-0.4°
- **出典**: Pupil Labs `pye3d`(ソース公開)
- **方式**: 直近 300 frames の r_eye / kappa / iris 楕円をまとめて非線形最適化
- **コスト**: 計算量増、~1 週間

##### F8. **Saccade gating** — 主観 UX 改善
- **出典**: Salvucci & Goldberg 2000 I-VT
- **方式**: 連続 2 frame の角速度 > 200°/s → サッカード(OEF を bypass、最新値そのまま)、< 30°/s → fixation(強い smoothing)
- **コスト**: ~50 行

---

### 推奨実装順序(2 週間スプリント想定)

| Sprint | 内容 | 期待効果 |
|---|---|---|
| **Sprint 1** (Week 1) | F2 評価セット整備 + 現状ベースライン確定 | v14 の正確な数値把握 |
| **Sprint 2** (Week 2) | F1 虹彩楕円 3D unprojection 実装 + ablation | -0.5~1.0° |
| **Sprint 3** (Week 3) | F3 角膜屈折補正 + F4 IOD 同時推定 | -0.5~1.0° |
| **Sprint 4** (Week 4) | F5 OCR 補正 + F8 Saccade gating + 統計検定 + 論文化 | -0.3~0.7° + UX |

**到達予測**: 現 v14 ベース ~5°(*v11 LOO 5.55° からの推定値、Sprint 1 の F2 評価で要検証*)→ 改修後 **3.0-3.5°** → MAGE(3.54°)に並ぶ "RGB-only model-based constrained-SOTA" を主張可能。

**重要な caveat**: 上記 5° ベースラインは v11 の JSONL LOO 数値からの外挿であり、v14 の実測値ではない。Sprint 1 で `eval_gaze.py --mode mpii --version v14` の clean run が必要 — diagnostic CSV(18.67°)とは別物。

---

## Final Verdict

**v14 は現時点で「幾何学モデルとしての SOTA」とは言えない**。理由は以下 3 点:

1. **引用可能な評価が未提示** — リポジトリの 2 つの MPIIGaze 評価 CSV はそれぞれ diagnostic-only(`mpii_sphere_eval.csv` 18.67°、視覚瞳孔 vs 幾何虹彩中心の系統ずれにより著者自身が "do not cite" と明示)と統計的無意味(`mpii_eval_original.csv` 17 frames)。**v14 の clean な MPIIGaze/MPIIFaceGaze person-independent 数値はゼロ** → 主張が反証不能。
2. **モデルの完成度** — 楕円 3D unprojection・角膜屈折・OCR・asphericity が未実装。これらは "geometric SOTA" を名乗る最低条件である(Świrski 2013, Dierkes 2019, pye3d を見れば明白)。
3. **SOTA カテゴリの陳腐化** — 2024-2025 は appearance-based(MAGE=3.54° calibration-free)が支配。純幾何で総合 SOTA は原理的に困難。

**ただし救済路はある**:
- 主張を **"constrained SOTA(RGB-only, edge-deployable, explainable, per-user persistent calibration)"** に再定義
- F1〜F5 の追加実装(特に F1 楕円 3D unprojection が単独で最大効果)
- MPIIGaze / MPIIFaceGaze での厳密評価

この 4 週間ロードマップを完遂すれば、UIST/ETRA short での "RGB webcam, real-time, explainable, sub-4° gaze tracker" として通用する主張に到達できる。

---

## 参考文献(取得済み URL/出典)

- Świrski, L., & Dodgson, N. (2013). "A fully-automatic, temporal approach to single camera, glint-free 3D eye model fitting." ETRA.
- Dierkes, K., Kassner, M., & Bulling, A. (2019). "A fast approach to refraction-aware eye-model fitting and gaze prediction." ICCV.
- Wang, K., & Ji, Q. (2018). "Real time eye gaze tracking with 3D deformable eye-face model." ICCV.
- Wood, E., et al. (2014). "EyeTab: Model-based gaze estimation on unmodified tablet computers." ETRA.
- Otkhmezuri, A., et al. (2023). "Kappa Angle Regression with Ocular Counter-Rolling Awareness for Gaze Estimation." CVPR.
- Abdelrahman, A. A., et al. (2022). "L2CS-Net: Fine-Grained Gaze Estimation in Unconstrained Environments." arXiv:2203.03339.
- HybridGazeNet (2021). arXiv:2111.11691.
- Casiez, G., Roussel, N., & Vogel, D. (2012). "1€ filter: a simple speed-based low-pass filter for noisy input in interactive systems." CHI.
- Salvucci, D. D., & Goldberg, J. H. (2000). "Identifying fixations and saccades in eye-tracking protocols." ETRA.
- Mestre, C., et al. (2023). "Validation of the Tobii Eye Tracker 5 in head-stabilized conditions." (RMSE 0.9°)
- Frontiers Neuroscience (2024). "Validation of a webcam-based eye tracking solution."
- Papers With Code, MPIIFaceGaze leaderboard (accessed 2026-06-09): MAGE=3.54°, RTACM-Net=3.72°, L2CS-Net=3.92°, RAGE-net=4.08°.
- Pupil Labs `pye3d` open-source implementation: https://github.com/pupil-labs/pye3d-detector

---

**End of Review Report**
*Generated under academic-paper-reviewer v1.10.0 full mode, 5-reviewer panel.*
