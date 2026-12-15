# The Alibi: Financial Forensics Anomaly Detection — Approach Document

## 1. Executive Summary & Forensic Findings
Across 1,095,258 simulated mobile-money transactions over 30 days (767,230 train rows in `step 0..503`; 328,028 test rows in `step 504..719`; 0.6252% fraud rate across 17,834 persistent accounts), raw transaction columns achieve just `0.0733` PR-AUC. Reverse-engineering account histories revealed five structural invariants:
- **Zero-Fraud Context Channels**: `CASH_IN` and `DEBIT` have strictly `0.000%` fraud, providing uncontaminated anchors for active hours, favourite merchants (`PAYMENT + DEBIT`), and favourite cash agents (`CASH_OUT + CASH_IN`).
- **Ephemeral & Sink Mules**: Accounts with `n_total <= 6` in the 30-day graph are `100%` dedicated fraud mules.
- **Multi-Modal Counterparty Loyalty ("The Alibi")**: Co-occurring transactions with repeat counterparties spanning `> 24` hours (`pair_undir_span > 24`) separate legitimate habits from one-off fraud probes/cash-outs.
- **Cadence Separation of Look-Alikes**: Payroll runs pack `15–30` transfers into `2–3` midday business hours with zero downstream mule cash-outs, whereas Structuring spaces `1–3` transfers/hour over `12–28` hours with low amount CV and partial mule recipients. Testing bursts pair `< $12` micro-probes with `> $55` hits.
- **Right-Horizon Censoring at `step = 719`**: Explicitly modeling censored downstream pass-throughs in the final 24 hours (`step 696..719`) yields **+0.00546 PR-AUC** (`0.98712 -> 0.99258`) on tail hours.

## 2. Validation Strategy
5-Block Contiguous Chronological CV (`Fold 0: 0..100` through `Fold 4: 404..503` pure future holdout), excluding `id`, raw `step`, and raw account IDs, using Leave-One-Out (LOO) Clean-Alibi personal baselines and strictly out-of-fold Stage-2 belief propagation.

## 3. Feature Engineering & Model Architecture
- **232 Stage-1 Forensic Features** (`src/features_v2.py`): LOO clean modality baselines (Merchant, P2P, Cash-Agent), wrapped circular hour distance & exact clean active-hour support distance, `O(N)` `searchsorted` multi-scale velocity/cadence windows, greedy 1-to-1 bipartite pass-through matching, 12h split-flow conservation, and 5-hop bilateral upstream/downstream anomaly propagation.
- **4-Family Stage-1 Diversity**: Unified + Per-Type Specialist models across **LightGBM**, **XGBoost**, **GPU CatBoost Oblivious Trees**, and a **GPU PyTorch SwiGLU Tabular ResNet** (Rank-Gauss scaled).
- **Stage-2 Graph Belief Meta-Stack** (`src/train_stage2_graph_ensemble.py` + `src/optimize_precision_blend.py`): Propagates Stage-1 OOF beliefs across pass-through chains and leave-self-out account episodes (`107` meta-features), trained with LightGBM, XGBoost, and CatBoost meta-learners + L-BFGS-B type-conditional blending + smooth right-horizon censoring correction (`src/train_tail_censored_lgb.py`).

## 4. Final CV Results
- **Full 5-Block OOF**: **0.997848 PR-AUC** | **0.9999803 ROC-AUC** (`PAYMENT`: `0.99996`, `TRANSFER`: `0.99825`, `CASH_OUT`: `0.99188`)
- **Pure Future Holdout (`Fold 4`)**: **0.999192 PR-AUC** | **0.9999934 ROC-AUC**

## v3 Upgrades & Final Results

- **v2 Public LB:** `0.9999921247` (ROC-AUC, #1 at submission time).
- **v3 Public LB:** **`0.9999951390`** (ROC-AUC, #1 — `38.3%` Public LB error reduction vs `v2`; local OOF PR-AUC `0.998013`, OOF ROC-AUC `0.9999834`, Fold 4 ROC-AUC `0.9999943`).
- **What changed in v3:** nested leak-free confirmed-mule reputation + seam label propagation (261 features); leave-one-out counterparty loyalty; type-specific clean-hour gap significance; `scale_pos_weight` tail-recall models blended in probability space; 2-seed 100%-train retraining for test; per-type L2-regularised L-BFGS-B super-blend; right-horizon censoring blend on `step 696..719`.

## v4 Upgrades & Strictly-Nested Championship Results

- **v4 Strictly-Nested Grand Ensemble (`Strict-Pure-v4`, zero multi-generation meta-reuse optimism):**
  - **Full OOF PR-AUC:** **`0.998169`** (Mean 5-Block PR-AUC: **`0.998024`**; `PAYMENT`: `0.999933`, `TRANSFER`: `0.998718`, `CASH_OUT`: `0.992359` — beats `v3` on every transaction type).
  - **Full OOF ROC-AUC:** **`0.99998409`** (`19.4%` error reduction vs `v2`, beats `v2` on 5/5 folds and `v3` on 4/5 folds).
  - **Pure Future Holdout (`Fold 4`):** **`0.999461` PR-AUC** (`23.3%` error reduction vs `v3`) | **`0.99999579` ROC-AUC** (`26.4%` error reduction vs `v3`, `36.1%` vs `v2`).
  - **v4 Right-Horizon Censored Specialist (`step 696..719`):** **`0.994565` PR-AUC** / **`0.999948` ROC-AUC** on truncated Fold 4 tail (up from `0.99258` in `v2` and `0.99118` uncensored).
- **Key v4 Forensic & Architectural Additions (305 Stage-1 Features + 2-Round Unified Belief):**
  - **Leave-One-Episode-Out (`LOEO`, excluding `+-30h`) & Episode-Clustered Mule History** (`src/features_v4.py`, `src/reputation_v4.py`): Separates multi-campaign ring mules (`>= 2` distinct `>36h`-separated episodes) from citizens compromised in a single historical episode, plus root-sender vs intermediate-mule reputation.
  - **Exact Per-Account Hungarian Min-Cost Assignment & Collision Disambiguation**: Solves exact 1-to-1 bipartite pass-through matching (`linear_sum_assignment`), adding competing-inflow collision counts (`pt_competing_in_cnt`, `comp_in_max_p1`) and outgoing structuring-burst flags (`pt_out_is_structuring`).
  - **Cash-Agent Concentration, Shrunk Log-Amount Z-Scores & Burst-Deadzone Features**: Models clean cash-agent loyalty (`CASH_IN + CASH_OUT`) and isolates normal victim daytime payments inside `(12.02, 52.0)` during testing bursts.
  - **GPU Dual-Stream SwiGLU Tabular Net (`src/train_nn_v4.py`) + Full v4 GBDT Suite**: Combines Rank-Gauss + Signed-Log1p inputs with skip-linear log-odds (`0.99591` OOF PR-AUC / `0.9999558` OOF ROC-AUC — `66.5%` neural ROC-AUC error reduction vs `nn_v2`) alongside `v4` LightGBM, GPU CatBoost, and XGBoost.
  - **Unified-Account 2-Round Belief Propagation (`src/train_v4_stage2_and_nested_blend.py`, `src/optimize_v4_nested_final.py`)**: Propagates fraud beliefs across unified account timelines (`nameOrig == a OR nameDest == a`, resolving role-alternating mule blindness) over two rounds (`S2 -> S3`), combined via strictly nested out-of-fold L2-regularised L-BFGS-B weights.

## v5 Championship Architecture & Results

- **`v5` Championship Grand Ensemble (31 Strictly-OOF Pillars + Solo-ATO Anchor + Clean Hungarian MRF):**
  - **Full OOF PR-AUC:** **`0.998421`** (Mean 5-Block PR-AUC: **`0.998308`**; `PAYMENT`: `0.999957`, `TRANSFER`: `0.998804`, `CASH_OUT`: **`0.993598`** — beats `v4` on all 5 chronological folds).
  - **Full OOF ROC-AUC:** **`0.99998800`** (`0.754x` error vs `v4` (`24.6%` cut), `0.722x` vs `v3` (`27.8%` cut), `0.608x` vs `v2` (`39.2%` cut); beats `v4` on all 5 folds).
  - **Pure Future Holdout (`Fold 4`):** **`0.999544` PR-AUC** | **`0.99999648` ROC-AUC** (`38.5%` Fold-4 ROC-AUC error cut vs `v3`).
- **Key `v5` Breakthroughs:**
  - **Zero-Drift Stationary Feature Engine (`src/features_v5_champ.py`, 326 Stage-1 features with `reputation_v4`)**: Companion-sender `+-24h`/`+-48h` anomaly windows across `both_new` mules, bounded `<= 72h` customer inflow wallet ratios, `1-to-2` split and `2-to-1` merge pass-through conservation flags, and smooth solo surprise composites.
  - **Solo-ATO Subpopulation Specialists (`src/train_v5_solo_specialists.py`)**: `Spline-GAM`, Shallow LightGBM, GPU CatBoost Oblivious Depth-5, and GPU Residual MLP eliminate GBDT leaf-pruning collapse on unlinked solo ATOs (`Solo-CASH_OUT` sub-ROC `0.98975 -> 0.99387`), boosting Stage A (`0.998236 / 0.99998475`) to **`0.998333 PR-AUC / 0.99998726 ROC-AUC`**.
  - **Customer-Only 30-Day (`720h`) Transductive Reputation & Per-Type Stage-2/Stage-3 (`src/train_v5_pertype_s2_s3.py`)**: Fixes Cash-Agent/Merchant timeline contamination (`300` Cash Agents, `1,500` Merchants) and trains separate `LightGBM`, `GPU CatBoost`, `XGBoost`, and `GPU ResMLP` meta-specialists per type (`s2_v5_pt_lgb` reaches **`0.99998531` ROC-AUC** and `s2_v5_pt_cat` reaches **`0.998170` PR-AUC** as single models).
  - **Clean Hungarian `99.701%`-Concordant MRF Diffusion (`src/finalize_v5_champion.py`)**: Propagates predictions across non-colliding `both_new` Hungarian edges (`0.998333 / 0.99998726 -> 0.998421 / 0.99998800`), finished with the CV-verified right-horizon tail specialist blend on `step 696..719` (`submission_v5.csv` / `submission.csv`).
