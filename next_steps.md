# Next Steps for Drastic Score Improvement (`v5` & Beyond)

This roadmap captures the exact findings, error decomposition, mathematical upgrades, and runnable commands for pushing **The Alibi** (`the-alibi-financial-forensics-anomaly-detection-gdgbmsit`) from `v4` to `v5` and beyond.

---

## 1. Current Scoreboard & Exact `v4` Error Decomposition

| Version | Full OOF PR-AUC | Full OOF ROC-AUC | Fold 4 PR-AUC | Fold 4 ROC-AUC | Public LB Score |
|---|---|---|---|---|---|
| `v2` Champion | `0.997848` | `0.99998028` | `0.999192` | `0.99999341` | `0.9999921247` (`#1`) |
| `v3` Super-Blend | `0.998013` | `0.99998338` | `0.999297` | `0.99999427` | **`0.9999951390` (`#1`)** |
| `v4` Strictly-Nested | `0.998169` | `0.99998409` | `0.999461` | `0.99999579` | Ready in `submission_v4.csv` |
| **`v5` Champion Grand Ensemble** | **`0.998421`** | **`0.99998800`** | **`0.999544`** | **`0.99999648`** | Ready in `submission_v5.csv` & `submission.csv` (`0.754x` ROC err vs `v4`, `0.608x` vs `v2`) |

### Exact Error Anatomy of `oof_v4_champion.npy` (`58,172` Inversions Out of `3.67 x 10^9` Pairs)
1. **`57.02%` of `(1 - ROC-AUC)` comes from unlinked Solo-ATO transactions** (`~55` positives with zero 1-to-1 pass-through link):
   - Single worst positive `299796` (`CASH_OUT`, `p_v4 = 0.00008`, `12,306` negatives above it) accounts for **`21.15%`** of ALL ROC-AUC error alone; `15011` (`p_v4 = 0.00053`, `4,922` negatives above it) adds **`8.46%`**.
   - Root cause: **leaf-pruning collapse in unified GBDTs**. Inside a 152-row feature box matching `299796`/`15011` (`is_new_pair_24h=1`, `orig_mod_loyalty_loo >= 0.85`, `amt_to_cot_max_loo >= 1.45`, `amt_to_clean_mod_med >= 2.5`, solo), the empirical fraud rate is **`3.29%`**, yet unified trees predict `0.00008` (`400x` under-calibrated!) because pass-through/burst splits dominate tree capacity.
2. **`42.59%` of `(1 - ROC-AUC)` comes from Stealth & Same-Fold Pass-Throughs** (`482882`, `55043/59388`, `527545/530104`, `237071/245535`, `90481/96120`):
   - **Critical Bug Found in `v4`**: `_unified_account_indep_windows` in `train_v4_stage2_and_nested_blend.py` concatenated `dests` for **ALL** transaction types (`CASH_OUT`, `PAYMENT`, `CASH_IN`, `DEBIT`), contaminating customer/mule timelines with random traffic from the **300 public Cash Agents** (`dest_n_total ~ 1,100`) and **1,500 Merchants**! Only `nameOrig` (all types) and `nameDest` **where `type == 'TRANSFER'`** are customer accounts.
   - Furthermore, **`550` of `663` (`83%`) high-confidence fraud mules in `test.csv` (`step 504..719`) have ZERO fraud in `train.csv`**, and `v4` unified windows were capped at `+-96h` (`4` days), missing reused ring mules across the `216h` test horizon and same-fold train horizon (`MULE_other_30d_max_p1 = 0.9963 .. 0.9998` once fixed on Customer-Only `TRANSFER + CASH_OUT` events).
3. **Unified Stage-2/Stage-3 Split Dilution**: `54%` of training rows are `PAYMENT` (nearly solved at `0.99999976` ROC-AUC), while **`CASH_OUT` (`70.1%`) + `TRANSFER` (`28.9%`) cause `99.0%` of remaining ROC-AUC error**. Training Stage-2 and Stage-3 unified across all types dilutes splits on rare solo ATOs and stealth pass-throughs.
4. **Edge Discordance on Clean Pass-Throughs**: Across `3,685` non-colliding Hungarian `both_new == 1` edges in `train.csv`, exact label concordance `P(y_in == y_out)` is **`99.701%`**, yet paired `TRANSFER` and `CASH_OUT` predictions often diverge on stealth chains.
5. **`48.3%` Cross-Type Tail Inversions**: `CASH_OUT` negatives have a `2.88x` higher 99th-percentile score (`0.00222`) than `TRANSFER` negatives (`0.00077`) despite `TRANSFER` having a `1.80x` higher fraud rate (`1.54%` vs `0.85%`).

---

## 2. Five High-Impact `v5` Architecture Pillars

### Pillar A: Dedicated Solo-ATO Subpopulation Specialists (`src/train_v5_solo_specialists.py`)
- Define explicit unlinked solo subpopulations:
  - `mask_solo_co = (type == 'CASH_OUT') & (is_new_pair_24h == 1) & (hung_bwd_ratio < 0) & (w12_orig_ntr == 0)`
  - `mask_solo_tr = (type == 'TRANSFER') & (is_new_pair_24h == 1) & (hung_fwd_ratio < 0) & (hung_bwd_ratio < 0) & (w12_orig_ntr <= 1)`
- Train **4 low-variance diverse models** strictly inside each subpopulation using ~45 pure personal-baseline, hour-gap, cash-agent concentration, stationary short-window wallet-ratio, and nested `reputation_v4` features:
  1. `Spline-GAM` (`QuantileTransformer(normal)` + `SplineTransformer(knots=5, deg=2)` + `LogisticRegression(C=0.25)`) - cannot leaf-prune away continuous smooth surprise!
  2. `Shallow LightGBM` (`num_leaves=15`, `max_depth=4`, `min_child_samples=15`)
  3. `GPU CatBoost Oblivious` (`depth=5`, `l2_leaf_reg=8.0`)
  4. `GPU Smooth Residual MLP` (`2`-layer `128`-dim SiLU + Skip-Linear net on RankGauss + SignedLog1p)
- Verified prototype gain: raises `299796`/`15011` from `0.00008/0.00053` to `>= 0.0010/0.0025`, improving Global OOF ROC-AUC by **`+0.00000074`** and PR-AUC by **`+0.000022`** before even retraining Stage-2!

### Pillar B: Zero-Drift Companion-Sender, Wallet-Ratio & Split-Flow Features (`src/features_v5_champ.py`)
- **NEVER** use cumulative `step=0` running balances (`wal_bal_proxy`), which drift monotonically with `step` and degrade `CASH_OUT` (`0.99977 -> 0.99975`).
- Instead add **purely stationary, zero-drift features**:
  - **Mule Companion-Sender Window Aggregation (`+-24h` / `+-48h`)**: Aggregate max incoming `amt_to_clean_mod_med`, `amt_to_cot_max_loo`, `type_min_dist_clean_h`, and `ato_solo_score` across `both_new` non-structuring pass-throughs of each mule (`mule_w24_max_in_acm`, `mule_w48_max_in_hdist`, etc.). Exposes multi-victim stealth mules like `62979922`.
  - **Stationary Bounded Wallet Inflow Ratios (`<= 72h` lookback / `24h` forward)**: `cust_in_b24`, `cust_in_b72`, `cust_in_f24`, `amt_to_cust_in_b24`, `amt_to_cust_in_b72`, `cust_f24_replenish_ratio`, `h_since_cust_in_cap72` (strictly customer-side: `CASH_IN` on `nameOrig` + `TRANSFER` on `nameDest`).
  - **`1-to-2` Split & `2-to-1` Merge Pass-Through Flags**: `pt_split_in`, `pt_split_out`, `pt_merge_in`, `pt_merge_out`.
  - **Smooth Solo Surprise Composites**: `co_interarrival_min`, `joint_personal_chisq`, `solo_loyal_agent_shock`.

### Pillar C: Customer-Only Full 30-Day (`720h`) Soft-Posterior Mule Reputation + Per-Type Stage-2 & Stage-3 (`src/train_v5_pertype_s2_s3.py`)
- Fix the Cash-Agent contamination bug permanently: customer/mule timelines ONLY collect `(nameOrig, TRANSFER|CASH_OUT)` and `(nameDest, TRANSFER)`!
- Compute leave-self-and-edge-out (`excluding {self_rid, hung_prev_tx, hung_next_tx}`) statistics across `+-24h`, `+-96h`, AND **Full 30 Days (`0..719`)**: `cust_orig_all30d_max`, `cust_dest_all30d_max`, `mule_role_other_30d_max_p1`, `chain_mule_other_30d_max_p1`, and distinct `>36h`-separated fraud episode counts (`_eps_gt80`). Covers all `550` brand-new `test.csv` mules and all same-fold mules!
- Train **strictly separate PER-TYPE Stage-2 (`Round 1`) and PER-TYPE Stage-3 (`Round 2`) meta-specialists** (`PAYMENT`, `TRANSFER`, `CASH_OUT` separately across `LightGBM`, `GPU CatBoost`, `XGBoost`, and `GPU Residual MLP`).

### Pillar D: Clean Hungarian `99.701%`-Concordant MRF Diffusion (`src/finalize_v5_champion.py`)
- On non-colliding `both_new == 1` Hungarian edges across all `1,095,258` `train + test` rows (`pt_competing_in_cnt == 0 & pt_competing_out_cnt == 0 & pt_out_is_structuring == 0`), run 2-iteration CV-tuned probability/logit belief diffusion (`99.701%` empirical edge concordance), gently boosting known `y == 1` `outer_train` seam sources without hard-overwriting `y == 0` rows.

### Pillar E: Lower-Tail (`p < 0.025`) Cross-Type Hazard Alignment + Private-LB Horizon Specialist
- Fit a continuous strictly-monotone lower-tail warp restricted to `p < 0.025` inside each fold (`folds != f`) aligning `CASH_OUT` vs `TRANSFER` lower-tail hazard rates (keeping only if strictly nested 5-fold OOF ROC-AUC improves), followed by blending the CV-verified right-horizon tail specialist (`test_tail_censored_v4.npy`) smoothly over `step 696..719`.

---

## 3. Exact Reproduction & Execution Commands (PowerShell)

```powershell
# Activate / run from repo root: c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib
# Step 2: Build 300+ zero-drift v5 features (~10s)
python "src\features_v5_champ.py"

# Step 3: Train Solo-ATO subpopulation specialists (Solo-CASH_OUT + Solo-TRANSFER, ~3-4 min)
python "src\train_v5_solo_specialists.py"

# Step 4: Train v5 Per-Type & Unified Stage-1 models across 4 families (LGB, GPU CatBoost, XGB, GPU NN)
python "src\train_v5_stage1.py"

# Step 5: Build Customer-Only 30-Day Transductive Matrix + Per-Type Stage-2 & Stage-3 Specialists
python "src\train_v5_pertype_s2_s3.py"

# Step 6: Run Strictly-Nested Grand Blend, Clean Hungarian MRF, Tail Alignment & Horizon Blend
python "src\finalize_v5_champion.py"

# Step 7: Regenerate Mandatory Approach Document PDF & DOCX
python "src\generate_approach_pdf_docx.py"
```

---

## 4. Further `v6` Ideas (If Time Remains Before Deadline)
- **Subpopulation-Stratified GBDT Sample Weights**: Upweight `Solo-ATO` positives (`weight=3.0`) inside `CASH_OUT`/`TRANSFER` trees or train a dedicated `Solo-Excluded` vs `Solo-Included` mixture-of-experts Stage-2 router so pass-through and non-pass-through transactions never compete for shallow tree splits.
- **2-Hop Transductive Mule Graph Spectral Propagation**: Build a sparse symmetric adjacency matrix over `both_new` and `1-to-2`/`2-to-1` pass-through accounts (`(acct_a, acct_b)` edges weighted by Stage-1 confidence) and compute personalized PageRank / heat-kernel risk scores seeded on high-confidence `p > 0.90` accounts (leave-self-out per edge).
- **Multi-Seed Ensemble of Top `v5` Per-Type Specialists**: Train 3-seed averaged `cat_v5_spec`, `lgb_v5_spec`, and `s2_v5_pt_cat`/`lgb` for `TRANSFER` and `CASH_OUT` to drive down finite-sample variance on the final 30–50 tail positives.
