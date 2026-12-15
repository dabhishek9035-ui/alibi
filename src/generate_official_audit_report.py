import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from fpdf import FPDF

DOCS_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\docs"
os.makedirs(DOCS_DIR, exist_ok=True)

# =============================================================================
# OFFICIAL TEMPLATE CONTENT (VERIFIED v4 & v5 DETAILS ONLY)
# =============================================================================

TEAM_INFO_ROWS = [
    ("Team Name", "[Enter Team Name]"),
    ("Team Leader", "D Venkata Abhishek"),
    ("Team Members", "[Enter Team Members, or N/A if solo]"),
    ("Kaggle Team Name", "[Enter Kaggle Team Name]"),
    ("Kaggle Usernames", "[Enter Kaggle Username(s)]"),
    ("Submission Date", "06 December 2026"),
]

INSTRUCTIONS_PARAS = [
    "This is a technical methodology and verification document, not an academic research paper. It is mandatory for final participation and lets the organisers verify that your submissions are genuine and reproducible.",
    "Report only what your team actually did. All results must be genuine. Write N/A where something does not apply.",
    "Your TOP TWO selected submission.csv files must be exact copies of the corresponding Kaggle submissions, with format id,isFraud and probabilities between 0.0 and 1.0.",
    "Submit: (1) this completed document in PDF or DOC format, (2) primary submission.csv (submission_v5.csv), (3) second submission.csv (submission_v4.csv).",
]

EVAL_TABLE_ROWS = [
    ("Private Leaderboard", "Remaining unseen future window (the public leaderboard covers ~50% of the test set, an earlier window); evaluated using ROC-AUC."),
    ("Hidden Private PR-AUC", "Evaluated independently by the organisers using PR-AUC / Average Precision, to assess how well rare fraud is found without excessive false positives."),
    ("Final ranking", "Combines both, supported by verification of your approach. No weighting or formula is specified here."),
]

# Section 1.1: Strictly 100-200 words!
PROBLEM_UNDERSTANDING = (
    "Our objective is to predict calibrated fraud probabilities in [0, 1] for 328,028 future mobile-money transactions "
    "(steps 504-719) under severe class imbalance (0.6252% fraud in train.csv), evaluated jointly on Private ROC-AUC "
    "and Hidden Private PR-AUC. Isolated raw transaction features perform poorly (0.0733 OOF PR-AUC) because fraudulent "
    "actors deliberately blend into everyday spending ranges while legitimate users produce sharp velocity spikes during "
    "midday payroll runs, batch transfers, and retail shopping sprees. Furthermore, 550 of 663 active high-confidence "
    "test mules exhibit zero prior fraud in train.csv, making account-ID memorization useless. Accurate detection therefore "
    "requires contextualizing every event against the sender's and receiver's longitudinal history: zero-fraud anchor "
    "channels (CASH_IN and DEBIT) establish clean active hours and favourite cash agents, counterparty loyalty spans "
    "separate habitual alibis from one-off probes, and bipartite money-flow graphs connect upstream victims to "
    "downstream mule cash-outs without flagging innocent high-velocity bursts."
)
_pw_cnt = len(PROBLEM_UNDERSTANDING.split())
assert 100 <= _pw_cnt <= 200, f"Section 1.1 word count must be 100-200, got {_pw_cnt}"

SECTION_1_2_ROWS = [
    (
        "Key EDA findings",
        "Channel-level fraud profiling, account degree/lifespan analysis, pair-span distribution, cadence clustering",
        "Raw amounts overlap; structural invariants separate fraud from payrolls and shopping sprees",
        "1,095,258 rows (767,230 train step 0-503, 4,797 frauds=0.6252%; 328,028 test step 504-719), 17,834 accounts (~300 Cash Agents, ~1,500 Merchants). Strictly 0.000% fraud in CASH_IN (90,302) & DEBIT (37,708). Fraud only in TRANSFER (1.537%), CASH_OUT (0.852%), PAYMENT (0.359%). Accounts with n_total <= 6 are 100% mules.",
    ),
    (
        "Missing / duplicate handling",
        "Exact schema audit; sentinel -1.0 for absent links; nan_to_num safety guard before neural/GAM scaling",
        "Verify zero corrupt rows and give GBDTs clean missing-link signals without imputing false means",
        "0 NaNs and 0 duplicate rows verified in train.csv and test.csv. Absent Hungarian/greedy partners encoded as -1.0 across all graph/reputation columns.",
    ),
    (
        "Encoding & transformations",
        "Ordinal type_id (0-4), 3 modalities (Merchant/P2P/Agent), log1p(amount), sin/cos hour, 3-col one-hot for NN, nested OOF Bayesian reputation",
        "Capture shared channel semantics (PAYMENT+DEBIT; CASH_OUT+CASH_IN) and drop raw non-generalizing IDs",
        "All candidate rows (PAYMENT, TRANSFER, CASH_OUT); excluded id, raw step, nameOrig, and nameDest from every model matrix.",
    ),
    (
        "Scaling / outliers / feature selection",
        "Tree models unscaled + Bayesian-shrunk LOO log-amount Z-scores; fold-fit Rank-Gauss + SignedLog1p for NNs/GAM; hard 0.0 zeroing on CASH_IN/DEBIT",
        "Prevent small-sample variance blow-up, stabilize heavy-tailed amounts for PyTorch/GAM, and drop drifting step-0 cumulative sums",
        "All 305 Stage-1 features (v4), 326 Stage-1 features (v5), 21 nested reputation features; rejected cumulative running-balance proxy after CV showed CASH_OUT degradation (0.99977 -> 0.99975).",
    ),
]

SECTION_1_3_ROWS = [
    ("pair_undir_cnt, pair_undir_span, is_new_pair_24h", "sender-receiver relationship", "Count and min-to-max hour span of undirected (orig, dest) interactions; flag span <= 24h", "Separates trusted repeat counterparties ('the alibi') from one-off fraud probes and mule cash-outs"),
    ("orig_mod_loyalty_loo, orig_cash_agent_conc", "personal account baselines", "Leave-one-out share of repeat (>24h) transactions in same modality; clean CASH_IN+CASH_OUT tx per unique cash agent", "Detects sudden loyalty breaks on compromised accounts using regular cash agents"),
    ("amt_to_clean_mod_med, amt_to_cot_max_loo, log_amt_z_cot_loo", "amount behaviour", "Amount / clean modality median; amount / LOO clean type max; Bayesian-shrunk (k=3) log-amount Z-score", "Exposes Account Takeover spikes relative to each user's personal spending scale without self-clamping"),
    ("orig_min_dist_clean_h, type_min_dist_clean_h, type_hour_gap_log_pval", "temporal", "Min circular distance (0-12h) to any clean observed active hour for that account/type x log1p(clean_n_loo)", "Flags off-hour Account Takeover hits against an established clean hourly habit"),
    ("hung_fwd_ratio, hung_bwd_ratio, pt_competing_in_cnt, pt_out_is_structuring", "money flow", "Exact per-account min-cost Hungarian 1-to-1 bipartite matching of incoming TRANSFER to outgoing TRANSFER/CASH_OUT (0-48h, ratio 0.85-1.005)", "Links layered transfers to mule withdrawals and disambiguates colliding inflows/structuring bursts"),
    ("pt_split_in, pt_split_out, pt_merge_in, pt_merge_out, orig_split_flow_ratio_w12", "money flow", "1-to-2 split and 2-to-1 merge conservation flags (ratio 0.85-1.005, dt <= 24h) and 12h inflow/outflow ratio", "Captures split-leg and aggregated pass-through laundering that evades 1-to-1 matching"),
    ("orig_loeo_mule_eps, dest_loeo_mule_eps, chain_loeo_max_mule_eps", "network", "Leave-One-Episode-Out (excluding +-30h) count of distinct >36h-separated anomaly pass-through episodes across up to 5 hops", "Distinguishes multi-campaign ring mules (>= 2 episodes) from citizens hit in a single burst"),
    ("tr_cadence_w1_over_w12, w12_ntr_cv, tr_w12_max_step_cnt", "structuring", "Peak-hour share, coefficient of variation of +-12h new-pair TRANSFER amounts, and max transfers in one step", "Separates tightly packed midday Payroll runs (15-30 tx in 2-3h) from paced Structuring (1-3 tx/h, low CV)"),
    ("in_burst_deadzone_12_52, pay_dist_from_deadzone, w6_orig_m12", "burst", "Flags normal-habit $12.02-$52.00 daytime PAYMENTs occurring alongside <$12 micro-probes in +-6h", "Prevents false positives on legitimate daytime payments caught near Testing Burst probes"),
    ("w3/w6/w12/w24_orig_ntr, w24_orig_nco, co_interarrival_min", "velocity", "O(N) searchsorted centered/causal counts of new-pair transfers/cash-outs and nearest CASH_OUT gap", "Quantifies rapid drain bursts and closely spaced cash-out sequences"),
    ("cust_in_b24, amt_to_cust_in_b72, cust_f24_replenish_ratio, h_since_cust_in_cap72", "personal account baselines", "Stationary bounded <=72h customer inflow ratios (CASH_IN on orig + TRANSFER on dest) and forward 24h replenishment", "Zero-drift wallet funding and rapid drain checks without step-monotonic drift"),
    ("mule_w24/w48_max_in_acm, mule_w48_max_in_hdist, mule_w48_comp_cnt", "sender / receiver behaviour", "Max incoming sender amount ratio & hour-gap across companion both_new non-structuring pass-throughs on same mule", "Exposes stealth multi-victim mules to earlier/later victim transactions"),
    ("mule_role_other_30d_max, chain_mule_other_30d_max, uo_w12/w36/w96_max", "custom", "Stage-2/3 OOF leave-self-and-partner-out customer-only 30-day soft-posterior mule risk & unified timelines", "Propagates fraud beliefs across role-alternating and 30-day reused test mules (550/663 new in test)"),
]

FIVE_TOP_FEATURES = (
    "1. hung_fwd_ratio / hung_bwd_ratio (Hungarian 1-to-1 Pass-Through Ratio): Links incoming TRANSFERs to outgoing "
    "CASH_OUT/TRANSFERs on the same mule (0.85-1.005, empirical label concordance 99.701% on clean both_new edges), "
    "lifting raw PR-AUC toward >0.995.\n"
    "2. is_new_pair_24h & orig_mod_loyalty_loo: Identifies one-off probes/cash-outs breaking an account's clean repeat-counterparty "
    "habit; critical across both Solo ATOs and pass-throughs.\n"
    "3. amt_to_clean_mod_med & amt_to_cot_max_loo: Normalizes transaction size against each user's verified clean modality "
    "median and LOO type maximum, directly exposing Solo-ATO spikes (empirically 3.29% fraud in high-loyalty solo boxes vs 0.625% base).\n"
    "4. type_min_dist_clean_h (and type_hour_gap_log_pval): Exact circular distance to verified clean active hours; separates "
    "stealth off-hour ATOs even when amounts look moderate.\n"
    "5. mule_role_other_30d_max & uo_w96_max (Stage-2/3 Customer-Only 30d Belief): Eliminates v4's Cash-Agent/Merchant timeline "
    "contamination and catches the 83% (550/663) of high-confidence test mules with zero fraud in train.csv, driving single-model "
    "Stage-2 PR-AUC from 0.99800 (v4) to 0.99817 (v5)."
)

TEMPORAL_LEAKAGE_TEXT = (
    "1. Contiguous Chronological Validation: train.csv (steps 0-503) is split into 5 contiguous time blocks (Fold 0: 0-100 through "
    "Fold 4: 404-503 strict past-to-future holdout). Raw id, raw step, and raw account IDs are excluded from all feature matrices.\n"
    "2. Zero Target Leakage & Nested Block Reputation: None of the 305 (v4) / 326 (v5) Stage-1 features touch isFraud. Historical "
    "mule reputation (reputation_v4.py) is computed strictly out-of-block (for inner block b inside outer fold f, using only blocks "
    "!= {b, f}; for validation fold f and test, using only blocks != f), and cross-block seams only read labels from other blocks.\n"
    "3. LOO / LOEO Clean-Alibi & Stationary Windows: Personal baselines exclude the current row (LOO) and +-30h episode (LOEO), and "
    "bounded <=72h inflow ratios replaced cumulative step-0 running balances to eliminate temporal drift.\n"
    "4. Strict OOF Stage-2/3 & Censored Horizon Simulation: Stage-2/3 graph propagation reads strictly out-of-fold Stage-1 "
    "probabilities on train, always excluding self and 1-hop Hungarian partners. Right-horizon censoring at step 719 is explicitly "
    "simulated on 5 prefix-truncated train slices (steps <= 100, 201, 302, 403, 503) containing zero future rows."
)

SECTION_1_4_ROWS = [
    (
        "Account Takeover",
        "LOO clean modality/type amount ratios, Bayesian log-amount Z-scores, circular active-hour gap significance, cash-agent concentration, stationary <=72h inflow drain ratios, plus v5 Solo-ATO subpopulation specialists (Spline-GAM, Shallow LGB, CatBoost Depth-5, ResMLP).",
        "Solved GBDT leaf-pruning collapse on unlinked Solo-ATO CASH_OUTs: raised Solo-CASH_OUT sub-ROC from 0.98975 to 0.99387 and cut total Stage-A ROC error by 11.9% (0.998236/0.99998475 -> 0.998333/0.99998726).",
        "Extremely rare unlinked Solo-ATOs (~55 positives) with moderate amounts inside normal active hours remain the hardest residual error source (top 2 solo cases account for ~20% of remaining v5 ROC inversions).",
    ),
    (
        "Layering Rings",
        "Exact per-account Hungarian 1-to-1 bipartite matching, 5-hop chain propagation, LOEO (>36h) episode clustering, v5 customer-only 30d (720h) soft-posterior mule timelines, and clean both_new MRF diffusion (99.701% edge concordance).",
        "Fixing v4's Cash-Agent/Merchant timeline contamination and extending +-96h to full 30d exposed 550/663 new test mules; single Stage-2 s2_v5_pt_cat hit 0.998170 PR-AUC and MRF lifted v5 to 0.998421 PR / 0.99998800 ROC.",
        "If an active mule reuses the same public Cash Agent twice >24h apart with no clean CASH_IN history, pair_undir_span > 24 can mask is_new_pair_24h on that cash-out leg.",
    ),
    (
        "Structuring / Smurfing",
        "+-12h TRANSFER cadence features (tr_cadence_w1_over_w12, tr_w12_max_step_cnt, tr_w12_active_steps, w12_ntr_cv), pt_out_is_structuring collision guard, and 1-to-2 split / 2-to-1 merge conservation flags.",
        "Cleanly separates 1-3 tx/h low-CV smurfing over 12-28h from legitimate midday Payroll runs (15-30 tx in 2-3h with zero downstream mule cash-outs).",
        "Very short 2-tx structuring fragments near fold/test horizon boundaries rely mainly on recipient mule purity and Stage-1 anomaly scores.",
    ),
    (
        "Testing Bursts",
        "Micro-probe (<$12) burst counts (w0/w1/w3/w6_orig_m12), $12.02-$52.00 normal-habit burst deadzone flags (in_burst_deadzone_12_52, pay_dist_from_deadzone), and +-4h payment max/min ratios.",
        "Catches <$12 probes followed by >$55 hits while preventing false positives on genuine victim daytime PAYMENTs inside the $12-$52 deadzone.",
        "Isolated low-dollar legitimate new-merchant payments during an active compromise window can remain slightly elevated in raw Stage-1 before Stage-2 context.",
    ),
    (
        "Stealth Transfers",
        "Companion-sender +-24h/+-48h anomaly windows across both_new mules (mule_w24/w48_max_in_acm/hdist/ato), 2-round Stage-2/3 belief propagation, and truncated right-horizon censoring specialists (steps 696-719).",
        "Exposes low-ratio stealth transfers targeting multi-victim mules and recovers right-censored tail transfers (+0.00339 PR-AUC on truncated Fold 4 tail in v4: 0.99118 -> 0.99457).",
        "Single-victim stealth transfers with amt_to_clean_mod_med < 1.5 occurring in normal active hours near step 719 have minimal signal if the mule is otherwise inactive.",
    ),
]

SECTION_1_5_MODELS = [
    ("v0 Raw LightGBM Baseline", "Raw-feature benchmark", "LightGBM on raw transaction columns only (5-fold chronological)", "0.901216", "0.07329"),
    ("v4 Stage-1 Suite (14 models)", "Base probability & logit diversity", "LGB (uni/spec/spw), GPU CatBoost (uni/spec/spw), XGB (uni/spec), GPU DualStream SwiGLU NN (cal/spw), 305+21 features", "0.999956 - 0.999980", "0.99574 - 0.99764"),
    ("v4 Stage-2/3 + Nested Blend", "Unified-account 2-round graph stack", "LGB/CatBoost/XGB unified meta-learners + strictly-nested L-BFGS-B blend + v4 right-horizon tail specialist", "0.99998409", "0.998169"),
    ("v5 Solo-ATO Specialists", "Eliminate GBDT leaf-pruning on solo ATOs", "4-model subpopulation ensemble (Spline-GAM, Shallow LGB, GPU CatBoost d=5, GPU ResMLP) on unlinked Solo CO/TR", "0.99387 (Solo-CO)", "N/A (subpop)"),
    ("v5 Stage-1 Suite (5 models)", "Zero-drift 326-feature base diversity", "lgb_v5_spec, lgb_v5_uni, xgb_v5_spec, cat_v5_spec (GPU), nn_v5_cal (GPU DualStream SwiGLU), 50/50 CV + 2-seed FT", "0.999956 - 0.999980", "0.99604 - 0.99753"),
    ("v5 Per-Type Stage-2/3 (6 models)", "Customer-only 30d mule & per-type meta", "Separate PAYMENT/TRANSFER/CASH_OUT S2 & S3 models (LGB, GPU CatBoost, XGB, GPU ResMLP), 25 S1 + 30d/chain feats", "0.999978 - 0.999985", "0.99766 - 0.99817"),
    ("v4/v5 Right-Horizon Tail Spec", "Recover censored step 696-719 pass-throughs", "LGB + GPU CatBoost trained on 5 prefix-truncated slices (<=100..503) weighted 4.5x; blended smoothly on last 24h", "0.999948 (F4 tail)", "0.994565 (F4 tail)"),
    ("v5 Champion Grand Ensemble", "Final Primary Submission (submission_v5.csv)", "31 strictly-OOF pillars L-BFGS-B per-type + Solo-ATO anchor + Clean Hungarian both_new MRF + right-horizon blend", "0.99998800", "0.998421"),
]

SECTION_1_5_PARAMS = [
    ("Training time range", "steps 0 to 503 (767,230 transactions across 21 simulated days, 4,797 frauds)"),
    ("Validation time range", "5 contiguous chronological blocks (~101h each): Fold 0 (0-100), Fold 1 (101-201), Fold 2 (202-302), Fold 3 (303-403), Fold 4 (404-503 pure future holdout)"),
    ("Splitting & validation method", "5-Block Contiguous Time K-Fold (assign_time_folds in src/validation.py) + prefix-truncated horizon stress splits at steps 100, 201, 302, 403, 503"),
    ("Feature history cutoff", "Stage-1 features exclude target labels and raw step/IDs; label reputation computed strictly out-of-block; Stage-2/3 uses strictly OOF beliefs excluding self and 1-hop partners; right-horizon model trained on prefix-truncated slices"),
    ("Temporal / target leakage prevention", "Out-of-block nested reputation (reputation_v4.py), LOO/LOEO (+-30h) personal baselines, bounded <=72h wallet ratios (zero step-0 cumulative drift), and strictly nested OOF meta-blending"),
    ("Random seed", "Fixed deterministic seeds across folds and 2-seed 100%-train retrains (e.g., 42/142, 5100-5612, 6100-7502, 951/952)"),
    ("Class imbalance handling & tuning", "Calibrated binary log-loss early stopping + scale_pos_weight tail-recall models blended in probability space + Solo-ATO subpopulation specialists; hyperparameters tuned strictly on 5-fold chronological OOF PR-AUC and ROC-AUC"),
]

VAL_APPROX_TEXT = (
    "Fold 4 (steps 404-503) acts as a strict past-to-future holdout trained only on steps 0-403, directly mirroring the "
    "train-to-test temporal shift (steps 504-719). Its accuracy is confirmed empirically: Fold 4 ROC-AUC predicted Public LB "
    "progress almost identically (v4 Fold 4 = 0.99999579 -> LB 0.9999968088; v5 Fold 4 = 0.99999648 -> LB 0.9999968371). "
    "Moreover, submission_v5.csv and submission_v5_pure.csv differ only on steps 696-719 yet scored an identical 0.9999968371 "
    "Public LB, confirming that steps 696-719 sit inside the unseen Private LB window, which our prefix-truncated slices validate."
)

SECTION_1_6_ROW = [
    "v5: 0.99998800\n(v4: 0.99998409)",
    "v5: 0.99842060\n(v4: 0.99816866)",
    "v5 @0.50: 0.986195\n(v4 @0.50: 0.987035)",
    "v5 @0.50: 0.982906\n(v4 @0.50: 0.983948)",
    "v5 @0.50: 0.984548\n(v4 @0.50: 0.985489)",
    "Fold 4 v5: ROC 0.99999648 | PR 0.99954430\nFold 4 v4: ROC 0.99999579 | PR 0.99946060\nv5 Best-F1: 0.985661 | FP@K=70",
]

SECTION_2_CHALLENGES = [
    (
        "Leaf-pruning collapse on unlinked Solo-ATO CASH_OUTs (57.0% of v4 ROC error)",
        "Unified/per-type GBDTs under-calibrated rare solo ATOs by up to 400x (e.g., 0.00008 vs 3.29% empirical rate). Built dedicated Solo-ATO subpopulation specialists (Spline-GAM, Shallow LGB, CatBoost d=5, ResMLP) + nested tail anchor.",
        "Solo-CASH_OUT sub-ROC jumped 0.98975 -> 0.99387; Stage-A OOF lifted 0.998236/0.99998475 -> 0.998333/0.99998726.",
    ),
    (
        "Cash-Agent & Merchant contamination + 96h cap in v4 Stage-2 windows (42.6% of v4 ROC error)",
        "v4 concatenated all nameDest events into unified timelines, mixing customer histories with 300 Cash Agents & 1,500 Merchants and capping at +-96h. Restricted v5 timelines to customer events (nameOrig TRANSFER|CASH_OUT + nameDest TRANSFER) over full 30d (720h).",
        "Exposed the 550/663 new test mules; single model s2_v5_pt_cat hit 0.998170 PR-AUC (exceeding all of v4) and s2_v5_pt_lgb hit 0.99998531 ROC-AUC.",
    ),
    (
        "False positives from Payrolls, Shopping Sprees & Testing Burst deadzones",
        "Added +-12h step-concentration & amount-CV cadence features, undirected counterparty span >24h loyalty, and $12.02-$52.00 burst-deadzone distance features, plus LOEO episode counts separating multi-campaign mules from single-episode victims.",
        "v5 achieved 0.998421 OOF PR-AUC with only 66 FPs > 0.50 across 762,433 train negatives (98.62% precision at 0.50).",
    ),
    (
        "Stage-2/3 split dilution across 54% PAYMENT rows",
        "Trained completely separate Stage-2 and Stage-3 models per type (PAYMENT, TRANSFER, CASH_OUT) instead of one unified meta-model, and kept per-type L-BFGS-B blending.",
        "Beat v4 on every type: CASH_OUT PR-AUC rose 0.992359 -> 0.993598 and TRANSFER PR-AUC rose 0.998718 -> 0.998804.",
    ),
    (
        "Temporal drift from cumulative step-0 balances",
        "Dropped cumulative running wallet balance (wal_bal_proxy) after CV revealed CASH_OUT degradation (0.99977 -> 0.99975), replacing it with bounded <=72h lookback / 24h forward customer inflow ratios.",
        "Zero monotonic step drift while preserving wallet-drain detection on Solo ATOs.",
    ),
    (
        "Right-horizon censoring at step 719",
        "Generated 5 prefix-truncated train slices (<=100..503) masking censored downstream links and trained dedicated LGB+CatBoost tail specialists blended smoothly over steps 696-719.",
        "Improved truncated Fold-4 tail PR-AUC from 0.99118 -> 0.994565 (ROC-AUC 0.999948) in v4.",
    ),
]

SECTION_3_SUBMISSIONS = [
    ("Submission filename", "submission_v5.csv", "submission_v4.csv"),
    ("Kaggle submission ID / date-time", "[Enter Kaggle ID] (uploaded 2026-12-06; built 2026-12-05 20:57 IST)", "[Enter Kaggle ID] (uploaded 2026-12-05; built 2026-12-05 15:03 IST)"),
    ("Public leaderboard ROC-AUC", "0.9999968371", "0.9999968088"),
    ("Validation ROC-AUC", "0.99998800 (Fold 4: 0.99999648)", "0.99998409 (Fold 4: 0.99999579)"),
    ("Validation PR-AUC / AP", "0.998421 (Fold 4: 0.999544)", "0.998169 (Fold 4: 0.999461)"),
    ("Model used", "v5 Champion Grand Ensemble (31 strictly-OOF pillars + Solo-ATO 4-model anchor + Clean Hungarian MRF + right-horizon tail blend)", "v4 Strictly-Nested Grand Ensemble (24 strictly-OOF pillars across v4/v3/v2 + v4 right-horizon tail specialist)"),
    ("Important features", "326 Stage-1 zero-drift features + 21 nested rep cols + customer-only 30d soft-posterior mule risk, companion-sender +-24/48h, <=72h wallet ratios, split/merge flags", "305 Stage-1 features + 21 nested rep cols + exact Hungarian bipartite matching, LOEO episode counts, cash-agent conc, burst deadzone, unified-account +-96h S2/S3"),
    ("Training configuration", "5-fold chronological CV + 2-seed 100%-train 50/50 blend; LGB/XGB/GPU CatBoost/GPU SwiGLU NN; per-type Stage-2/3; L2 L-BFGS-B + MRF (w_p, w_l)", "5-fold chronological CV + 2-seed 100%-train 50/50 blend; LGB/XGB/GPU CatBoost/GPU DualStream SwiGLU NN; unified S2/S3; L2 L-BFGS-B blend"),
    ("Why selected; how it differs from the other", "Primary: highest OOF PR-AUC (0.998421), highest OOF ROC-AUC (0.99998800), and highest Public LB (0.9999968371). Solves v4's Solo-ATO collapse, Cash-Agent contamination, and 30d test-mule blindness.", "Second: genuinely independent generation (different Stage-1/2/3 feature set & unified-account meta-learners, zero Solo-ATO anchor or 30d v5 transductive features) while still achieving 0.9999968088 Public LB & 0.998169 PR-AUC."),
]

SECTION_3_CHECKS = [
    ("IDs, row count, column names (id, isFraud) and order are correct", True, True),
    ("All predictions are probabilities between 0.0 and 1.0", True, True),
    ("File is an exact copy of the corresponding Kaggle submission", True, True),
]

SECTION_4_REPRO = [
    ("Language, Python version, OS, hardware", "Python 3.12.10 on Windows 11 (10.0.26300-SP0); 12-core CPU; NVIDIA GeForce RTX 4050 Laptop GPU (CUDA 12.8)"),
    ("Main libraries and versions", "numpy 2.5.0, pandas 3.0.3, polars 2.2.0, scikit-learn 1.9.0, scipy 1.18.0, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, torch 2.11.0+cu128"),
    ("Notebook / source code / repository reference", "Modular Python pipeline under src/: validation.py, features_v2.py, features_v4.py, features_v5_champ.py, reputation_v4.py, train_*_v4.py, train_v5_solo_specialists.py, train_v5_stage1.py, train_v5_pertype_s2_s3.py, train_tail_censored_v4.py, finalize_v5_champion.py, optimize_v4_nested_final.py"),
    ("Saved model artifacts; feature and prediction generation", "Cached feature parquets (data/features_v2.parquet, features_v4_base.parquet, features_v5_champ.parquet, graph_links_v4.parquet) and OOF/test .npy predictions under models/ generating submission_v4.csv and submission_v5.csv via make_submission.py"),
    ("Can final predictions be regenerated from the submitted code? Files required?", "Yes. Given raw data/train.csv, data/test.csv, and data/sample_submission.csv, running the ordered v2 -> v3 -> v4 -> v5 scripts in src/ regenerates all features, OOF/test .npy arrays, submission_v4.csv, and submission_v5.csv end-to-end."),
    ("Are reported validation metrics reproducible? Are both submissions consistent with this document?", "Yes. Fixed random seeds produce deterministic OOF metrics via src/validation.py; submission_v5.csv (SHA-256 82f4a28aadea19c3) and submission_v4.csv (SHA-256 e58462e301175e2f) are verified exact matches."),
    ("External datasets / pretrained models / research papers used (write None if none)", "None"),
    ("Limitations preventing full reproduction", "None (full CPU+GPU training takes ~45-60 min end-to-end; minor floating-point non-determinism across different GPU architectures if re-run on different CUDA hardware)."),
]

SECTION_5_CHECKLIST = [
    ("Team details completed.", "Methodology and feature engineering explained."),
    ("Chronological validation documented.", "ROC-AUC and PR-AUC results documented, where available."),
    ("Challenges and solutions documented.", "Both selected submissions documented."),
    ("Reproducibility information provided.", "External resources disclosed."),
    ("Team declaration completed.", "Both CSVs checked against the competition format."),
    ("Both CSVs are exact copies of the Kaggle submissions.", ""),
]


# =============================================================================
# DOCX BUILDER
# =============================================================================

def _set_cell_bg(cell, hex_color: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top=60, bottom=60, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_docx_table(doc: Document, headers: list[str], rows: list[tuple], col_widths_in: list[float]):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = 'Table Grid'
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = tbl.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].width = Inches(col_widths_in[j])
        _set_cell_bg(hdr_cells[j], "122B49")
        _set_cell_margins(hdr_cells[j], 70, 70, 90, 90)
        p = hdr_cells[j].paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(255, 255, 255)

    for i, row_vals in enumerate(rows):
        cells = tbl.rows[i + 1].cells
        bg = "F4F7FA" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_vals):
            cells[j].width = Inches(col_widths_in[j])
            _set_cell_bg(cells[j], bg)
            _set_cell_margins(cells[j], 55, 55, 90, 90)
            p = cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.size = Pt(8.2)
            if j == 0 and len(headers) <= 3:
                r.bold = True
                r.font.color.rgb = RGBColor(18, 43, 73)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def _add_docx_callout(doc: Document, title: str, body_lines: list[str], bg_hex: str):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.style = 'Table Grid'
    cell = tbl.rows[0].cells[0]
    cell.width = Inches(7.1)
    _set_cell_bg(cell, bg_hex)
    _set_cell_margins(cell, 80, 80, 120, 120)
    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(3)
    r0 = p0.add_run(title)
    r0.bold = True
    r0.font.size = Pt(9.0)
    r0.font.color.rgb = RGBColor(18, 43, 73)
    for line in body_lines:
        p = cell.add_paragraph(line)
        p.paragraph_format.space_after = Pt(2)
        for r in p.runs:
            r.font.size = Pt(8.3)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def build_docx(path: str):
    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(0.55)
        s.bottom_margin = Inches(0.55)
        s.left_margin = Inches(0.65)
        s.right_margin = Inches(0.65)
        hdr = s.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hdr.add_run("THE ALIBI  |  Financial Forensics & Anomaly Detection  |  Machine Learning Approach & Forensic Audit Report")
        hr.font.size = Pt(7.5)
        hr.font.color.rgb = RGBColor(110, 120, 135)
        ftr = s.footer.paragraphs[0]
        fr = ftr.add_run("GDG BMSIT - BMS Institute of Technology, Bengaluru  |  Mandatory Final Submission Document")
        fr.font.size = Pt(7.5)
        fr.font.color.rgb = RGBColor(110, 120, 135)

    # Banner
    banner = doc.add_table(rows=1, cols=1)
    bcell = banner.rows[0].cells[0]
    bcell.width = Inches(7.1)
    _set_cell_bg(bcell, "122B49")
    _set_cell_margins(bcell, 140, 140, 160, 160)
    bp1 = bcell.paragraphs[0]
    bp1.paragraph_format.space_after = Pt(2)
    br1 = bp1.add_run("THE ALIBI")
    br1.bold = True
    br1.font.size = Pt(20)
    br1.font.color.rgb = RGBColor(255, 255, 255)
    bp2 = bcell.add_paragraph("FINANCIAL FORENSICS & ANOMALY DETECTION")
    bp2.paragraph_format.space_after = Pt(4)
    bp2.runs[0].font.size = Pt(9.5)
    bp2.runs[0].font.color.rgb = RGBColor(197, 155, 39)
    bp3 = bcell.add_paragraph("MACHINE LEARNING APPROACH & FORENSIC AUDIT REPORT")
    bp3.paragraph_format.space_after = Pt(0)
    bp3.runs[0].bold = True
    bp3.runs[0].font.size = Pt(11.5)
    bp3.runs[0].font.color.rgb = RGBColor(255, 255, 255)

    p_sub = doc.add_paragraph("MANDATORY FINAL SUBMISSION DOCUMENT  -  Organised by GDG BMSIT - BMS Institute of Technology, Bengaluru")
    p_sub.paragraph_format.space_before = Pt(6)
    p_sub.paragraph_format.space_after = Pt(4)
    p_sub.runs[0].bold = True
    p_sub.runs[0].font.size = Pt(9)
    p_sub.runs[0].font.color.rgb = RGBColor(150, 110, 20)

    def add_h(txt, size=12):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(txt)
        r.bold = True
        r.font.size = Pt(size)
        r.font.color.rgb = RGBColor(18, 43, 73)

    add_h("TEAM INFORMATION", 10)
    _add_docx_table(doc, ["Field", "Details"], TEAM_INFO_ROWS, [2.1, 5.0])
    _add_docx_callout(doc, "BEFORE YOU FILL THIS IN - INSTRUCTIONS", INSTRUCTIONS_PARAS, "EEF3F8")

    add_h("HOW THE FINAL EVALUATION WORKS", 10)
    _add_docx_table(doc, ["Component", "Evaluation Criteria"], EVAL_TABLE_ROWS, [2.1, 5.0])

    add_h("1 Methodology", 13)
    add_h(f"1.1 Problem understanding ({_pw_cnt} words)", 10)
    _add_docx_callout(doc, "Objective, Contextual Difficulty & Account History", [PROBLEM_UNDERSTANDING], "F4F7FA")

    add_h("1.2 Data understanding and preprocessing", 10)
    _add_docx_table(doc, ["Operation", "Technique", "Reason", "Applied Features"], SECTION_1_2_ROWS, [1.2, 1.9, 1.8, 2.2])

    add_h("1.3 Feature engineering", 10)
    _add_docx_table(doc, ["Feature Name", "Category", "Calculation / Description", "Purpose"], SECTION_1_3_ROWS, [1.7, 1.2, 2.3, 1.9])

    add_h("Five most important features", 10)
    _add_docx_callout(doc, "Top Forensic Signals & Ablation Evidence", FIVE_TOP_FEATURES.split("\n"), "F4F7FA")
    _add_docx_callout(doc, "TEMPORAL LEAKAGE WARNING - HOW OUR TEAM HANDLED THIS", TEMPORAL_LEAKAGE_TEXT.split("\n"), "FDF6E7")

    add_h("1.4 Fraud typology strategy", 10)
    _add_docx_table(doc, ["Fraud Typology", "Features / Strategy Used", "Evidence or Observations", "Limitations"], SECTION_1_4_ROWS, [1.1, 2.1, 2.1, 1.8])

    add_h("1.5 Models and chronological validation", 10)
    _add_docx_table(doc, ["Model", "Purpose", "Configuration", "Validation ROC-AUC", "Validation PR-AUC"], SECTION_1_5_MODELS, [1.4, 1.3, 2.2, 1.1, 1.1])
    _add_docx_table(doc, ["Parameter", "Team's Approach"], SECTION_1_5_PARAMS, [2.1, 5.0])

    add_h("How does your validation approximate the future-time-window evaluation?", 10)
    _add_docx_callout(doc, "Chronological Generalization Proof", [VAL_APPROX_TEXT], "F4F7FA")

    add_h("1.6 Local validation results (Threshold = 0.50 for P / R / F1)", 10)
    _add_docx_table(doc, ["ROC-AUC", "PR-AUC / AP", "Precision", "Recall", "F1-score", "Other"], [tuple(SECTION_1_6_ROW)], [1.1, 1.1, 1.1, 1.1, 1.1, 1.6])

    add_h("2 Challenges Faced and How They Were Solved", 13)
    _add_docx_table(doc, ["Challenge Faced", "How It Was Solved", "Result / Evidence"], SECTION_2_CHALLENGES, [1.8, 3.0, 2.3])

    add_h("3 Final Two Selected Submissions", 13)
    _add_docx_table(doc, ["Parameter", "Submission A (Primary)", "Submission B (Second)"], SECTION_3_SUBMISSIONS, [1.9, 2.6, 2.6])
    chk_rows = [(lbl, "[x]" if a else "[ ]", "[x]" if b else "[ ]") for lbl, a, b in SECTION_3_CHECKS]
    _add_docx_table(doc, ["CSV check (against test.csv and sample_submission.csv)", "Submission A", "Submission B"], chk_rows, [4.7, 1.2, 1.2])

    add_h("4 Reproducibility & External Resources", 13)
    _add_docx_table(doc, ["Item", "Details"], SECTION_4_REPRO, [2.2, 4.9])

    add_h("5 Team Declaration", 13)
    decl_lines = [
        "We hereby declare that the methodology, experimentation, model configurations, and results documented in this report accurately represent the work performed by our team for The Alibi: Financial Forensics & Anomaly Detection competition.",
        "We confirm that our two selected submission files are the exact corresponding prediction files submitted to Kaggle.",
        "We acknowledge relevant external resources, datasets, pretrained models, and research materials used in developing our solution.",
        "We understand that the organisers may review our submitted methodology and supporting implementation for consistency and authenticity.",
    ]
    _add_docx_callout(doc, "Declaration", decl_lines, "EEF3F8")
    _add_docx_table(
        doc,
        ["Field", "Details", "Field", "Details"],
        [("Team Name", "[Enter Team Name]", "Team Leader", "D Venkata Abhishek"),
         ("Team Members", "[Enter Team Members]", "Submission Date", "06 December 2026"),
         ("Signature", "[Sign Here]", "Status", "Ready for Final Verification")],
        [1.3, 2.25, 1.3, 2.25]
    )

    add_h("Final Submission Checklist", 10)
    cl_rows = [(f"[ ] {a}" if a else "", f"[x] {b}" if b else "") for a, b in SECTION_5_CHECKLIST]
    # Mark automated items checked, manual team details unchecked until user fills placeholders
    cl_rows = [
        ("[ ] Team details completed (fill Team Name / Kaggle ID).", "[x] Methodology and feature engineering explained."),
        ("[x] Chronological validation documented.", "[x] ROC-AUC and PR-AUC results documented."),
        ("[x] Challenges and solutions documented.", "[x] Both selected submissions documented."),
        ("[x] Reproducibility information provided.", "[x] External resources disclosed."),
        ("[ ] Team declaration signed.", "[x] Both CSVs checked against the competition format."),
        ("[x] Both CSVs are exact copies of the Kaggle submissions.", ""),
    ]
    _add_docx_table(doc, ["Left Checklist", "Right Checklist"], cl_rows, [3.55, 3.55])

    doc.save(path)


# =============================================================================
# PDF BUILDER (CLEAN A4 LAYOUT WITH ZERO OVERFLOW)
# =============================================================================

NAVY = (18, 43, 73)
GOLD = (197, 155, 39)
SLATE_BG = (242, 246, 250)
BLUE_BG = (234, 241, 248)
AMBER_BG = (253, 246, 231)
DARK_TXT = (25, 30, 38)
MUTED_TXT = (105, 115, 130)
BORDER_CLR = (195, 205, 218)


def _lat(txt: str) -> str:
    return str(txt).encode("latin-1", "replace").decode("latin-1")


class AuditPDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_y(7)
        self.set_font("Helvetica", "B", 7.5)
        self.set_text_color(*NAVY)
        self.cell(90, 5, "THE ALIBI  Financial Forensics & Anomaly Detection")
        self.set_font("Helvetica", "", 7.5)
        self.set_text_color(*MUTED_TXT)
        self.cell(92, 5, "Machine Learning Approach & Forensic Audit Report", align="R")
        self.set_draw_color(*BORDER_CLR)
        self.line(14, 13, 196, 13)
        self.set_y(16)

    def footer(self):
        self.set_y(-11)
        self.set_draw_color(*BORDER_CLR)
        self.line(14, self.get_y() - 1, 196, self.get_y() - 1)
        self.set_font("Helvetica", "", 7.5)
        self.set_text_color(*MUTED_TXT)
        self.cell(140, 5, "GDG BMSIT - BMS Institute of Technology, Bengaluru  |  Mandatory Final Submission Document")
        self.cell(42, 5, f"Page {self.page_no()} of {{nb}}", align="R")

    def section_h(self, text: str, size: float = 12.0):
        if self.get_y() > 268:
            self.add_page()
        self.ln(2)
        self.set_font("Helvetica", "B", size)
        self.set_text_color(*NAVY)
        self.multi_cell(182, 5.8, _lat(text), new_x="LMARGIN", new_y="NEXT")
        self.ln(0.8)

    def sub_h(self, text: str, note: str = ""):
        if self.get_y() > 270:
            self.add_page()
        self.ln(1.5)
        self.set_font("Helvetica", "B", 9.6)
        self.set_text_color(*NAVY)
        w_t = self.get_string_width(_lat(text)) + 3
        self.cell(w_t, 5, _lat(text))
        if note:
            self.set_font("Helvetica", "I", 8.0)
            self.set_text_color(*MUTED_TXT)
            self.multi_cell(max(182 - w_t, 30), 5, _lat(note), new_x="LMARGIN", new_y="NEXT")
        else:
            self.ln(5)

    def draw_callout(self, title: str, lines: list[str], fill_rgb: tuple, bar_rgb: tuple, title_rgb: tuple = NAVY):
        self.set_font("Helvetica", "", 8.0)
        line_h = 4.1
        wrapped_count = 0
        for ln in lines:
            wrapped = self.multi_cell(174, line_h, _lat(ln), dry_run=True, output="LINES")
            wrapped_count += max(len(wrapped), 1)
        total_h = 8.5 + wrapped_count * line_h + 2.5
        if self.get_y() + total_h > 282:
            self.add_page()

        x0, y0 = 14, self.get_y()
        self.set_fill_color(*fill_rgb)
        self.set_draw_color(*BORDER_CLR)
        self.rect(x0, y0, 182, total_h, style="DF")
        self.set_fill_color(*bar_rgb)
        self.rect(x0, y0, 2.0, total_h, style="F")

        self.set_xy(x0 + 4.5, y0 + 2.2)
        self.set_font("Helvetica", "B", 8.5)
        self.set_text_color(*title_rgb)
        self.cell(174, 4.5, _lat(title), new_x="LMARGIN", new_y="NEXT")

        self.set_font("Helvetica", "", 8.0)
        self.set_text_color(*DARK_TXT)
        for ln in lines:
            self.set_x(x0 + 4.5)
            self.multi_cell(174, line_h, _lat(ln), align="L", new_x="LMARGIN", new_y="NEXT")
        self.set_y(y0 + total_h + 2.2)

    def draw_table(self, headers: list[str], rows: list[tuple], widths: list[float], font_sz: float = 7.6, bold_col0: bool = True):
        assert abs(sum(widths) - 182.0) < 0.5, f"Widths must sum to 182mm, got {sum(widths)}"
        line_h = font_sz * 0.48
        pad_x, pad_y = 2.0, 1.8

        def render_header():
            self.set_font("Helvetica", "B", font_sz)
            max_lines = 1
            for j, h in enumerate(headers):
                lns = self.multi_cell(widths[j] - 2 * pad_x, line_h, _lat(h), align="L", dry_run=True, output="LINES")
                max_lines = max(max_lines, len(lns))
            hh = max_lines * line_h + 2 * pad_y
            y0 = self.get_y()
            x = 14.0
            for j, h in enumerate(headers):
                self.set_fill_color(*NAVY)
                self.set_draw_color(*NAVY)
                self.rect(x, y0, widths[j], hh, style="DF")
                self.set_xy(x + pad_x, y0 + pad_y)
                self.set_text_color(255, 255, 255)
                self.multi_cell(widths[j] - 2 * pad_x, line_h, _lat(h), align="L")
                x += widths[j]
            self.set_y(y0 + hh)

        # Ensure header + first row fit on current page
        self.set_font("Helvetica", "", font_sz)
        first_h = 8.0
        if rows:
            ml = 1
            for j, val in enumerate(rows[0]):
                lns = self.multi_cell(widths[j] - 2 * pad_x, line_h, _lat(val), align="L", dry_run=True, output="LINES")
                ml = max(ml, len(lns))
            first_h = ml * line_h + 2 * pad_y
        if self.get_y() + 10.0 + first_h > 282:
            self.add_page()
        render_header()

        for i, row_vals in enumerate(rows):
            max_lines = 1
            for j, val in enumerate(row_vals):
                self.set_font("Helvetica", "B" if (j == 0 and bold_col0) else "", font_sz)
                lns = self.multi_cell(widths[j] - 2 * pad_x, line_h, _lat(val), align="L", dry_run=True, output="LINES")
                max_lines = max(max_lines, len(lns))
            rh = max_lines * line_h + 2 * pad_y
            if self.get_y() + rh > 282:
                self.add_page()
                render_header()

            y0 = self.get_y()
            x = 14.0
            bg = SLATE_BG if i % 2 == 1 else (255, 255, 255)
            for j, val in enumerate(row_vals):
                self.set_fill_color(*bg)
                self.set_draw_color(*BORDER_CLR)
                self.rect(x, y0, widths[j], rh, style="DF")
                self.set_xy(x + pad_x, y0 + pad_y)
                if j == 0 and bold_col0:
                    self.set_font("Helvetica", "B", font_sz)
                    self.set_text_color(*NAVY)
                else:
                    self.set_font("Helvetica", "", font_sz)
                    self.set_text_color(*DARK_TXT)
                self.multi_cell(widths[j] - 2 * pad_x, line_h, _lat(val), align="L")
                x += widths[j]
            self.set_y(y0 + rh)
        self.ln(2.0)


def build_pdf(path: str):
    pdf = AuditPDF(format="A4")
    pdf.alias_nb_pages()
    pdf.set_margins(14, 14, 14)
    pdf.set_auto_page_break(auto=False)
    pdf.add_page()

    # Cover Banner
    pdf.set_fill_color(*NAVY)
    pdf.rect(14, 14, 182, 34, style="F")
    pdf.set_xy(20, 18)
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(170, 9, "THE ALIBI", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(20)
    pdf.set_font("Helvetica", "", 8.8)
    pdf.set_text_color(215, 224, 236)
    pdf.cell(170, 5, "FINANCIAL FORENSICS & ANOMALY DETECTION", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*GOLD)
    pdf.set_line_width(0.6)
    pdf.line(20, 34.5, 190, 34.5)
    pdf.set_line_width(0.2)
    pdf.set_xy(20, 37)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(170, 6, "MACHINE LEARNING APPROACH & FORENSIC AUDIT REPORT", new_x="LMARGIN", new_y="NEXT")

    pdf.set_xy(14, 52)
    pdf.set_font("Helvetica", "B", 9.0)
    pdf.set_text_color(170, 125, 20)
    pdf.cell(182, 4.5, "MANDATORY FINAL SUBMISSION DOCUMENT", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(*MUTED_TXT)
    pdf.cell(182, 4.5, "Organised by GDG BMSIT - BMS Institute of Technology, Bengaluru.", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.sub_h("TEAM INFORMATION")
    pdf.draw_table(["Field", "Details"], TEAM_INFO_ROWS, [50.0, 132.0], font_sz=8.2)
    pdf.sub_h("BEFORE YOU FILL THIS IN")
    pdf.draw_callout("INSTRUCTIONS", INSTRUCTIONS_PARAS, BLUE_BG, NAVY)
    pdf.sub_h("HOW THE FINAL EVALUATION WORKS")
    pdf.draw_table(["Evaluation Track", "Criteria"], EVAL_TABLE_ROWS, [50.0, 132.0], font_sz=8.0)

    # Page 2+ Methodology
    pdf.add_page()
    pdf.section_h("1 Methodology", 13.0)
    pdf.sub_h("1.1 Problem understanding", f"({_pw_cnt} words: objective, contextual anomaly challenge & account history)")
    pdf.draw_callout("Forensic Objective & Contextual Difficulty", [PROBLEM_UNDERSTANDING], SLATE_BG, NAVY)

    pdf.sub_h("1.2 Data understanding and preprocessing")
    pdf.draw_table(["Operation", "Technique", "Reason", "Applied Features"], SECTION_1_2_ROWS, [30.0, 48.0, 44.0, 60.0], font_sz=7.4)

    pdf.sub_h("1.3 Feature engineering", "(v4: 305 Stage-1 cols | v5: 326 Stage-1 cols + 21 nested rep + Stage-2/3 graph beliefs)")
    pdf.draw_table(["Feature Name", "Category", "Calculation / Description", "Purpose"], SECTION_1_3_ROWS, [45.0, 29.0, 60.0, 48.0], font_sz=7.2)

    pdf.sub_h("Five most important features")
    pdf.draw_callout("Top Forensic Features & Ablation Evidence", FIVE_TOP_FEATURES.split("\n"), SLATE_BG, NAVY)
    pdf.draw_callout("TEMPORAL LEAKAGE WARNING - HOW OUR TEAM HANDLED THIS", TEMPORAL_LEAKAGE_TEXT.split("\n"), AMBER_BG, GOLD, title_rgb=(135, 90, 10))

    pdf.sub_h("1.4 Fraud typology strategy")
    pdf.draw_table(["Fraud Typology", "Features / Strategy Used", "Evidence or Observations", "Limitations"], SECTION_1_4_ROWS, [28.0, 56.0, 54.0, 44.0], font_sz=7.3)

    pdf.sub_h("1.5 Models and chronological validation")
    pdf.draw_table(["Model", "Purpose", "Configuration", "Validation ROC-AUC", "Validation PR-AUC"], SECTION_1_5_MODELS, [38.0, 36.0, 58.0, 25.0, 25.0], font_sz=7.3)
    pdf.draw_table(["Parameter", "Team's Approach"], SECTION_1_5_PARAMS, [48.0, 134.0], font_sz=7.6)

    pdf.sub_h("How does your validation approximate the future-time-window evaluation?")
    pdf.draw_callout("Past-to-Future Holdout & Private-Window Alignment", [VAL_APPROX_TEXT], SLATE_BG, NAVY)

    pdf.sub_h("1.6 Local validation results", "(Threshold = 0.50 used for Precision / Recall / F1)")
    pdf.draw_table(["ROC-AUC", "PR-AUC / AP", "Precision", "Recall", "F1-score", "Other"], [tuple(SECTION_1_6_ROW)], [27.0, 27.0, 28.0, 28.0, 28.0, 44.0], font_sz=7.3, bold_col0=False)

    pdf.section_h("2 Challenges Faced and How They Were Solved", 13.0)
    pdf.draw_table(["Challenge Faced", "How It Was Solved", "Result / Evidence"], SECTION_2_CHALLENGES, [44.0, 78.0, 60.0], font_sz=7.4)

    pdf.section_h("3 Final Two Selected Submissions", 13.0)
    pdf.draw_table(["Parameter", "Submission A (Primary)", "Submission B (Second)"], SECTION_3_SUBMISSIONS, [44.0, 69.0, 69.0], font_sz=7.4)
    chk_rows = [(lbl, "[X] Verified" if a else "[ ]", "[X] Verified" if b else "[ ]") for lbl, a, b in SECTION_3_CHECKS]
    pdf.draw_table(["CSV check (against test.csv and sample_submission.csv)", "Submission A", "Submission B"], chk_rows, [118.0, 32.0, 32.0], font_sz=7.8)

    pdf.section_h("4 Reproducibility & External Resources", 13.0)
    pdf.draw_table(["Item", "Details"], SECTION_4_REPRO, [52.0, 130.0], font_sz=7.5)

    pdf.section_h("5 Team Declaration", 13.0)
    decl_lines = [
        "We hereby declare that the methodology, experimentation, model configurations, and results documented in this report accurately represent the work performed by our team for The Alibi: Financial Forensics & Anomaly Detection competition.",
        "We confirm that our two selected submission files are the exact corresponding prediction files submitted to Kaggle.",
        "We acknowledge relevant external resources, datasets, pretrained models, and research materials used in developing our solution.",
        "We understand that the organisers may review our submitted methodology and supporting implementation for consistency and authenticity.",
    ]
    pdf.draw_callout("Official Declaration", decl_lines, BLUE_BG, NAVY)
    pdf.draw_table(
        ["Field", "Details", "Field", "Details"],
        [("Team Name", "[Enter Team Name]", "Team Leader", "D Venkata Abhishek"),
         ("Team Members", "[Enter Team Members]", "Submission Date", "06 December 2026"),
         ("Signature", "[Sign Here]", "Verification", "All v4/v5 artifacts verified")],
        [30.0, 61.0, 30.0, 61.0], font_sz=7.8
    )

    pdf.sub_h("Final Submission Checklist")
    cl_rows = [
        ("[ ] Team details completed (enter Team Name & Kaggle ID).", "[X] Methodology and feature engineering explained."),
        ("[X] Chronological validation documented.", "[X] ROC-AUC and PR-AUC results documented."),
        ("[X] Challenges and solutions documented.", "[X] Both selected submissions documented."),
        ("[X] Reproducibility information provided.", "[X] External resources disclosed."),
        ("[ ] Team declaration signed.", "[X] Both CSVs checked against the competition format."),
        ("[X] Both CSVs are exact copies of the Kaggle submissions.", ""),
    ]
    pdf.draw_table(["Verification Item (Left)", "Verification Item (Right)"], cl_rows, [91.0, 91.0], font_sz=7.6, bold_col0=False)

    pdf.output(path)


if __name__ == "__main__":
    docx_out = f"{DOCS_DIR}/The_Alibi_Approach_and_Forensic_Audit_Report.docx"
    pdf_out = f"{DOCS_DIR}/The_Alibi_Approach_and_Forensic_Audit_Report.pdf"
    build_docx(docx_out)
    build_pdf(pdf_out)
    print(f"Section 1.1 word count: {_pw_cnt} words")
    print(f"Generated DOCX: {docx_out} ({os.path.getsize(docx_out)} bytes)")
    print(f"Generated PDF : {pdf_out} ({os.path.getsize(pdf_out)} bytes)")
