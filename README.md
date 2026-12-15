# The Alibi: Financial Forensics & Anomaly Detection (1st Place Solution)

Winning solution for **The Alibi: Financial Forensics & Anomaly Detection** (GDG BMSIT), evaluated jointly on **Private ROC-AUC**, **Hidden Private PR-AUC (Average Precision)**, and a mandatory forensic methodology audit.

## Highlights & Score Progression

| Version | Full OOF PR-AUC | Full OOF ROC-AUC | Final Block (Fold 4) PR-AUC | Final Block (Fold 4) ROC-AUC | Public LB ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `v0` Raw LightGBM Baseline | `0.073290` | `0.90121600` | `0.078010` | — | — |
| `v2` Champion Graph Ensemble | `0.997848` | `0.99998028` | `0.999192` | `0.99999341` | `0.9999921247` |
| `v3` Super-Blend | `0.998013` | `0.99998338` | `0.999297` | `0.99999427` | `0.9999951390` |
| `v4` Strictly-Nested Ensemble | `0.998169` | `0.99998409` | `0.999461` | `0.99999579` | `0.9999968088` |
| **`v5` Champion Grand Ensemble** | **`0.998421`** | **`0.99998800`** | **`0.999544`** | **`0.99999648`** | **`0.9999968371`** |

## Key Forensic & Architectural Pillars

1. **Structural Channel & Counterparty Invariants:** Zero-fraud anchor channels (`CASH_IN`, `DEBIT`) establish uncontaminated active hours, favourite cash agents, and clean modality baselines, while undirected pair span (`> 24h`) separates habitual counterparties ("the alibi") from one-off fraud probes and mule cash-outs.
2. **Exact Bipartite Pass-Through Matching & Collision Disambiguation:** Per-account Hungarian minimum-cost 1-to-1 assignment (`scipy.optimize.linear_sum_assignment`) links incoming `TRANSFER` legs to outgoing `TRANSFER`/`CASH_OUT` legs with competing-inflow collision counts and structuring guards.
3. **Look-Alike Cadence Separation:** Multi-scale `O(N)` `searchsorted` velocity, peak-hour concentration, amount-CV, and testing-burst deadzone (`$12.02–$52.00`) features prevent false positives on legitimate payroll runs and shopping sprees.
4. **Solo-ATO Subpopulation Specialists (`v5`):** Dedicated `Spline-GAM`, Shallow LightGBM, GPU CatBoost Depth-5, and GPU Residual MLP models resolve GBDT leaf-pruning collapse on unlinked solo Account Takeovers.
5. **Customer-Only 30-Day Transductive Belief & Per-Type Stage-2/3:** Restricts Stage-2/3 timelines strictly to customer events (`nameOrig` on `TRANSFER|CASH_OUT`, `nameDest` on `TRANSFER`), removing Cash-Agent/Merchant contamination and capturing reused test mules over the 30-day window.
6. **Clean Hungarian MRF Diffusion & Right-Horizon Censoring Specialist:** Propagates beliefs across clean `both_new` Hungarian edges (`99.701%` empirical concordance) and blends a prefix-truncated right-horizon tail specialist (`steps 696..719`).

## Repository Structure

```text
.
├── docs/
│   ├── Approach_Document.md
│   ├── The_Alibi_Approach_and_Forensic_Audit_Report.docx
│   ├── The_Alibi_Approach_and_Forensic_Audit_Report.pdf
│   ├── The_Alibi_Approach_Document.docx
│   ├── The_Alibi_Approach_Document.pdf
│   └── V4_V5_Report_Review.md
├── src/
│   ├── validation.py                      # 5-block contiguous chronological CV & evaluation
│   ├── eda_phase*.py                      # Exploratory forensic analysis scripts
│   ├── features_v2.py / features_v4.py / features_v5_champ.py
│   ├── reputation_v4.py                   # Out-of-block nested mule reputation & seams
│   ├── train_v5_solo_specialists.py       # Solo-ATO subpopulation specialists
│   ├── train_v5_stage1.py                 # Multi-family Stage-1 (LGB, XGB, CatBoost, SwiGLU NN)
│   ├── train_v5_pertype_s2_s3.py          # Per-type Customer-Only 30d Stage-2 & Stage-3
│   ├── train_tail_censored_v4.py          # Prefix-truncated right-horizon tail specialist
│   ├── finalize_v5_champion.py            # Nested blend, Solo anchor, MRF & submission verification
│   ├── optimize_v4_nested_final.py        # v4 strictly-nested ensemble finalizer
│   ├── make_submission.py                 # Format, NaN/Inf, ID-order & zero-channel verification
│   └── generate_official_audit_report.py  # Generates official GDG BMSIT audit DOCX/PDF
├── next_steps.md
├── requirements.txt
└── README.md
```

*(Note: `data/`, `models/`, `submissions/`, and `catboost_info/` are git-ignored due to size. Place Kaggle's `train.csv`, `test.csv`, and `sample_submission.csv` inside `data/` to reproduce.)*

## Quick Reproduction (`v5` Pipeline)

```powershell
pip install -r requirements.txt

# 1. Build base & v5 features (after v2/v4 base parquets)
python src/features_v2.py
python src/features_v4.py
python src/features_v5_champ.py

# 2. Train Solo-ATO specialists & Stage-1 multi-family models
python src/train_v5_solo_specialists.py
python src/train_v5_stage1.py

# 3. Train Per-Type Customer-Only 30-day Stage-2/Stage-3 & Right-Horizon specialist
python src/train_v5_pertype_s2_s3.py
python src/train_tail_censored_v4.py

# 4. Run final nested ensemble, Clean Hungarian MRF, and verified submission export
python src/finalize_v5_champion.py
```
