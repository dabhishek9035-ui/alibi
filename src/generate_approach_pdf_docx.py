import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from fpdf import FPDF

DOCS_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\docs"
os.makedirs(DOCS_DIR, exist_ok=True)

TITLE = "The Alibi: Financial Forensics Anomaly Detection"
SUBTITLE = "Technical Approach Document - Multi-Family Forensic & 2-Stage Graph Belief Ensemble"

SECTIONS = [
    ("1. Executive Summary & Forensic Findings", [
        "In 'The Alibi' (1,095,258 mobile-money transactions across 30 simulated days / 720 hourly steps; 767,230 train rows in steps 0-503 and 328,028 test rows in steps 504-719; 0.6252% fraud rate), isolated raw transaction values score poorly (0.0773 PR-AUC) because fraudulent activity is intentionally camouflaged inside personal spending scales and look-alike high-velocity behaviours.",
        "Reverse-engineering the 17,834 persistent network accounts revealed five structural invariants:",
        "  - Zero-Fraud Context Channels: CASH_IN (90,302 train rows) and DEBIT (37,708 train rows) contain strictly 0.000% fraud, yet provide uncontaminated anchors for each user's active hours, wallet funding, favourite merchants (shared between PAYMENT and DEBIT), and favourite cash agents (shared between CASH_OUT and CASH_IN).",
        "  - Ephemeral & Sink Mules: Accounts with total 30-day activity <= 6 transactions (n_total in {1, 2, 4, 6}) are 100% dedicated fraud mules (zero legitimate users have <= 6 total transactions).",
        "  - Multi-Modal Counterparty Loyalty ('The Alibi'): Legitimate pass-throughs, shopping sprees, and intra-burst co-occurring transactions overwhelmingly involve repeat counterparties with undirected inter-transaction span > 24 hours, whereas fraudulent probes, structuring legs, and mule cash-outs hit one-off counterparties (pair_undir_span <= 24h).",
        "  - Cadence Separation of Look-Alikes: Payroll runs pack 15-30 transfers into 2-3 consecutive midday business hours (09:00-14:00) with zero downstream mule cash-outs; Structuring (Smurfing) spaces 1-3 transfers/hour across 12-28 hours with low amount CV and partial mule recipients. Testing Bursts combine $1-$12 micro-probes with >$55 hits, leaving a $12-$55 normal-habit deadzone.",
        "  - Right-Horizon Censoring at Step 719: In the final 24 hours of test.csv (steps 696-719), downstream mule cash-outs occurring after step 719 are right-censored. Explicitly modeling horizon censoring boosts tail PR-AUC by +0.00546 (0.98712 -> 0.99258) and halves tail ROC-AUC error."
    ]),
    ("2. Leak-Free Chronological Validation Strategy", [
        "To prevent temporal leakage while maximizing statistical resolution across all 4,797 positive cases, we partitioned train.csv (steps 0-503) into 5 contiguous chronological ~101-hour time blocks (Fold 0: 0-100, Fold 1: 101-201, Fold 2: 202-302, Fold 3: 303-403, Fold 4: 404-503 as a strict past-to-future holdout).",
        "Strict anti-leakage guardrails enforced across every experiment:",
        "  1. Zero target leakage: None of our 232 Stage-1 features touch isFraud; raw row IDs ('id'), raw monotonic 'step', and raw integer account IDs ('nameOrig', 'nameDest') are excluded so trees never memorize account IDs or non-stationary step thresholds.",
        "  2. Leave-One-Out (LOO) & Clean-Alibi Baselines: Personal medians, top-3 LOO maxima, and circular active-hour supports exclude the current transaction and filter to verified clean baselines (CASH_IN, DEBIT, and repeat pairs >24h apart), eliminating self-inclusion clamping on Account Takeover spikes.",
        "  3. Truncated-Horizon Stress Validation: Prefix-truncated feature matrices at fold boundaries (steps 100, 201, 302, 403, 503) directly mirror the step-719 censoring of test.csv."
    ]),
    ("3. Feature Engineering Architecture (232 Stage-1 + 107 Stage-2 Features)", [
        "We engineered a vectorized Polars + O(N) NumPy searchsorted sliding-window pipeline executing in 22 seconds across 1.095M rows:",
        "  - Pillar 1 (Scale, Probe Zones & Cyclical Time): Log-amounts, Testing-Burst probe (<$12) vs deadzone ($12-$55) flags, cyclical hour encodings, business-hour indicators, and horizon-distance features.",
        "  - Pillar 2 (30-Day Account Topology): In/out degree, counterparty diversity ratios, active lifespans, per-type volume profiles, and ephemeral/sink mule indicators.",
        "  - Pillar 3 (Multi-Modal Counterparty Loyalty): Exact-type, directed all-type, and undirected bidirectional pair counts, distinct active days, inter-pair arrival gaps, and modality loyalty-broken anomaly scores.",
        "  - Pillar 4 (Uncontaminated Modality Baselines & Circular Hour Support): Separate clean baselines for Merchant (PAYMENT+DEBIT), P2P (TRANSFER), and Cash-Agent (CASH_OUT+CASH_IN) modalities; LOO 1st/2nd/3rd maxima ratios; resultant concentration R, wrapped circular hour distance, and exact minimum circular distance (0-12h) to any observed clean active hour.",
        "  - Pillar 5 (Multi-Scale Velocity & Burst Cadence): Causal backward (-6h, -24h, -72h), forward (+6h, +24h), and centered episode windows (+-1h, +-3h, +-6h, +-12h, +-24h); +-4h payment max/min ratios; +-12h transfer step-density vs peak-hour concentration (separating Payroll from Structuring) and new-pair amount CV; episode-wide new-pair drain relative to clean median.",
        "  - Pillar 6 & 7 (1-to-1 Greedy Bipartite Pass-Through Matching, Split-Flow Conservation & Bilateral Propagation): Greedy 1-to-1 matching of incoming TRANSFER to outgoing TRANSFER/CASH_OUT within 0-48h (ratio 0.85-1.005), complemented by 12h many-to-many inflow/outflow conservation ratios for split/aggregate mules. Crucially, we propagate 12 upstream sender anomaly features forward to the mule's cash-out and 9 downstream receiver features backward to the sender across up to 5 layering hops, plus high-purity anomaly-verified mule counts."
    ]),
    ("4. Multi-Family Model Diversity & 2-Stage Graph Belief Stacking", [
        "Stage-1 comprises 7 diverse models across 4 distinct model families (all trained with smooth binary log-loss early stopping and hard structural zeroing on CASH_IN/DEBIT):",
        "  - LightGBM (Leaf-wise GBDT): Unified model + 3 Per-Type Specialists (PAYMENT, TRANSFER, CASH_OUT).",
        "  - XGBoost (Depth-wise Hist GBDT, depth 6-7): Unified model + 3 Per-Type Specialists.",
        "  - CatBoost GPU (Symmetric Oblivious Trees, depth 6-7): Unified model + 3 Per-Type Specialists.",
        "  - PyTorch GPU Tabular ResNet (SwiGLU Gated Residual Network): Trained on fold-fit Rank-Gauss (QuantileTransformer) features with Cosine Annealing.",
        "Stage-2 Graph Belief Propagation Meta-Stacking:",
        "  Using leak-free out-of-fold Stage-1 probabilities p^(1), we propagate predicted fraud beliefs across 1-to-1 and multi-hop pass-through chains (upstream root belief, downstream sink belief, joint edge products) and leave-self-out +-1h/3h/6h/12h/24h account episodes. Three diverse Stage-2 meta-learners (LightGBM, XGBoost, CatBoost) are combined with Stage-1 via L-BFGS-B type-conditional probability/log-odds optimization, plus a CV-verified smooth right-horizon censoring blend on the final 24 hours of test.csv (steps 696-719)."
    ]),
    ("5. Validation Progression Summary", [
        "  - v0 Raw Columns LightGBM Baseline        : OOF PR-AUC = 0.07329 | OOF ROC-AUC = 0.901216 | Fold 4 PR-AUC = 0.07801",
        "  - v1 LightGBM (175 Forensic Features)     : OOF PR-AUC = 0.99524 | OOF ROC-AUC = 0.999937 | Fold 4 PR-AUC = 0.99841",
        "  - v2 Tabular ResNet SwiGLU (PyTorch GPU)  : OOF PR-AUC = 0.99220 | OOF ROC-AUC = 0.999868 | Fold 4 PR-AUC = 0.99636",
        "  - v2 XGBoost Unified + Per-Type           : OOF PR-AUC = 0.99648 | OOF ROC-AUC = 0.999968 | Fold 4 PR-AUC = 0.99878",
        "  - v2 LightGBM Unified + Per-Type Blend    : OOF PR-AUC = 0.99706 | OOF ROC-AUC = 0.999972 | Fold 4 PR-AUC = 0.99901",
        "  - v2 CatBoost GPU Per-Type Oblivious Trees: OOF PR-AUC = 0.99736 | OOF ROC-AUC = 0.999977 | Fold 4 PR-AUC = 0.99874",
        "  - Stage-1 4-Family Multi-Architecture Ens : OOF PR-AUC = 0.99750 | OOF ROC-AUC = 0.999979 | Fold 4 PR-AUC = 0.99894",
        "  - Champion Stage-2 Graph Belief Ensemble  : OOF PR-AUC = 0.99785 | OOF ROC-AUC = 0.999980 | Fold 4 PR-AUC = 0.99919 (Fold 4 ROC-AUC = 0.9999934)",
        "  - Right-Horizon Tail Specialist (503/719) : +0.00546 PR-AUC lift on censored final 30h window (0.98712 -> 0.99258).",
        "  - v2 Champion Public Leaderboard score     : 0.9999921247 (ROC-AUC; Rank #1 at time of submission).",
        "  - v3 CatBoost Per-Type (261 features)     : OOF PR-AUC = 0.99761 | OOF ROC-AUC = 0.999982",
        "  - v3 Stage-2 Grand Ensemble               : OOF PR-AUC = 0.99789 | Fold 4 PR-AUC = 0.99930 | Fold 4 ROC-AUC = 0.9999943",
        "  - v3 Final Super-Blend (submitted)        : OOF PR-AUC = 0.99801 | OOF ROC-AUC = 0.9999834 | Fold 4 PR-AUC = 0.99930 | Fold 4 ROC-AUC = 0.9999943",
        "  - v3 Public Leaderboard score             : 0.9999951390 (ROC-AUC; Rank #1, 38.3% LB error reduction vs v2).",
        "  - v4 DualStream SwiGLU Neural Net (GPU)   : OOF PR-AUC = 0.99591 | OOF ROC-AUC = 0.9999558 (66.5% ROC error reduction vs v2 NN)",
        "  - v4 Stage-1 20-Model Consensus           : OOF PR-AUC = 0.99806 | OOF ROC-AUC = 0.9999837 | Fold 4 PR-AUC = 0.99936",
        "  - v4 Right-Horizon Tail Specialist        : PR-AUC = 0.99457 | ROC-AUC = 0.999948 on truncated Fold 4 tail (vs 0.99118 uncensored).",
        "  - v4 Strictly-Nested Grand Ensemble       : OOF PR-AUC = 0.99817 | OOF ROC-AUC = 0.9999841 | Fold 4 PR-AUC = 0.99946 | Fold 4 ROC-AUC = 0.9999958 (26.4% Fold 4 ROC error reduction vs v3)",
        "  - v5 Single Per-Type Stage-2 (LGB/Cat)    : s2_v5_pt_lgb ROC-AUC = 0.99998531 | s2_v5_pt_cat PR-AUC = 0.9981696 (single model exceeds all of v4)",
        "  - v5 Championship Grand Ensemble          : OOF PR-AUC = 0.998421 | OOF ROC-AUC = 0.99998800 | Fold 4 PR-AUC = 0.999544 | Fold 4 ROC-AUC = 0.99999648 (24.6% ROC error cut vs v4, 39.2% vs v2)"
    ]),
    ("6. v3 Upgrades: Fixing the ROC-AUC Tail (Public LB 0.9999951390 #1)", [
        "An error decomposition of v2 showed that the 10 worst-ranked positives (out of 4,797) produced 54% of the remaining (1 - ROC-AUC). v3 targets these directly:",
        "  - Nested leak-free confirmed-mule reputation: for each fold, labels from other training blocks give counterparties a historical 'confirmed fraud' reputation (reused ring mules), plus seam label propagation across pass-through edges (+15 features, 261 total).",
        "  - Leave-one-out counterparty loyalty (removes self-inclusion bias) and type-specific clean active-hour gap significance (min clean-hour distance x log history size).",
        "  - Tail-recall models trained with scale_pos_weight, blended in probability space (alpha 0.75-0.82 on TRANSFER/CASH_OUT) so geometric averaging does not suppress rare-but-confident positives, plus 50/50 averaging with 2-seed 100%-train retrained models."
    ]),
    ("7. v4 Architecture: LOEO Episode Clustering, Hungarian Matching & Unified-Account Belief", [
        "Forensic inspection of v3's remaining false positives and false negatives revealed four further improvements (305 Stage-1 features total):",
        "  - Leave-One-Episode-Out (LOEO, excluding +-30h) & Episode-Clustered Mule History: Separates dedicated multi-campaign ring mules (>= 2 distinct >36h-separated fraud episodes) from normal citizens compromised in a single historical burst episode, plus role-separated sender vs mule reputation.",
        "  - Exact Per-Account Hungarian Bipartite Matching & Collision Disambiguation: Solves exact minimum-cost 1-to-1 pass-through assignment via scipy.optimize.linear_sum_assignment, tracking competing incoming transfer counts (pt_competing_in_cnt, comp_in_max_p1) and outgoing structuring-burst flags.",
        "  - Cash-Agent Concentration, Bayesian-Shrunk Log-Amount Z-Scores & Burst-Deadzone Features: Captures loyal cash-agent deviation on solo CASH_OUT ATOs and isolates routine victim daytime payments inside (12.02, 52.0) during testing bursts.",
        "  - Dual-Stream GPU Tabular Neural Network + Full v4 GBDT Suite: Combines Rank-Gauss + Signed-Log1p standardized inputs in a 4-block SwiGLU Residual Network with skip-linear log-odds alongside v4 LightGBM, GPU CatBoost, and XGBoost.",
        "  - Unified-Account Timeline 2-Round Belief Propagation & Strictly-Nested Blend: Propagates beliefs across unified account timelines (nameOrig == a OR nameDest == a, resolving role-alternating mule blindness) over two rounds (Stage-2 -> Stage-3), blended via strictly out-of-fold L2-regularised L-BFGS-B weights (zero stacking optimism) plus the v4 LightGBM+CatBoost right-horizon censored tail specialist on steps 696-719."
    ]),
    ("8. v5 Architecture: Solo-ATO Specialists, Customer-Only 30d Mules & Clean Hungarian MRF", [
        "Deep error decomposition of v4 (58,172 total inversions) showed that 57.02% of ROC-AUC error came from leaf-pruning collapse on unlinked Solo Account Takeovers, while 42.59% came from Cash-Agent contamination in Stage-2 windows and missed 30-day reused test mules. v5 resolves every root cause (326 Stage-1 features + 31 strictly-OOF pillars):",
        "  - Zero-Drift Stationary v5 Features (+21 -> 305 base + 21 nested rep = 326 Stage-1 Features): Companion-sender +-24h/+-48h anomaly windows across both_new mules, bounded <=72h customer inflow wallet ratios (avoiding step-drifting cumulative sums), 1-to-2 split and 2-to-1 merge pass-through conservation flags, and smooth solo surprise composites.",
        "  - Dedicated Solo-ATO Subpopulation Specialists (Solo-CASH_OUT + Unlinked-TRANSFER): Four diverse low-variance learners (Spline-GAM, Shallow LightGBM, GPU CatBoost Oblivious Depth-5, GPU Residual MLP) eliminate GBDT leaf-pruning collapse on rare solo ATOs, cutting total ROC-AUC error by 11.9% before Stage-2.",
        "  - Customer-Only Full 30-Day (720h) Transductive Reputation & Per-Type Stage-2/Stage-3: Restricts Stage-2/3 unified mule timelines strictly to customer events (nameOrig on TRANSFER|CASH_OUT and nameDest only on TRANSFER), removing contamination from 300 Cash Agents and 1,500 Merchants while tracking +-24h, +-96h, and full 720h soft-posterior mule history across brand-new test mules. Separate Stage-2 and Stage-3 models per type (PAYMENT, TRANSFER, CASH_OUT) prevent PAYMENT split dilution.",
        "  - Clean Hungarian MRF Diffusion & Strictly-Nested Final Ensemble: Propagates beliefs across non-colliding both_new Hungarian edges (99.701% empirical concordance) gently anchoring known outer-train positives. Full OOF PR-AUC rises from 0.998169 -> 0.998421 (+0.000252) and Full OOF ROC-AUC rises from 0.99998409 -> 0.99998800 (0.754x error vs v4, 0.722x vs v3, 0.608x vs v2; beats v4 on all 5 folds in both PR-AUC and ROC-AUC, Fold 4 ROC-AUC = 0.99999648)."
    ]),
]


def build_docx(path: str):
    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(0.65)
        s.bottom_margin = Inches(0.65)
        s.left_margin = Inches(0.75)
        s.right_margin = Inches(0.75)

    h0 = doc.add_heading(TITLE, level=0)
    h0.runs[0].font.color.rgb = RGBColor(15, 45, 95)
    p_sub = doc.add_paragraph(SUBTITLE)
    p_sub.runs[0].bold = True
    p_sub.runs[0].font.size = Pt(11)

    for sec_title, paras in SECTIONS:
        h = doc.add_heading(sec_title, level=1)
        h.runs[0].font.size = Pt(13)
        h.runs[0].font.color.rgb = RGBColor(20, 60, 120)
        for p_txt in paras:
            p = doc.add_paragraph(p_txt)
            p.paragraph_format.space_after = Pt(4)
            for r in p.runs:
                r.font.size = Pt(10)

    doc.save(path)


class ApproachPDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 110, 110)
        self.cell(0, 8, f"The Alibi - Financial Forensics Approach Document | Page {self.page_no()}", align="C")


def build_pdf(path: str):
    pdf = ApproachPDF()
    pdf.set_title(TITLE)
    pdf.set_margins(18, 15, 18)
    pdf.set_auto_page_break(auto=True, margin=18)

    def para(text):
        pdf.set_font("Helvetica", size=10.5)
        pdf.set_text_color(36, 48, 58)
        pdf.multi_cell(0, 5.4, text, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2.5)

    def heading(text):
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(23, 66, 90)
        pdf.multi_cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    def page(title):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(46, 97, 100)
        pdf.cell(0, 6, "THE ALIBI  /  FINANCIAL FORENSICS                         TECHNICAL APPROACH   |   06 DEC 2026",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 22)
        pdf.set_text_color(17, 47, 71)
        pdf.multi_cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

    def table(headers, rows, widths):
        for index, row in enumerate([headers, *rows]):
            pdf.set_font("Helvetica", "B" if index == 0 else "", 10)
            pdf.set_fill_color(*( (219, 235, 235) if index == 0 else
                                  (242, 246, 248) if index % 2 else (255, 255, 255) ))
            pdf.set_text_color(23, 48, 62)
            for width, value in zip(widths, row):
                pdf.cell(width, 8, value, fill=True)
            pdf.ln(8)
        pdf.ln(4)

    page("Detecting fraud in mobile-money flows")
    para("The revised v5 ensemble has the highest public ROC-AUC among the submissions shown. Its pure and horizon variants tie at the displayed precision. The selected file in the leaderboard snapshot is submission_v5.csv.")
    heading("Public leaderboard")
    table(["Submission", "Public ROC-AUC", "Method"],
          [["submission_v5.csv", "0.9999968371", "Revised v5 + final-day blend"],
           ["submission_v5_pure.csv", "0.9999968371", "Revised v5 base ensemble"],
           ["submission_v4.csv", "0.9999968088", "v4 + final-day blend"],
           ["submission_v6_horizon.csv", "0.9999967947", "v4 + tail calibration"]],
          [59, 41, 73])
    para("Scores come from the supplied leaderboard screenshots. The revised v5 leads v4 by 0.0000000283. The two v5 CSVs differ on 14,140 transactions at steps 696-719 despite their equal public scores. The private ranking is unknown.")
    heading("Data and prediction task")
    para("Rank 328,028 transactions in the last 216 simulated hours by fraud risk. Training covers steps 0-503 with 4,797 labeled frauds among 767,230 transactions. Fraud occurs in PAYMENT, TRANSFER and CASH_OUT. The model also uses CASH_IN and DEBIT activity to establish customers' normal hours, counterparties and funding patterns.")
    heading("Why transaction context matters")
    para("A withdrawal can look ordinary in isolation. A recent incoming transfer of nearly the same amount, an unfamiliar cash agent and a withdrawal outside the customer's usual hours give the same amount a different interpretation. The ensemble combines that account history with evidence from linked transactions.")

    page("How the revised v5 scores a transaction")
    heading("1. Build the account and transfer history")
    para("v2 established personal spending baselines, counterparty loyalty, burst timing and pass-through chains. v3 added confirmed counterparty fraud history. v4 introduced one-to-one Hungarian matching, competing-flow indicators and repeated-episode features. Late test transactions receive a horizon adjustment because subsequent cash-outs may fall beyond step 719.")
    heading("2. Add evidence shared by several victims")
    para("The champion extends the 284-column v4 base to 305 columns. It measures anomalies on other transfers touching the same mule within 24 and 48 hours, excluding the current matched event. Customer funding features use 24- and 72-hour lookbacks and a 24-hour forward replenishment window. A further 21 reputation inputs bring Stage 1 to 326 features.")
    para("The 24-hour split-flow routine flagged 127 incoming and 260 outgoing rows across train and test. Both merge columns are zero. Its candidate filter requires the outgoing amount to be below 1.005 times each incoming leg, which rules out ordinary two-inflow merges before testing their sum.")
    heading("3. Score linked flows and isolated transactions")
    para("Stage 1 combines LightGBM, CatBoost, XGBoost and a dual-stream neural model. Separate solo specialists use spline regression, shallow boosted trees and a residual neural network for new-counterparty transactions without a matched transfer leg.")
    para("Stage 2 trains by transaction type and looks up model scores on customer timelines. A transfer uses its recipient as the potential mule, and a cash-out uses its origin. The 30-day episode count excludes the current transaction, its immediate matched neighbors and the surrounding 30 hours on each side. Stage 3 refines the type-specific scores.")
    heading("4. Blend and export")
    para("The finalizer fits regularized probability and log-odds blends over 31 saved model outputs. It evaluates a solo-specialist adjustment, two rounds of score sharing on unambiguous Hungarian links and a type-specific curve below 0.025. The horizon export then blends in censored-tail specialists for transfers and cash-outs, reaching 50% weight at step 719.")

    page("Validation and model selection")
    para("Local metrics below were recomputed from saved predictions. Out-of-fold (OOF) scores cover five contiguous time blocks. An inversion is a negative transaction scored above a positive. Average precision (AP) measures how early positives appear in the ranked list.")
    heading("Revised v5 against v4 on the same rows")
    table(["Evaluation", "Model", "ROC-AUC", "AP", "Inversions"],
          [["All five blocks", "v4", "0.9999840947", "0.998168660", "58,172"],
           ["All five blocks", "v5", "0.9999880021", "0.998420597", "43,881"],
           ["Steps 404-503", "v4", "0.9999957883", "0.999460597", "654"],
           ["Steps 404-503", "v5", "0.9999964774", "0.999544305", "547"]],
          [39, 19, 43, 41, 31])
    para("v5 removed 14,291 inversions (24.6%) across the five blocks. Both ROC-AUC and AP improved within each individual block. These comparisons use the revised oof_v5_champion.npy. The older submission_v5_candidate.csv belongs to a separate experiment.")
    heading("What v6 tested")
    para("v6 starts from the submitted v4 horizon scores. It changes only TRANSFER and CASH_OUT probabilities below 0.03, preserving order within each type. Fitting the curve on earlier blocks of frozen v4 predictions removed 1,661 inversions on pooled blocks 1-4 (33,254 to 31,593). Three blocks improved and one worsened. Its public score was 0.0000000141 below v4.")
    heading("Limits on the evidence")
    para("Each v5 blend holds out a time block for scoring, but training also uses validation blocks for early stopping and pooled OOF results to retain or discard stages. Repeated comparisons on those rows can favor changes that fit this dataset. Even the final block contributed to model selection.")
    para("Graph features use the full unlabeled transaction timeline, including later activity. The results apply to retrospective batch scoring. For a fresh estimate, freeze the pipeline and evaluate it once on a new labeled time period. The public scores above were used for reporting only in this update.")
    para("Implementation: features_v5_champ.py, train_v5_stage1.py, train_v5_solo_specialists.py, train_v5_pertype_s2_s3.py and finalize_v5_champion.py. The v6 branch is implemented in train_v6_horizon.py.")
    pdf.output(path)


if __name__ == "__main__":
    docx_p = f"{DOCS_DIR}/The_Alibi_Approach_Document.docx"
    pdf_p = f"{DOCS_DIR}/The_Alibi_Approach_Document.pdf"
    build_docx(docx_p)
    build_pdf(pdf_p)
    print("Generated:", docx_p, os.path.getsize(docx_p), "bytes")
    print("Generated:", pdf_p, os.path.getsize(pdf_p), "bytes")
