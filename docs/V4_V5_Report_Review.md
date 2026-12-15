# Implementation review of The Alibi forensic audit report

Reviewed the DOCX in Downloads against the local v4 and revised v5 pipelines. The primary submission is the champion produced by `finalize_v5_champion.py`. The older v5 candidate from `train_v5.py` is a separate experiment.

## Verified results

| Check | v4 | Revised v5 |
|---|---:|---:|
| Full out-of-fold ROC-AUC | 0.9999840947 | 0.9999880021 |
| Full out-of-fold average precision | 0.9981686604 | 0.9984205967 |
| Final block ROC-AUC | 0.9999957883 | 0.9999964774 |
| Final block average precision | 0.9994605971 | 0.9995443048 |
| Precision / recall / F1 at 0.50 | .987035 / .983948 / .985489 | .986195 / .982906 / .984548 |
| False positives at 0.50 | 62 | 66 |
| Public ROC-AUC shown in supplied screenshots | 0.9999968088 | 0.9999968371 |

The v5 best-F1 value of 0.985661 and 70 false positives among its top 4,797 scores also reproduce. All 328,028 IDs in each named CSV match both test and sample submission order. Each score matches its corresponding saved horizon prediction rounded to eight decimals. Both local SHA-256 digests begin with the values printed in the report. The labeled data contain 4,797 positives in 767,230 rows. Both raw files passed missing-value and duplicate-row checks.

## Corrections by report section

| Location | Finding and correction |
|---|---|
| 1.2, 1.3, 1.5 and 3. Stage-1 inputs | v4 has 284 base columns plus 21 label-derived reputation columns, giving 305. v5 has 305 base columns plus the same 21, giving 326. The neural inputs also include three type indicators. The counts 305 and 326 already include reputation. Only the base matrices can be described as label-free. Fold-specific reputation maps use labels outside the held-out block, including known labels on linked transactions. |
| 1.3 and 1.5. Timing and validation | Describe the evaluation as five contiguous blocked folds. Each base fit holds out a block. For the first four folds, the complementary training set includes later dates. The last fold trains the base estimators on earlier rows, but its labels are used for early stopping and its results contribute to ensemble selection. Graph features also use the unlabeled train and test timeline. Cached OOF scores are pooled before downstream graph construction, so row-wise OOF alone does not establish fresh outer-fold isolation for the entire stack. Replace “Chronological Generalization Proof” with “Blocked validation and horizon stress test.” |
| 1.3 and 1.5. Exclusion rules | The customer-only account summary excludes the current transaction and matched neighbors. The separate high-confidence episode count also excludes the surrounding 30 hours. Other graph inputs explicitly include partner predictions. The clean modality median is a grouped median and can include the row itself. Limit leave-one-out claims to the features that implement them. |
| 1.5. Censoring and public/private periods | The horizon trainer rebuilds base features on five raw-data prefixes. It attaches reputation computed using the wider graph and masks selected downstream values when a forward link disappears. Describe this as a prefix-truncated base-feature stress test. The two submitted v5 variants differ on 14,140 rows in steps 696–719 and tied at the displayed public precision. That tie cannot identify the private rows. Cite organizer documentation separately for the official split. |
| 1.3, 1.4 and 3. Split/merge matching | Across 1,095,258 rows the saved v5 features flagged 127 incoming split rows and 260 outgoing split rows. Both merge columns are entirely zero. The current prefilter requires the outflow to be below 1.005 times each individual inflow before testing the sum. Report that merge flags were implemented but supplied no observed merge signal. |
| 1.5 and 3. Model inventory | v4 has ten named Stage-1 output arrays across four families. The finalizer evaluates 23- and 24-input variants and selects using pooled OOF metrics. The earlier project approach notes name the strict variant. Without a run log, describe both candidates rather than asserting 24 inputs in the selected fit. v5 Stage 1 has five named outputs. Stage 2 has four per-type model families, and Stage 3 has two, LightGBM and CatBoost. The final v5 blend loads 31 candidate outputs, including earlier generations. Describe v4 and v5 as distinct submissions with shared components. |
| 1.5. Component metric ranges | The ten saved v4 Stage-1 outputs span ROC-AUC 0.99995419–0.99997988. The table's lower bound of 0.999956 is too high. The stated v5 Stage-1 and Stage-2/3 ranges agree to the reported precision. |
| 1.4 and 2. Solo account takeover | Under the implemented solo-cash-out mask there are 33 labeled positives among 17,171 rows. This subset accounts for 48.21% of v4 inversions. The roadmap's 57.02% figure refers to a broader unlinked-solo grouping. The reported subset ROC-AUC of 0.99387 is for the standalone solo specialist. The final v5 champion gives 0.99282 on that mask, versus 0.98975 for v4. |
| 1.1–1.4 and 2. Strength of evidence | The 550/663 count reproduces with the pure v4 test scores above 0.95 and the documented sender/recipient role rule. These are predicted mule accounts. Test labels are unavailable. Across the 1,034 accounts with six or fewer appearances, all 1,719 observed training transactions touching such accounts were labeled fraud, but 306 of the accounts appear only in test. Qualify the statement that all such accounts are confirmed mules. The 99.701% concordance does reproduce on 3,674 of 3,685 clean labeled forward edges. Neither observation isolates a single feature's contribution to AP. |
| 1.2–1.4. Smaller feature definitions | The spline model uses quantile transformation, spline expansion and logistic regression. The neural dual stream uses both rank-Gauss and signed-log inputs. The payment deadzone checks type, amount and at least two nearby micro-probes, with no explicit daytime condition. The v4 unified-account features use names such as `uo_w96_indep_max`. The revised v5 customer summaries use names such as `cust_orig_w96_max`. Missing links can be -1, while counts and several other summaries use zero. |
| 2 and 3. Interpretation of scores | PAYMENT is 54.18% of the three candidate transaction types and 45.14% of all training rows. The 42.6% error attribution concerns a subgroup in the exploratory analysis. A controlled ablation would be needed to attribute the entire share to timeline contamination. The single v5 Stage-2 CatBoost AP of 0.99816961 narrowly exceeds the v4 champion's 0.99816866. State which model and metric were compared. |
| 3–5. Reproduction and submission identity | Distinguish verified local CSV regeneration from a clean end-to-end GPU training replay. The local hash prefixes and screenshot scores match; Kaggle-side file identity, upload timestamps and current selection require the team's account records. The submitted code uses cached artifacts, machine-specific paths and GPU training. A fixed seed alone does not establish byte-identical retraining. Section 3 provides upload dates without submission IDs. The downloaded document still contains a signature placeholder and an unchecked team-details box despite populated team fields. |

## Suggested validation wording

“We evaluated the models on five contiguous time blocks. Base-model reputation features were calculated with fold-specific label exclusions. We built transaction graphs from the available unlabeled batch, including the test period. Validation labels informed early stopping, and pooled out-of-fold results informed model selection. We report final-block metrics and a separate prefix-truncated horizon stress test as local evaluations.”

## Implementation references

- `src/reputation_v4.py`, `compute_nested_reputation_v4` and seam features.
- `src/features_v2.py` and `src/features_v4.py`, grouped baselines, matching, episode and burst features.
- `src/features_v5_champ.py`, `compute_split_merge_flags` and customer wallet features.
- `src/train_v5_stage1.py` and `src/train_v5_solo_specialists.py`, Stage-1 inputs, scaling and subgroup masks.
- `src/train_v5_pertype_s2_s3.py`, customer event exclusions, S2/S3 matrices, per-type training and early stopping.
- `src/optimize_v4_nested_final.py` and `src/finalize_v5_champion.py`, candidate lists, stage retention and submission exports.
- `src/train_tail_censored_v4.py`, prefix-truncated inputs and attached reputation.
- `next_steps.md`, exploratory subgroup definitions and error attributions.
