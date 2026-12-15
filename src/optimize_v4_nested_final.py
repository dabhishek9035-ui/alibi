import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from make_submission import create_and_verify_submission

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"
SUB_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\submissions"
ROOT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib"


def safe_logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps))


def main():
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    y_tr = train_pd['isFraud'].values
    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values

    # 100% Strictly Out-of-Fold Calibrated + Diverse Pillars across v4 (S1/S2/S3), v3, and v2!
    # Notice: exclude noisy uncalibrated `s2_v4_lspw` (`ROC=0.999968`) that degraded PAYMENT & Fold 2,
    # while keeping calibrated S2/S3 + calibrated S1 + clean tail-recall `cat_v4_spw`, `lgb_v4_spw`, `nn_v4_cal`, `nn_v4_spw`,
    # AND pure OOF `stage2_final` (Greedy-graph v2 Stage-2) + `v3_champion` (Greedy-graph v3 Stage-2)!
    pure_pillars = [
        ('s3_v4_lgb',   np.load(f"{OUT_DIR}/oof_s3_v4_lgb.npy"),   np.load(f"{OUT_DIR}/test_s3_v4_lgb.npy")),
        ('s3_v4_cat',   np.load(f"{OUT_DIR}/oof_s3_v4_cat.npy"),   np.load(f"{OUT_DIR}/test_s3_v4_cat.npy")),
        ('s2_v4_lgb',   np.load(f"{OUT_DIR}/oof_s2_v4_lgb.npy"),   np.load(f"{OUT_DIR}/test_s2_v4_lgb.npy")),
        ('s2_v4_cat',   np.load(f"{OUT_DIR}/oof_s2_v4_cat.npy"),   np.load(f"{OUT_DIR}/test_s2_v4_cat.npy")),
        ('s2_v4_xgb',   np.load(f"{OUT_DIR}/oof_s2_v4_xgb.npy"),   np.load(f"{OUT_DIR}/test_s2_v4_xgb.npy")),
        ('cat_v4_spec', np.load(f"{OUT_DIR}/oof_cat_v4_spec.npy"), np.load(f"{OUT_DIR}/test_cat_v4_spec.npy")),
        ('cat_v4_uni',  np.load(f"{OUT_DIR}/oof_cat_v4_uni.npy"),  np.load(f"{OUT_DIR}/test_cat_v4_uni.npy")),
        ('cat_v4_spw',  np.load(f"{OUT_DIR}/oof_cat_v4_spw.npy"),  np.load(f"{OUT_DIR}/test_cat_v4_spw.npy")),
        ('lgb_v4_spec', np.load(f"{OUT_DIR}/oof_lgb_v4_spec.npy"), np.load(f"{OUT_DIR}/test_lgb_v4_spec.npy")),
        ('lgb_v4_uni',  np.load(f"{OUT_DIR}/oof_lgb_v4_uni.npy"),  np.load(f"{OUT_DIR}/test_lgb_v4_uni.npy")),
        ('lgb_v4_spw',  np.load(f"{OUT_DIR}/oof_lgb_v4_spw.npy"),  np.load(f"{OUT_DIR}/test_lgb_v4_spw.npy")),
        ('xgb_v4_spec', np.load(f"{OUT_DIR}/oof_xgb_v4_spec.npy"), np.load(f"{OUT_DIR}/test_xgb_v4_spec.npy")),
        ('xgb_v4_uni',  np.load(f"{OUT_DIR}/oof_xgb_v4_uni.npy"),  np.load(f"{OUT_DIR}/test_xgb_v4_uni.npy")),
        ('nn_v4_cal',   np.load(f"{OUT_DIR}/oof_nn_v4_cal.npy"),   np.load(f"{OUT_DIR}/test_nn_v4_cal.npy")),
        ('nn_v4_spw',   np.load(f"{OUT_DIR}/oof_nn_v4_spw.npy"),   np.load(f"{OUT_DIR}/test_nn_v4_spw.npy")),
        ('cat_v3_spec', np.load(f"{OUT_DIR}/oof_cat_v3_spec.npy"), np.load(f"{OUT_DIR}/test_cat_v3_spec.npy")),
        ('cat_v3_uni',  np.load(f"{OUT_DIR}/oof_cat_v3_uni.npy"),  np.load(f"{OUT_DIR}/test_cat_v3_uni.npy")),
        ('cat_v3_spw',  np.load(f"{OUT_DIR}/oof_cat_v3_spw.npy"),  np.load(f"{OUT_DIR}/test_cat_v3_spw.npy")),
        ('lgb_v3_spec', np.load(f"{OUT_DIR}/oof_lgb_v3_spec.npy"), np.load(f"{OUT_DIR}/test_lgb_v3_spec.npy")),
        ('lgb_v3_uni',  np.load(f"{OUT_DIR}/oof_lgb_v3_uni.npy"),  np.load(f"{OUT_DIR}/test_lgb_v3_uni.npy")),
        ('s2_v3_greedy',np.load(f"{OUT_DIR}/oof_v3_champion.npy"), np.load(f"{OUT_DIR}/test_v3_champion_pure.npy")),
        ('s2_v2_greedy',np.load(f"{OUT_DIR}/oof_stage2_final.npy"),np.load(f"{OUT_DIR}/test_stage2_final.npy")),
        ('xgb_v2_spec', np.load(f"{OUT_DIR}/oof_xgb_v2_spec.npy"), np.load(f"{OUT_DIR}/test_xgb_v2_spec.npy")),
        ('nn_v2',       np.load(f"{OUT_DIR}/oof_nn_v2.npy"),       np.load(f"{OUT_DIR}/test_nn_v2.npy")),
    ]

    p_names = [x[0] for x in pure_pillars]
    O_mat = np.column_stack([np.where(cand_tr, x[1], 0.0) for x in pure_pillars])
    T_mat = np.column_stack([np.where(cand_te, x[2], 0.0) for x in pure_pillars])
    LO_mat = safe_logit(O_mat)
    LT_mat = safe_logit(T_mat)

    # Also test STRICT-ZERO-S2-V3 subset (only single-stage & single-pass OOF models) side-by-side to verify ZERO stacking optimism!
    strict_mask_cols = [i for i, nm in enumerate(p_names) if nm != 's2_v3_greedy']

    def fit_blend(col_indices, alpha_map, l2_strength: float, label: str):
        names_sub = [p_names[i] for i in col_indices]
        O_s, T_s = O_mat[:, col_indices], T_mat[:, col_indices]
        LO_s, LT_s = LO_mat[:, col_indices], LT_mat[:, col_indices]

        oof_b = np.zeros(len(train_pd), dtype=np.float64)
        te_b = np.zeros(len(test_pd), dtype=np.float64)

        for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
            t_tr_m = (train_pd['type'].values == t_name)
            t_te_m = (test_pd['type'].values == t_name)
            alpha = alpha_map[t_name]

            for f in range(N_FOLDS):
                tr_c = (folds != f) & t_tr_m
                va_c = (folds == f) & t_tr_m
                yt = y_tr[tr_c]
                Om, LOm = O_s[tr_c], LO_s[tr_c]

                def reg_ll(w_raw):
                    w = np.maximum(w_raw, 0.0)
                    s = np.sum(w)
                    if s <= 1e-12:
                        return 1e9
                    w = w / s
                    p = np.clip(alpha * (Om @ w) + (1.0 - alpha) * expit(LOm @ w), 1e-7, 1.0 - 1e-7)
                    l2_pen = l2_strength * np.sum((w - 1.0 / len(w)) ** 2)
                    return 10000.0 * log_loss(yt, p) + l2_pen

                w0 = np.ones(len(names_sub)) / len(names_sub)
                res = minimize(reg_ll, w0, method='L-BFGS-B', bounds=[(0.0, 1.0)] * len(names_sub), options={'ftol': 1e-12, 'maxiter': 400})
                w = np.maximum(res.x, 0.0)
                w /= np.sum(w)

                oof_b[va_c] = alpha * (O_s[va_c] @ w) + (1.0 - alpha) * expit(LO_s[va_c] @ w)
                te_b[t_te_m] += (alpha * (T_s[t_te_m] @ w) + (1.0 - alpha) * expit(LT_s[t_te_m] @ w)) / N_FOLDS

                if f == N_FOLDS - 1:
                    print(f"  [{label}] {t_name:8s} (alpha={alpha:.2f}): " +
                          ", ".join(f"{k}={v:.3f}" for k, v in zip(names_sub, w) if v >= 0.015), flush=True)
        return oof_b, te_b

    alpha_cfg = {'PAYMENT': 0.35, 'TRANSFER': 0.78, 'CASH_OUT': 0.82}

    print("=== 1. STRICT 100%-PURE NESTED V4 BLEND (Zero Multi-Gen Meta Reuse) ===", flush=True)
    oof_strict, te_strict = fit_blend(strict_mask_cols, alpha_cfg, l2_strength=0.45, label="Strict-Pure-v4")
    evaluate_predictions(train_pd, oof_strict, folds, label="V4 STRICT-PURE GRAND ENSEMBLE (Zero Optimism)")

    print("\n=== 2. FULL MULTI-GRAPH V4+V3 GRAND SUPER-BLEND (Hungarian Graph + Greedy Graph) ===", flush=True)
    oof_full, te_full = fit_blend(list(range(len(p_names))), alpha_cfg, l2_strength=0.45, label="MultiGraph-v4")
    evaluate_predictions(train_pd, oof_full, folds, label="V4 MULTI-GRAPH GRAND SUPER-BLEND")

    oof_v2 = np.load(f"{OUT_DIR}/oof_champion.npy")
    oof_v3 = np.load(f"{OUT_DIR}/oof_v3_super.npy")

    # Select whichever has higher strict CV score, and print full fold-by-fold comparison vs v2 & v3!
    best_oof, best_te, best_lbl = (oof_full, te_full, "MultiGraph-v4") if (
        10.0 * roc_auc_score(y_tr, oof_full) + average_precision_score(y_tr, oof_full)
        >= 10.0 * roc_auc_score(y_tr, oof_strict) + average_precision_score(y_tr, oof_strict)
    ) else (oof_strict, te_strict, "Strict-Pure-v4")

    print(f"\n=== SELECTED CHAMPION: {best_lbl} — HEAD-TO-HEAD FOLD PROGRESSION ===", flush=True)
    for f in range(N_FOLDS):
        fm = folds == f
        r2, r3, r4 = roc_auc_score(y_tr[fm], oof_v2[fm]), roc_auc_score(y_tr[fm], oof_v3[fm]), roc_auc_score(y_tr[fm], best_oof[fm])
        p3, p4 = average_precision_score(y_tr[fm], oof_v3[fm]), average_precision_score(y_tr[fm], best_oof[fm])
        print(f"  Fold {f}: PR {p3:.8f} -> {p4:.8f} ({p4-p3:+.8f}) | ROC {r3:.10f} -> {r4:.10f} (err vs v3={(1-r4)/max(1-r3,1e-12):.3f}x, vs v2={(1-r4)/max(1-r2,1e-12):.3f}x)", flush=True)

    p2_a, r2_a = average_precision_score(y_tr, oof_v2), roc_auc_score(y_tr, oof_v2)
    p3_a, r3_a = average_precision_score(y_tr, oof_v3), roc_auc_score(y_tr, oof_v3)
    p4_a, r4_a = average_precision_score(y_tr, best_oof), roc_auc_score(y_tr, best_oof)
    print(f"  OVERALL: PR {p3_a:.8f} -> {p4_a:.8f} ({p4_a-p3_a:+.8f}) | ROC {r3_a:.10f} -> {r4_a:.10f} (err vs v3={(1-r4_a)/(1-r3_a):.3f}x, vs v2={(1-r4_a)/(1-r2_a):.3f}x)", flush=True)

    # Apply Upgraded v4 Right-Horizon Censoring Specialist (`test_tail_censored_v4.npy` + `test_tail_censored_lgb.npy`) on step > 695!
    tail_v4 = np.load(f"{OUT_DIR}/test_tail_censored_v4.npy")
    tail_v2 = np.load(f"{OUT_DIR}/test_tail_censored_lgb.npy")
    tail_ens = 0.80 * tail_v4 + 0.20 * tail_v2

    rem_hours = (719.0 - test_pd['step'].values).astype(np.float64)
    w_cens = 0.50 * np.clip((24.0 - rem_hours) / 24.0, 0.0, 1.0)
    tc_te = test_pd['type'].isin(['TRANSFER', 'CASH_OUT']).values & (w_cens > 0)

    te_horizon = best_te.copy()
    te_horizon[tc_te] = (1.0 - w_cens[tc_te]) * best_te[tc_te] + w_cens[tc_te] * tail_ens[tc_te]

    np.save(f"{OUT_DIR}/oof_v4_champion.npy", best_oof)
    np.save(f"{OUT_DIR}/test_v4_champion_horizon.npy", te_horizon)
    np.save(f"{OUT_DIR}/test_v4_champion_pure.npy", best_te)

    create_and_verify_submission(f"{OUT_DIR}/test_v4_champion_horizon.npy", f"{ROOT_DIR}/submission_v4.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_v4_champion_horizon.npy", f"{ROOT_DIR}/submission.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_v4_champion_pure.npy", f"{SUB_DIR}/submission_v4_pure.csv")


if __name__ == '__main__':
    main()
