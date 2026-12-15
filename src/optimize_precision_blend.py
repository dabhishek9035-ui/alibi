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


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps))


def main():
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    y_all = train_pd['isFraud'].values
    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_mask = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te_mask = test_pd['type'].isin(CANDIDATE_TYPES).values

    names = [
        'stage2_final',
        'cat_v2_spec', 'cat_v2_uni',
        'lgb_v2_spec', 'lgb_v2_uni',
        'xgb_v2_spec', 'xgb_v2_uni',
        'nn_v2',
    ]
    O_list, T_list = [], []
    for m in names:
        o = np.load(f"{OUT_DIR}/oof_{m}.npy")
        t = np.load(f"{OUT_DIR}/test_{m}.npy")
        o[~cand_mask] = 0.0
        t[~cand_te_mask] = 0.0
        O_list.append(o)
        T_list.append(t)

    O_mat = np.column_stack(O_list)
    T_mat = np.column_stack(T_list)
    LO_mat = safe_logit(O_mat)
    LT_mat = safe_logit(T_mat)

    oof_opt = np.zeros(len(train_pd), dtype=np.float64)
    test_opt = np.zeros(len(test_pd), dtype=np.float64)

    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        for f in range(N_FOLDS):
            tr_c = (folds != f) & t_tr_m
            va_c = (folds == f) & t_tr_m
            yt = y_all[tr_c]
            Om = O_mat[tr_c]
            LOm = LO_mat[tr_c]

            def obj(v):
                w = np.maximum(v[:-1], 0.0)
                s = np.sum(w)
                if s <= 1e-12:
                    return 1e9
                w = w / s
                alpha = np.clip(v[-1], 0.0, 1.0)
                p = alpha * (Om @ w) + (1.0 - alpha) * expit(LOm @ w)
                # Scale by 10,000 so gradient norm >> ftol!
                return 10000.0 * log_loss(yt, np.clip(p, 1e-7, 1.0 - 1e-7))

            init_w = np.array([0.55, 0.12, 0.08, 0.10, 0.05, 0.05, 0.03, 0.02, 0.50])
            bnds = [(0.0, 1.0)] * len(init_w)
            res = minimize(obj, init_w, method='L-BFGS-B', bounds=bnds, options={'ftol': 1e-12, 'gtol': 1e-10, 'maxiter': 500})
            w = np.maximum(res.x[:-1], 0.0)
            w = w / np.sum(w)
            alpha = np.clip(res.x[-1], 0.0, 1.0)

            oof_opt[va_c] = alpha * (O_mat[va_c] @ w) + (1.0 - alpha) * expit(LO_mat[va_c] @ w)
            test_opt[t_te_m] += (alpha * (T_mat[t_te_m] @ w) + (1.0 - alpha) * expit(LT_mat[t_te_m] @ w)) / N_FOLDS

            if f == N_FOLDS - 1:
                print(f"  Precision Weights [{t_name:8s}] (alpha={alpha:.3f}): " +
                      ", ".join(f"{k}={val:.3f}" for k, val in zip(names, w) if val >= 0.005))

    # Cross-type probability temperature alignment check (strictly out-of-fold!)
    # Compare oof_stage2_final vs oof_opt
    s2_raw = O_mat[:, 0]
    print("\n=== COMPARISON: Uniform Stage-2 vs L-BFGS-B Precision Type-Optimal Blend ===")
    print(f"  Uniform Stage-2 : OOF PR-AUC = {average_precision_score(y_all, s2_raw):.8f} | OOF ROC-AUC = {roc_auc_score(y_all, s2_raw):.10f}")
    print(f"  Precision Blend : OOF PR-AUC = {average_precision_score(y_all, oof_opt):.8f} | OOF ROC-AUC = {roc_auc_score(y_all, oof_opt):.10f}")

    # Pick whichever has higher OOF PR-AUC (or convex combination if even better!)
    best_a, best_ap = 0.0, average_precision_score(y_all, s2_raw)
    for a in np.linspace(0.0, 1.0, 21):
        cand_p = (1 - a) * s2_raw + a * oof_opt
        ap = average_precision_score(y_all, cand_p)
        if ap > best_ap:
            best_ap = ap
            best_a = a
    print(f"  Best mix alpha={best_a:.2f}: OOF PR-AUC = {best_ap:.8f}")

    champion_oof = (1.0 - best_a) * s2_raw + best_a * oof_opt
    champion_test_pure = (1.0 - best_a) * T_mat[:, 0] + best_a * test_opt

    evaluate_predictions(train_pd, champion_oof, folds, label="CHAMPION PRECISION GRAND ENSEMBLE")
    print("\n=== PER-FOLD ROC-AUC OF CHAMPION ENSEMBLE ===")
    for f in range(N_FOLDS):
        fm = folds == f
        print(f"  Fold {f}: PR-AUC = {average_precision_score(y_all[fm], champion_oof[fm]):.8f} | ROC-AUC = {roc_auc_score(y_all[fm], champion_oof[fm]):.10f}")

    # Apply CV-verified Smooth Right-Horizon Censoring Correction to test tail (step > 695)
    tail_preds = np.load(f"{OUT_DIR}/test_tail_censored_lgb.npy")
    rem_hours = (719.0 - test_pd['step'].values).astype(np.float64)
    w_cens = 0.55 * np.clip((24.0 - rem_hours) / 24.0, 0.0, 1.0)
    tc_te = test_pd['type'].isin(['TRANSFER', 'CASH_OUT']).values & (w_cens > 0)

    champion_test_horizon = champion_test_pure.copy()
    champion_test_horizon[tc_te] = (
        (1.0 - w_cens[tc_te]) * champion_test_pure[tc_te] + w_cens[tc_te] * tail_preds[tc_te]
    )

    np.save(f"{OUT_DIR}/oof_champion.npy", champion_oof)
    np.save(f"{OUT_DIR}/test_champion_horizon.npy", champion_test_horizon)
    np.save(f"{OUT_DIR}/test_champion_pure.npy", champion_test_pure)

    # Generate & verify final submissions!
    create_and_verify_submission(f"{OUT_DIR}/test_champion_horizon.npy", f"{ROOT_DIR}/submission.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_champion_horizon.npy", f"{SUB_DIR}/submission_champion_horizon.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_champion_pure.npy", f"{SUB_DIR}/submission_champion_pure.csv")


if __name__ == '__main__':
    main()
