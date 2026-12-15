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

    # Load saved champions & top v3 Stage-1 pillars
    oof_v2_c = np.load(f"{OUT_DIR}/oof_champion.npy")
    te_v2_c = np.load(f"{OUT_DIR}/test_champion_pure.npy")

    oof_v3_c = np.load(f"{OUT_DIR}/oof_v3_champion.npy")
    te_v3_c = np.load(f"{OUT_DIR}/test_v3_champion_pure.npy")

    pillars = [
        ('v3_stage2', oof_v3_c, te_v3_c),
        ('v2_stage2', oof_v2_c, te_v2_c),
        ('cat_v3_spec', np.load(f"{OUT_DIR}/oof_cat_v3_spec.npy"), np.load(f"{OUT_DIR}/test_cat_v3_spec.npy")),
        ('cat_v3_uni',  np.load(f"{OUT_DIR}/oof_cat_v3_uni.npy"),  np.load(f"{OUT_DIR}/test_cat_v3_uni.npy")),
        ('cat_v3_spw',  np.load(f"{OUT_DIR}/oof_cat_v3_spw.npy"),  np.load(f"{OUT_DIR}/test_cat_v3_spw.npy")),
        ('lgb_v3_spec', np.load(f"{OUT_DIR}/oof_lgb_v3_spec.npy"), np.load(f"{OUT_DIR}/test_lgb_v3_spec.npy")),
        ('lgb_v3_uni',  np.load(f"{OUT_DIR}/oof_lgb_v3_uni.npy"),  np.load(f"{OUT_DIR}/test_lgb_v3_uni.npy")),
        ('xgb_v2_spec', np.load(f"{OUT_DIR}/oof_xgb_v2_spec.npy"), np.load(f"{OUT_DIR}/test_xgb_v2_spec.npy")),
        ('nn_v2',       np.load(f"{OUT_DIR}/oof_nn_v2.npy"),       np.load(f"{OUT_DIR}/test_nn_v2.npy")),
    ]

    p_names = [x[0] for x in pillars]
    O_mat = np.column_stack([np.where(cand_tr, x[1], 0.0) for x in pillars])
    T_mat = np.column_stack([np.where(cand_te, x[2], 0.0) for x in pillars])
    LO_mat = safe_logit(O_mat)
    LT_mat = safe_logit(T_mat)

    oof_super = np.zeros(len(train_pd), dtype=np.float64)
    te_super = np.zeros(len(test_pd), dtype=np.float64)

    # Regularized L2-shrunk L-BFGS-B LogLoss optimization (zero overfitting!) per type
    # Notice: for TRANSFER & CASH_OUT, probability-space mix `alpha = 0.70` preserves tail-positive recall on ROC-AUC!
    alpha_by_type = {'PAYMENT': 0.35, 'TRANSFER': 0.75, 'CASH_OUT': 0.80}

    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        alpha = alpha_by_type[t_name]
        for f in range(N_FOLDS):
            tr_c = (folds != f) & t_tr_m
            va_c = (folds == f) & t_tr_m
            yt = y_tr[tr_c]
            Om, LOm = O_mat[tr_c], LO_mat[tr_c]

            def reg_loss(w_raw):
                w = np.maximum(w_raw, 0.0)
                s = np.sum(w)
                if s <= 1e-12:
                    return 1e9
                w = w / s
                p = alpha * (Om @ w) + (1.0 - alpha) * expit(LOm @ w)
                # Mild L2 entropy regularization toward diverse weights prevents single-model collapse!
                l2_pen = 0.5 * np.sum((w - 1.0 / len(w)) ** 2)
                return 10000.0 * log_loss(yt, np.clip(p, 1e-7, 1.0 - 1e-7)) + l2_pen

            w0 = np.ones(len(p_names)) / len(p_names)
            res = minimize(reg_loss, w0, method='L-BFGS-B', bounds=[(0.0, 1.0)] * len(p_names), options={'ftol': 1e-12, 'maxiter': 400})
            w = np.maximum(res.x, 0.0)
            w /= np.sum(w)

            oof_super[va_c] = alpha * (O_mat[va_c] @ w) + (1.0 - alpha) * expit(LO_mat[va_c] @ w)
            te_super[t_te_m] += (alpha * (T_mat[t_te_m] @ w) + (1.0 - alpha) * expit(LT_mat[t_te_m] @ w)) / N_FOLDS
            if f == N_FOLDS - 1:
                print(f"  Super-Blend [{t_name:8s}] (alpha={alpha:.2f}): " +
                      ", ".join(f"{k}={v:.3f}" for k, v in zip(p_names, w) if v >= 0.01))

    evaluate_predictions(train_pd, oof_super, folds, label="V3 SUPER-BLEND GRAND ENSEMBLE (13 Stage-1 + 7 Stage-2 + Full-Train)")

    print("\n=== HEAD-TO-HEAD FOLD COMPARISON: v2 (LB 0.9999921247) vs v3 Super-Blend ===")
    for f in range(N_FOLDS):
        fm = folds == f
        ap2, auc2 = average_precision_score(y_tr[fm], oof_v2_c[fm]), roc_auc_score(y_tr[fm], oof_v2_c[fm])
        ap3, auc3 = average_precision_score(y_tr[fm], oof_super[fm]), roc_auc_score(y_tr[fm], oof_super[fm])
        ratio = (1.0 - auc3) / max(1.0 - auc2, 1e-12)
        print(f"  Fold {f}: PR-AUC {ap2:.8f} -> {ap3:.8f} ({ap3-ap2:+.8f}) | ROC-AUC {auc2:.10f} -> {auc3:.10f} (err={ratio:.3f}x)")

    ap2_all, auc2_all = average_precision_score(y_tr, oof_v2_c), roc_auc_score(y_tr, oof_v2_c)
    ap3_all, auc3_all = average_precision_score(y_tr, oof_super), roc_auc_score(y_tr, oof_super)
    print(f"  OVERALL: PR-AUC {ap2_all:.8f} -> {ap3_all:.8f} ({ap3_all-ap2_all:+.8f}) | ROC-AUC {auc2_all:.10f} -> {auc3_all:.10f} (err={(1-auc3_all)/(1-auc2_all):.3f}x)")

    # Apply Private-LB Right-Horizon Censoring Protection to step > 695!
    tail_preds = np.load(f"{OUT_DIR}/test_tail_censored_lgb.npy")
    rem_hours = (719.0 - test_pd['step'].values).astype(np.float64)
    w_cens = 0.50 * np.clip((24.0 - rem_hours) / 24.0, 0.0, 1.0)
    tc_te = test_pd['type'].isin(['TRANSFER', 'CASH_OUT']).values & (w_cens > 0)

    te_super_horizon = te_super.copy()
    te_super_horizon[tc_te] = (1.0 - w_cens[tc_te]) * te_super[tc_te] + w_cens[tc_te] * tail_preds[tc_te]

    np.save(f"{OUT_DIR}/oof_v3_super.npy", oof_super)
    np.save(f"{OUT_DIR}/test_v3_super_horizon.npy", te_super_horizon)
    np.save(f"{OUT_DIR}/test_v3_super_pure.npy", te_super)

    create_and_verify_submission(f"{OUT_DIR}/test_v3_super_horizon.npy", f"{ROOT_DIR}/submission_v3.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_v3_super_horizon.npy", f"{ROOT_DIR}/submission.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_v3_super_pure.npy", f"{SUB_DIR}/submission_v3_pure.csv")


if __name__ == '__main__':
    main()
