import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

N_FOLDS = 5
CANDIDATE_TYPES = {'PAYMENT', 'TRANSFER', 'CASH_OUT'}


def assign_time_folds(steps: np.ndarray, n_folds: int = N_FOLDS) -> np.ndarray:
    """
    Assigns 5 contiguous chronological block folds over train steps [0..503]:
      Fold 0: [0, 100]
      Fold 1: [101, 201]
      Fold 2: [202, 302]
      Fold 3: [303, 403]
      Fold 4: [404, 503]  <-- Pure future holdout (trained strictly on past [0..403])
    """
    edges = np.linspace(0, 504, n_folds + 1)
    folds = np.digitize(steps, edges[1:-1], right=False)
    return folds.astype(np.int32)


def evaluate_predictions(df_train: pd.DataFrame, oof_preds: np.ndarray, folds: np.ndarray, label: str = "Model"):
    y_true = df_train['isFraud'].values
    # Enforce structural invariant: CASH_IN and DEBIT have 0 fraud
    mask_zero = ~df_train['type'].isin(CANDIDATE_TYPES).values
    preds = oof_preds.copy()
    preds[mask_zero] = 0.0

    overall_ap = average_precision_score(y_true, preds)
    overall_auc = roc_auc_score(y_true, preds)

    fold_aps = []
    for f in range(N_FOLDS):
        m = (folds == f)
        ap_f = average_precision_score(y_true[m], preds[m])
        fold_aps.append(ap_f)

    mean_fold_ap = float(np.mean(fold_aps))
    future_ap = fold_aps[-1]  # Fold 4: strictly past [0..403] -> future [404..503]

    print(f"\n================ {label} EVALUATION ================")
    for f, ap_f in enumerate(fold_aps):
        tag = " (PURE FUTURE HOLDOUT)" if f == N_FOLDS - 1 else ""
        print(f"  Fold {f} PR-AUC: {ap_f:.8f}{tag}")
    print(f"  Mean 5-Block PR-AUC : {mean_fold_ap:.8f}")
    print(f"  Full OOF PR-AUC     : {overall_ap:.8f} | ROC-AUC: {overall_auc:.8f}")

    # Per-type PR-AUC breakdown among candidate types
    for t in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        mt = (df_train['type'].values == t)
        ap_t = average_precision_score(y_true[mt], preds[mt])
        n_pos = int(y_true[mt].sum())
        print(f"    Type {t:8s} (pos={n_pos:4d}): PR-AUC = {ap_t:.8f}")

    return {
        'overall_ap': overall_ap,
        'mean_fold_ap': mean_fold_ap,
        'future_ap': future_ap,
        'fold_aps': fold_aps,
    }
