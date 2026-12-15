import os
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from features_v2 import build_forensic_features_v2
from validation import assign_time_folds, CANDIDATE_TYPES, N_FOLDS

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"


def main():
    t0 = time.time()
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_train = len(train_pd)

    X_v2_all = pl.read_parquet(f"{DATA_DIR}/features_v2.parquet").to_pandas()
    X_te_full = X_v2_all.iloc[n_train:]

    # Build right-censored feature slices at each fold's end step: 100, 201, 302, 403, 503!
    # In each prefix [0 .. end_s], the final 28 hours [end_s - 27 .. end_s] experience genuine right-horizon censoring!
    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_mask = train_pd['type'].isin(CANDIDATE_TYPES).values
    y_all = train_pd['isFraud'].values

    cens_X_list = []
    cens_y_list = []
    cens_fold_list = []

    fold_ends = [100, 201, 302, 403, 503]
    for f, end_s in enumerate(fold_ends):
        sub_mask = train_pd['step'].values <= end_s
        sub_df = train_pd.loc[sub_mask, ['step', 'type', 'amount', 'nameOrig', 'nameDest']].reset_index(drop=True)
        X_sub, _ = build_forensic_features_v2(sub_df, verbose=False)
        # Keep the right-censored tail [end_s - 30 .. end_s] & candidate types
        tail_local = (sub_df['step'].values >= (end_s - 30)) & (sub_df['type'].isin(CANDIDATE_TYPES).values)
        cens_X_list.append(X_sub.loc[tail_local])
        cens_y_list.append(train_pd.loc[sub_mask, 'isFraud'].values[tail_local])
        cens_fold_list.append(np.full(tail_local.sum(), f, dtype=np.int32))
        print(f"  Built censored horizon slice {f} (end_step={end_s}): tail_rows={tail_local.sum()}, pos={cens_y_list[-1].sum()}", flush=True)

    # Combine standard uncensored training data + upweighted censored tail slices (excluding validation fold!)
    X_cens_all = pd.concat(cens_X_list, ignore_index=True)
    y_cens_all = np.concatenate(cens_y_list)
    f_cens_all = np.concatenate(cens_fold_list)

    # Validate specifically on Fold 4's genuinely right-censored tail (f_cens_all == 4, steps 473..503 when truncated at 503!)
    va_tail_X = X_cens_all.loc[f_cens_all == 4]
    va_tail_y = y_cens_all[f_cens_all == 4]

    # Baseline uncensored Fold-4 model evaluated on va_tail_X!
    X_tr_uncens = X_v2_all.iloc[:n_train]
    tr_base_mask = (folds != 4) & cand_mask

    lgb_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.025,
        'num_leaves': 63,
        'min_child_samples': 25,
        'subsample': 0.85,
        'subsample_freq': 1,
        'colsample_bytree': 0.75,
        'reg_alpha': 0.5,
        'reg_lambda': 2.5,
        'n_jobs': -1,
        'random_state': 42,
        'verbose': -1,
    }

    bst_uncens = lgb.train(
        lgb_params,
        lgb.Dataset(X_tr_uncens.loc[tr_base_mask], label=y_all[tr_base_mask]),
        num_boost_round=750,
    )
    pred_uncens_tail = bst_uncens.predict(va_tail_X)

    # Horizon-Aware Model: trained on uncensored Folds 0..3 + censored tails of Folds 0..3 (weight=3.0 on censored tails!)
    tr_cens_X = pd.concat([X_tr_uncens.loc[tr_base_mask], X_cens_all.loc[f_cens_all != 4]], ignore_index=True)
    tr_cens_y = np.concatenate([y_all[tr_base_mask], y_cens_all[f_cens_all != 4]])
    tr_cens_w = np.concatenate([
        np.ones(tr_base_mask.sum(), dtype=np.float32),
        np.full((f_cens_all != 4).sum(), 4.0, dtype=np.float32)
    ])

    bst_cens = lgb.train(
        lgb_params,
        lgb.Dataset(tr_cens_X, label=tr_cens_y, weight=tr_cens_w),
        num_boost_round=750,
    )
    pred_cens_tail = bst_cens.predict(va_tail_X)

    print("\n=== RIGHT-HORIZON CENSORING VALIDATION (Fold 4 Tail Truncated at step=503) ===", flush=True)
    print(f"  Uncensored Model : PR-AUC={average_precision_score(va_tail_y, pred_uncens_tail):.8f} | ROC-AUC={roc_auc_score(va_tail_y, pred_uncens_tail):.10f} | LogLoss={log_loss(va_tail_y, pred_uncens_tail):.6f}")
    print(f"  Horizon-Aware LGB: PR-AUC={average_precision_score(va_tail_y, pred_cens_tail):.8f} | ROC-AUC={roc_auc_score(va_tail_y, pred_cens_tail):.10f} | LogLoss={log_loss(va_tail_y, pred_cens_tail):.6f}")
    for w in [0.2, 0.35, 0.5, 0.7]:
        pb = (1 - w) * pred_uncens_tail + w * pred_cens_tail
        print(f"  Blend w={w:.2f}      : PR-AUC={average_precision_score(va_tail_y, pb):.8f} | ROC-AUC={roc_auc_score(va_tail_y, pb):.10f} | LogLoss={log_loss(va_tail_y, pb):.6f}")

    # Train full 5-fold Horizon-Aware Model (using all 5 censored slices + all uncensored train!) to predict test tail [step >= 689]!
    full_tr_X = pd.concat([X_tr_uncens.loc[cand_mask], X_cens_all], ignore_index=True)
    full_tr_y = np.concatenate([y_all[cand_mask], y_cens_all])
    full_tr_w = np.concatenate([
        np.ones(cand_mask.sum(), dtype=np.float32),
        np.full(len(y_cens_all), 4.0, dtype=np.float32)
    ])
    test_cens_preds = np.zeros(len(test_pd), dtype=np.float64)
    cand_te_mask = test_pd['type'].isin(CANDIDATE_TYPES).values
    for seed in [42, 142, 242]:
        p_s = {**lgb_params, 'random_state': seed}
        b_full = lgb.train(p_s, lgb.Dataset(full_tr_X, label=full_tr_y, weight=full_tr_w), num_boost_round=800)
        test_cens_preds[cand_te_mask] += b_full.predict(X_te_full.loc[cand_te_mask]) / 3.0

    np.save(f"{OUT_DIR}/test_tail_censored_lgb.npy", test_cens_preds)
    print(f"Saved models/test_tail_censored_lgb.npy in {time.time()-t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
