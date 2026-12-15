import os
import sys
import numpy as np
import pandas as pd

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
SUB_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\submissions"
os.makedirs(SUB_DIR, exist_ok=True)


def create_and_verify_submission(pred_npy_path: str, out_csv_path: str):
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    sample_sub = pd.read_csv(f"{DATA_DIR}/sample_submission.csv")
    preds = np.load(pred_npy_path).astype(np.float64)

    assert len(preds) == len(test_pd) == len(sample_sub), (
        f"Length mismatch: preds={len(preds)}, test={len(test_pd)}, sample={len(sample_sub)}"
    )
    assert not np.isnan(preds).any(), "NaNs detected in predictions!"
    assert not np.isinf(preds).any(), "Infs detected in predictions!"

    # Enforce structural zero-fraud invariant on CASH_IN and DEBIT
    zero_mask = test_pd['type'].isin(['CASH_IN', 'DEBIT']).values
    preds[zero_mask] = 0.0
    preds = np.clip(preds, 0.0, 1.0)

    sub = pd.DataFrame({
        'id': test_pd['id'].values,
        'isFraud': np.round(preds, 8),
    })

    assert (sub['id'].values == sample_sub['id'].values).all(), "ID ordering mismatch with sample_submission.csv!"
    assert list(sub.columns) == ['id', 'isFraud'], f"Bad columns: {list(sub.columns)}"

    sub.to_csv(out_csv_path, index=False)

    print(f"=== VERIFIED SUBMISSION: {out_csv_path} ===")
    print(f"  Shape          : {sub.shape} (matches sample_submission.csv: {sample_sub.shape})")
    print(f"  Nulls          : {sub.isnull().sum().to_dict()}")
    print(f"  Min / Mean / Max: {sub['isFraud'].min():.8f} / {sub['isFraud'].mean():.6f} / {sub['isFraud'].max():.8f}")
    print(f"  Pred > 0.50    : {(sub['isFraud'] > 0.50).sum()} ({(sub['isFraud'] > 0.50).mean()*100:.4f}% vs train 0.6252%)")
    print(f"  Pred > 0.90    : {(sub['isFraud'] > 0.90).sum()}")
    print("  First 8 rows:")
    print(sub.head(8).to_string(index=False))


if __name__ == '__main__':
    npy_in = sys.argv[1]
    csv_out = sys.argv[2]
    create_and_verify_submission(npy_in, csv_out)
