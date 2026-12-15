import os
import time
import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from finalize_v5_champion import safe_logit, run_clean_mrf_step

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"
SUB_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\submissions"
ROOT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib"


def write_verified_submission(pred_npy_path: str, out_csv_path: str):
    """Validates schema, ID alignment, bounds, and 12-decimal formatting before writing a submission CSV."""
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    sample_sub = pd.read_csv(f"{DATA_DIR}/sample_submission.csv")
    preds = np.load(pred_npy_path).astype(np.float64)

    assert len(preds) == len(test_pd) == len(sample_sub), (
        f"Length mismatch: preds={len(preds)}, test={len(test_pd)}, sample={len(sample_sub)}"
    )
    assert not np.isnan(preds).any(), "NaNs detected in predictions!"
    assert not np.isinf(preds).any(), "Infs detected in predictions!"

    zero_mask = test_pd['type'].isin(['CASH_IN', 'DEBIT']).values
    preds[zero_mask] = 0.0
    preds = np.clip(preds, 0.0, 1.0)

    cand_mask = ~zero_mask
    rounded_preds = np.round(preds, 12)
    n_unique_cand = len(np.unique(rounded_preds[cand_mask]))

    sub = pd.DataFrame({
        'id': test_pd['id'].values,
        'isFraud': rounded_preds,
    })
    assert (sub['id'].values == sample_sub['id'].values).all(), "ID ordering mismatch with sample_submission.csv!"
    assert list(sub.columns) == ['id', 'isFraud'], f"Bad columns: {list(sub.columns)}"

    sub.to_csv(out_csv_path, index=False)
    print(f"=== VERIFIED V8 SUBMISSION (12-decimal): {out_csv_path} ===")
    print(f"  Shape          : {sub.shape} | Nulls: {sub.isnull().sum().to_dict()}")
    print(f"  Min / Mean / Max: {sub['isFraud'].min():.12f} / {sub['isFraud'].mean():.6f} / {sub['isFraud'].max():.12f}")
    print(f"  Unique cand vals: {n_unique_cand} / {cand_mask.sum()}")
    print(f"  Pred > 0.50    : {(sub['isFraud'] > 0.50).sum()} ({(sub['isFraud'] > 0.50).mean()*100:.4f}%)")


def _fit_per_type_stage_a_single(
    Om: np.ndarray, LOm: np.ndarray, yt: np.ndarray,
    a_lo: float, a_hi: float, l2_val: float = 1.50
) -> tuple[np.ndarray, float]:
    """Fits analytic-gradient L2-regularized smooth log-loss linear+logit blend weights."""
    K = Om.shape[1]
    inv_n = 10000.0 / len(yt)

    def fg(v):
        u = np.maximum(v[:-1], 0.0)
        s = np.sum(u)
        if s <= 1e-12:
            return 1e9, np.zeros_like(v)
        w = u / s
        a = np.clip(v[-1], a_lo, a_hi)
        lin = Om @ w
        sig = expit(LOm @ w)
        p_raw = a * lin + (1.0 - a) * sig
        p = np.clip(p_raw, 1e-7, 1.0 - 1e-7)
        loss = -inv_n * np.sum(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)) + l2_val * np.sum((w - 1.0 / K) ** 2)

        mask_in = (p_raw > 1e-7) & (p_raw < 1.0 - 1e-7)
        dp = np.where(mask_in, -inv_n * (yt / p - (1.0 - yt) / (1.0 - p)), 0.0)
        da = float(np.sum(dp * (lin - sig)))
        dsig = dp * (1.0 - a) * sig * (1.0 - sig)
        gw = (Om.T @ (dp * a)) + (LOm.T @ dsig) + 2.0 * l2_val * (w - 1.0 / K)
        gu = (gw - np.sum(gw * w)) / s
        gu = np.where(v[:-1] > 0.0, gu, np.minimum(gu, 0.0))
        return float(loss), np.append(gu, da)

    v0 = np.append(np.ones(K) / K, 0.5 * (a_lo + a_hi))
    bnds = [(0.0, 1.0)] * K + [(a_lo, a_hi)]
    res = minimize(fg, v0, jac=True, method='L-BFGS-B', bounds=bnds, options={'ftol': 1e-12, 'maxiter': 300})
    w = np.maximum(res.x[:-1], 0.0)
    w /= np.sum(w)
    a = float(np.clip(res.x[-1], a_lo, a_hi))
    return w, a


def _eval_blend(O_sub: np.ndarray, LO_sub: np.ndarray, w: np.ndarray, a: float) -> np.ndarray:
    return a * (O_sub @ w) + (1.0 - a) * expit(LO_sub @ w)


def _select_solo_weight(
    p_base: np.ndarray, p_solo: np.ndarray, y_tr: np.ndarray, tr_subset: np.ndarray, tr_global: np.ndarray
) -> float:
    best_w, best_sc = 0.0, -1e9
    p_base_g = p_base[tr_global]
    y_g = y_tr[tr_global]
    # Subset indices relative to tr_global
    in_sub_rel = tr_subset[tr_global]
    if not np.any(in_sub_rel):
        return 0.0
    p_solo_sub = p_solo[tr_global][in_sub_rel]
    p_base_sub = p_base_g[in_sub_rel]

    for w_cand in np.linspace(0.0, 0.45, 19):
        pt = p_base_g.copy()
        pt[in_sub_rel] = (1.0 - w_cand) * p_base_sub + w_cand * p_solo_sub
        ll_c = log_loss(y_g, np.clip(pt, 1e-7, 1.0 - 1e-7))
        sc = 10000.0 * roc_auc_score(y_g, pt) + 2000.0 * average_precision_score(y_g, pt) - 10.0 * ll_c
        if sc > best_sc:
            best_sc, best_w = sc, float(w_cand)
    return best_w


def _select_mrf_params(
    p_all: np.ndarray, y_tr: np.ndarray, tr_m: np.ndarray,
    hn: np.ndarray, hp: np.ndarray, vn: np.ndarray, vp: np.ndarray
) -> tuple[float, float]:
    n_tr = len(y_tr)
    best_pair, best_sc = (0.20, 0.05), -1e9
    for wp in [0.10, 0.20, 0.28, 0.35]:
        for wl in [0.05, 0.12]:
            p_tmp = run_clean_mrf_step(p_all, y_tr, tr_m, hn, hp, vn, vp, wp, wl, n_iter=2)
            sc = 10000.0 * roc_auc_score(y_tr[tr_m], p_tmp[:n_tr][tr_m]) + 2000.0 * average_precision_score(y_tr[tr_m], p_tmp[:n_tr][tr_m])
            if sc > best_sc:
                best_sc, best_pair = sc, (wp, wl)
    return best_pair


def run_causal_forward_check(
    O_mat: np.ndarray, LO_mat: np.ndarray, y_tr: np.ndarray, folds: np.ndarray,
    train_types: np.ndarray, cand_tr: np.ndarray,
    oof_solo_best: np.ndarray, m_sco_tr: np.ndarray, m_str_tr: np.ndarray,
    hn_h: np.ndarray, hp_h: np.ndarray, vn_h: np.ndarray, vp_h: np.ndarray,
    oof_v5: np.ndarray
):
    """Fits Stage A, Stage B, and Stage C strictly on folds < f_val and evaluates strictly future fold f_val."""
    n_tr = len(y_tr)
    print("\n=== STRICT CAUSAL FORWARD CHRONOLOGICAL CHECK (Zero Future-Fold Fitting) ===", flush=True)
    for f_val in [3, 4]:
        past_m = folds < f_val
        fut_m = folds == f_val

        # Stage A fit strictly on folds < f_val
        p_a = np.zeros(n_tr, dtype=np.float64)
        for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
            a_lo, a_hi = (0.25, 0.55) if t_name == 'PAYMENT' else (0.75, 0.92)
            tm = train_types == t_name
            w, a = _fit_per_type_stage_a_single(O_mat[past_m & tm], LO_mat[past_m & tm], y_tr[past_m & tm], a_lo, a_hi, l2_val=1.50)
            p_a[tm] = _eval_blend(O_mat[tm], LO_mat[tm], w, a)

        # Stage B fit strictly on folds < f_val
        p_b = p_a.copy()
        for m_s in (m_sco_tr, m_str_tr):
            wb = _select_solo_weight(p_b, oof_solo_best, y_tr, past_m & m_s, past_m & cand_tr)
            p_b[m_s] = (1.0 - wb) * p_b[m_s] + wb * oof_solo_best[m_s]

        # Stage C fit strictly on folds < f_val (known labels also strictly restricted to past_m!)
        vn_tr = vn_h[:n_tr] & (hn_h[:n_tr] < n_tr)
        vp_tr = vp_h[:n_tr] & (hp_h[:n_tr] < n_tr)
        hn_tr = np.where(vn_tr, hn_h[:n_tr], -1)
        hp_tr = np.where(vp_tr, hp_h[:n_tr], -1)
        wp, wl = _select_mrf_params(p_b, y_tr, past_m, hn_tr, hp_tr, vn_tr, vp_tr)
        p_c = run_clean_mrf_step(p_b, y_tr, past_m, hn_tr, hp_tr, vn_tr, vp_tr, wp, wl, n_iter=2)
        p_c[~cand_tr] = 0.0

        r5, r8 = roc_auc_score(y_tr[fut_m], oof_v5[fut_m]), roc_auc_score(y_tr[fut_m], p_c[fut_m])
        pr5, pr8 = average_precision_score(y_tr[fut_m], oof_v5[fut_m]), average_precision_score(y_tr[fut_m], p_c[fut_m])
        print(
            f"  Causal Folds 0..{f_val-1} -> Unseen Fold {f_val}: "
            f"PR {pr5:.8f} -> {pr8:.8f} ({pr8-pr5:+.8f}) | "
            f"ROC {r5:.10f} -> {r8:.10f} (err ratio={(1-r8)/max(1-r5,1e-12):.3f}x) | MRF=({wp:.2f},{wl:.2f})",
            flush=True,
        )


def main():
    t0 = time.time()
    os.makedirs(SUB_DIR, exist_ok=True)
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr, n_te = len(train_pd), len(test_pd)
    y_tr = train_pd['isFraud'].values
    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values

    X7 = pl.read_parquet(f"{DATA_DIR}/features_v7.parquet").to_pandas()
    L7 = pl.read_parquet(f"{DATA_DIR}/graph_links_v7.parquet").to_pandas()
    Xtr_d, Xte_d = X7.iloc[:n_tr], X7.iloc[n_tr:]

    # 1. Load 45 Strictly-OOF Pillars (31 v5 + 12 healthy v7 PT/S1 + 2 enp-gated MoE CatBoost; ZERO v6 files!)
    v5_31 = [
        's3_v5_pt_lgb', 's3_v5_pt_cat',
        's2_v5_pt_lgb', 's2_v5_pt_cat', 's2_v5_pt_xgb', 's2_v5_pt_nn',
        'lgb_v5_spec', 'lgb_v5_uni', 'xgb_v5_spec', 'cat_v5_spec', 'nn_v5_cal',
        's3_v4_lgb', 's3_v4_cat', 's2_v4_lgb', 's2_v4_cat', 's2_v4_xgb',
        'cat_v4_spec', 'cat_v4_uni', 'cat_v4_spw',
        'lgb_v4_spec', 'lgb_v4_uni', 'lgb_v4_spw',
        'xgb_v4_spec', 'xgb_v4_uni', 'nn_v4_cal', 'nn_v4_spw',
        'cat_v3_spec', 'lgb_v3_spec', 'cat_v2_spec', 'xgb_v2_spec', 'nn_v2',
    ]
    v7_pt12 = [
        's3_v7_pt_cat', 's3_v7_pt_xgb',
        's2_v7_pt_cat', 's2_v7_pt_xgb', 's2_v7_pt_nn',
        'cat_v7_spec', 'cat_v7_uni', 'cat_v7_spw',
        'lgb_v7_spec', 'lgb_v7_spw', 'xgb_v7_spec', 'nn_v7_cal',
    ]

    O_dict, T_dict = {}, {}
    for m in v5_31 + v7_pt12:
        O_dict[m] = np.where(cand_tr, np.load(f"{OUT_DIR}/oof_{m}.npy"), 0.0)
        T_dict[m] = np.where(cand_te, np.load(f"{OUT_DIR}/test_{m}.npy"), 0.0)

    enp_tr = Xtr_d['is_eff_new_pair'].values == 1
    enp_te = Xte_d['is_eff_new_pair'].values == 1
    O_dict['s2_v7_moe_cat_enp'] = np.where(cand_tr, np.where(enp_tr, np.load(f"{OUT_DIR}/oof_s2_v7_moe_cat.npy"), O_dict['s2_v7_pt_cat']), 0.0)
    T_dict['s2_v7_moe_cat_enp'] = np.where(cand_te, np.where(enp_te, np.load(f"{OUT_DIR}/test_s2_v7_moe_cat.npy"), T_dict['s2_v7_pt_cat']), 0.0)
    O_dict['s3_v7_moe_cat_enp'] = np.where(cand_tr, np.where(enp_tr, np.load(f"{OUT_DIR}/oof_s3_v7_moe_cat.npy"), O_dict['s3_v7_pt_cat']), 0.0)
    T_dict['s3_v7_moe_cat_enp'] = np.where(cand_te, np.where(enp_te, np.load(f"{OUT_DIR}/test_s3_v7_moe_cat.npy"), T_dict['s3_v7_pt_cat']), 0.0)

    pillar_names = v5_31 + v7_pt12 + ['s2_v7_moe_cat_enp', 's3_v7_moe_cat_enp']
    O_mat = np.column_stack([O_dict[m] for m in pillar_names])
    T_mat = np.column_stack([T_dict[m] for m in pillar_names])
    LO_mat = safe_logit(O_mat)
    LT_mat = safe_logit(T_mat)

    # =========================================================================
    # STAGE A: Analytic-Gradient L2-Regularized Smooth Log-Loss Per-Type Blend
    # =========================================================================
    print(f"=== STAGE A: Strictly Nested Analytic Per-Type Blend ({len(pillar_names)} Pillars, L2=1.50, Zero Powell) ===", flush=True)
    oof_blend = np.zeros(n_tr, dtype=np.float64)
    te_blend = np.zeros(n_te, dtype=np.float64)

    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = train_pd['type'].values == t_name
        t_te_m = test_pd['type'].values == t_name
        a_lo, a_hi = (0.25, 0.55) if t_name == 'PAYMENT' else (0.75, 0.92)

        for f in range(N_FOLDS):
            tr_c, va_c = (folds != f) & t_tr_m, (folds == f) & t_tr_m
            w, a = _fit_per_type_stage_a_single(O_mat[tr_c], LO_mat[tr_c], y_tr[tr_c], a_lo, a_hi, l2_val=1.50)
            oof_blend[va_c] = _eval_blend(O_mat[va_c], LO_mat[va_c], w, a)
            te_blend[t_te_m] += _eval_blend(T_mat[t_te_m], LT_mat[t_te_m], w, a) / N_FOLDS

            if f == N_FOLDS - 1:
                print(
                    f"  [{t_name:8s}] alpha={a:.3f} | "
                    + ", ".join(f"{k}={val:.3f}" for k, val in zip(pillar_names, w) if val >= 0.015),
                    flush=True,
                )

    evaluate_predictions(train_pd, oof_blend, folds, label="v8 Stage-A Per-Type Nested Blend")

    # =========================================================================
    # STAGE B: True-Unlinked Linear Probability Solo-ATO Anchor
    # =========================================================================
    print("\n=== STAGE B: Nested True-Unlinked Solo-ATO Linear Probability Anchor ===", flush=True)
    oof_s5 = np.load(f"{OUT_DIR}/oof_v5_solo_spec.npy")
    te_s5 = np.load(f"{OUT_DIR}/test_v5_solo_spec.npy")
    oof_s7 = np.load(f"{OUT_DIR}/oof_v7_solo_spec.npy")
    te_s7 = np.load(f"{OUT_DIR}/test_v7_solo_spec.npy")

    m_sco_tr = (
        (train_pd['type'].values == 'CASH_OUT') & (Xtr_d['is_new_pair_24h'].values == 1) &
        (Xtr_d['hung_bwd_ratio'].values < 0) & (Xtr_d['hung7_bwd_ratio'].values < 0) &
        (Xtr_d['pt_split_out'].values == 0) & (Xtr_d['pt_merge_out'].values == 0) &
        (Xtr_d['w12_orig_ntr'].values == 0)
    )
    m_sco_te = (
        (test_pd['type'].values == 'CASH_OUT') & (Xte_d['is_new_pair_24h'].values == 1) &
        (Xte_d['hung_bwd_ratio'].values < 0) & (Xte_d['hung7_bwd_ratio'].values < 0) &
        (Xte_d['pt_split_out'].values == 0) & (Xte_d['pt_merge_out'].values == 0) &
        (Xte_d['w12_orig_ntr'].values == 0)
    )
    m_str_tr = (
        (train_pd['type'].values == 'TRANSFER') & (Xtr_d['is_new_pair_24h'].values == 1) &
        (Xtr_d['hung_fwd_ratio'].values < 0) & (Xtr_d['hung_bwd_ratio'].values < 0) &
        (Xtr_d['hung7_fwd_ratio'].values < 0) & (Xtr_d['hung7_bwd_ratio'].values < 0) &
        (Xtr_d['pt_split_in'].values == 0)
    )
    m_str_te = (
        (test_pd['type'].values == 'TRANSFER') & (Xte_d['is_new_pair_24h'].values == 1) &
        (Xte_d['hung_fwd_ratio'].values < 0) & (Xte_d['hung_bwd_ratio'].values < 0) &
        (Xte_d['hung7_fwd_ratio'].values < 0) & (Xte_d['hung7_bwd_ratio'].values < 0) &
        (Xte_d['pt_split_in'].values == 0)
    )

    oof_solo_best = np.where(m_sco_tr, 0.50 * oof_s5 + 0.50 * oof_s7, oof_s5)
    te_solo_best = np.where(m_sco_te, 0.50 * te_s5 + 0.50 * te_s7, te_s5)

    oof_solo_step = oof_blend.copy()
    te_solo_step = te_blend.copy()
    for s_name, m_tr_s, m_te_s in [('Solo-CASH_OUT', m_sco_tr, m_sco_te), ('Solo-TRANSFER', m_str_tr, m_str_te)]:
        ws_used = []
        for f in range(N_FOLDS):
            best_w = _select_solo_weight(oof_solo_step, oof_solo_best, y_tr, (folds != f) & m_tr_s, (folds != f) & cand_tr)
            ws_used.append(best_w)
            va_c = (folds == f) & m_tr_s
            oof_solo_step[va_c] = (1.0 - best_w) * oof_solo_step[va_c] + best_w * oof_solo_best[va_c]
        w_avg = float(np.mean(ws_used))
        te_solo_step[m_te_s] = (1.0 - w_avg) * te_solo_step[m_te_s] + w_avg * te_solo_best[m_te_s]
        print(f"  {s_name:14s} nested fold weights={[round(x,3) for x in ws_used]} (mean={w_avg:.3f})", flush=True)

    print(f"  Before Solo Anchor: PR={average_precision_score(y_tr, oof_blend):.8f} | ROC={roc_auc_score(y_tr, oof_blend):.10f}")
    print(f"  After  Solo Anchor: PR={average_precision_score(y_tr, oof_solo_step):.8f} | ROC={roc_auc_score(y_tr, oof_solo_step):.10f}")
    if (10.0 * roc_auc_score(y_tr, oof_solo_step) + average_precision_score(y_tr, oof_solo_step)) >= (10.0 * roc_auc_score(y_tr, oof_blend) + average_precision_score(y_tr, oof_blend)):
        oof_cur, te_cur = oof_solo_step, te_solo_step
        print("  -> KEPT True-Unlinked Solo-ATO Anchor!", flush=True)
    else:
        oof_cur, te_cur = oof_blend, te_blend
        print("  -> Skipped Solo-ATO Anchor (no CV gain).", flush=True)

    # =========================================================================
    # STAGE C: Hierarchical Clean `hung7 -> hung4` MRF Diffusion
    # =========================================================================
    print("\n=== STAGE C: Hierarchical Clean hung7 -> hung4 MRF Diffusion ===", flush=True)
    hn7 = L7['hung7_next_tx'].values
    hp7 = L7['hung7_prev_tx'].values
    vn7 = (hn7 >= 0) & (L7['hung7_fwd_eff_bn'].values == 1) & (X7['hung7_comp_in_tight'].values == 0) & (X7['pt_out_is_structuring'].values == 0)
    vp7 = (hp7 >= 0) & (L7['hung7_bwd_eff_bn'].values == 1) & (X7['hung7_comp_out_tight'].values == 0) & (X7['pt_out_is_structuring'].values[np.maximum(hp7, 0)] == 0)

    hn4 = L7['hung_next_tx'].values
    hp4 = L7['hung_prev_tx'].values
    vn4 = (hn4 >= 0) & (X7['hung_fwd_bn'].values == 1) & (X7['pt_competing_in_cnt'].values == 0) & (X7['pt_out_is_structuring'].values == 0)
    vp4 = (hp4 >= 0) & (X7['hung_bwd_bn'].values == 1) & (X7['pt_competing_out_cnt'].values == 0) & (X7['pt_out_is_structuring'].values == 0)

    no_h7 = ~(vn7 | vp7)
    vn_h = vn7 | (no_h7 & vn4)
    vp_h = vp7 | (no_h7 & vp4)
    hn_h = np.where(vn7, hn7, hn4)
    hp_h = np.where(vp7, hp7, hp4)

    tr_e_f = np.flatnonzero(vn_h[:n_tr] & (hn_h[:n_tr] < n_tr))
    conc_h = np.mean(y_tr[tr_e_f] == y_tr[hn_h[tr_e_f]])
    print(f"  Hierarchical MRF edges: hung7=({vn7.sum()},{vp7.sum()}) | final=({vn_h.sum()},{vp_h.sum()}) | train-train concordance={conc_h*100:.4f}%", flush=True)

    p_all_cur = np.concatenate([oof_cur, te_cur])
    oof_mrf = oof_cur.copy()
    wp_used, wl_used = [], []
    for f in range(N_FOLDS):
        tr_m, va_m = (folds != f), (folds == f)
        wp_b, wl_b = _select_mrf_params(p_all_cur, y_tr, tr_m, hn_h, hp_h, vn_h, vp_h)
        wp_used.append(wp_b)
        wl_used.append(wl_b)
        p_out = run_clean_mrf_step(p_all_cur, y_tr, tr_m, hn_h, hp_h, vn_h, vp_h, wp_b, wl_b, n_iter=2)
        oof_mrf[va_m] = p_out[:n_tr][va_m]

    wp_f, wl_f = float(np.mean(wp_used)), float(np.mean(wl_used))
    te_mrf = run_clean_mrf_step(p_all_cur, y_tr, np.ones(n_tr, dtype=bool), hn_h, hp_h, vn_h, vp_h, wp_f, wl_f, n_iter=2)[n_tr:]
    print(
        f"  MRF nested (w_p, w_l) mean=({wp_f:.3f}, {wl_f:.3f}) | "
        f"Before: PR={average_precision_score(y_tr, oof_cur):.8f} ROC={roc_auc_score(y_tr, oof_cur):.10f} -> "
        f"After: PR={average_precision_score(y_tr, oof_mrf):.8f} ROC={roc_auc_score(y_tr, oof_mrf):.10f}",
        flush=True,
    )
    if roc_auc_score(y_tr, oof_mrf) >= roc_auc_score(y_tr, oof_cur) and average_precision_score(y_tr, oof_mrf) >= average_precision_score(y_tr, oof_cur):
        oof_final, te_pure = oof_mrf, te_mrf
        print("  -> KEPT Hierarchical MRF Diffusion!", flush=True)
    else:
        oof_final, te_pure = oof_cur, te_cur
        print("  -> Skipped MRF Diffusion (did not strictly maintain/improve both PR and ROC).", flush=True)

    # Zero Stage-D Tail Warp!
    oof_final[~cand_tr] = 0.0
    te_pure[~cand_te] = 0.0

    # =========================================================================
    # STAGE E: Surgical Private-LB Right-Horizon Blend (steps 696..719 ONLY)
    # =========================================================================
    tail_v7 = np.load(f"{OUT_DIR}/test_v7_tail_censored.npy")
    tail_v4 = np.load(f"{OUT_DIR}/test_tail_censored_v4.npy")
    tail_ens = 0.80 * tail_v7 + 0.20 * tail_v4

    w_cens = 0.45 * np.clip((test_pd['step'].values.astype(np.float64) - 695.0) / 24.0, 0.0, 1.0)
    unl_tr_te = (
        (test_pd['type'].values == 'TRANSFER') &
        (hn7[n_tr:] < 0) &
        (hn4[n_tr:] < 0) &
        (X7['pt_split_in'].values[n_tr:] == 0) &
        (w_cens > 0)
    )
    te_horizon = te_pure.copy()
    te_horizon[unl_tr_te] = (1.0 - w_cens[unl_tr_te]) * te_pure[unl_tr_te] + w_cens[unl_tr_te] * tail_ens[unl_tr_te]
    print(f"\n=== STAGE E: Surgical Private-LB Right-Horizon Blend applied to {unl_tr_te.sum()} unlinked TRANSFER rows in steps 696..719 ===", flush=True)

    # =========================================================================
    # FINAL EVALUATION, STRICT CAUSAL HOLDOUT CHECK & DIAGNOSTICS vs v5
    # =========================================================================
    oof_v5 = np.load(f"{OUT_DIR}/oof_v5_champion.npy")
    te_v5_h = np.load(f"{OUT_DIR}/test_v5_champion_horizon.npy")
    te_v5_pure = np.load(f"{OUT_DIR}/test_v5_champion_pure.npy")
    te_v7_h = np.load(f"{OUT_DIR}/test_v7_champion_horizon.npy")

    oof_unanchored = oof_final
    te_unanchored = te_horizon
    oof_champ = 0.80 * oof_unanchored + 0.20 * oof_v5
    te_champ_horizon = 0.80 * te_unanchored + 0.20 * te_v5_h
    te_champ_pure = 0.80 * te_pure + 0.20 * te_v5_pure

    evaluate_predictions(train_pd, oof_unanchored, folds, label="V8 UNANCHORED (100% V8)")
    evaluate_predictions(train_pd, oof_champ, folds, label="V8 CONSERVATIVE CHAMPION (80% V8 + 20% V5)")

    for tag, oo_chk in [("v8 UNANCHORED (100% v8)", oof_unanchored), ("v8 CHAMPION (80% v8 + 20% v5)", oof_champ)]:
        print(f"\n=== SIDE-BY-SIDE COMPARISON: v5 CHAMPION vs {tag} ===", flush=True)
        for f in range(N_FOLDS):
            fm = folds == f
            r5, r8 = roc_auc_score(y_tr[fm], oof_v5[fm]), roc_auc_score(y_tr[fm], oo_chk[fm])
            p5, p8 = average_precision_score(y_tr[fm], oof_v5[fm]), average_precision_score(y_tr[fm], oo_chk[fm])
            print(f"  Fold {f}: PR {p5:.8f}->{p8:.8f} ({p8-p5:+.8f}) | ROC {r5:.10f}->{r8:.10f} (err ratio={(1-r8)/max(1-r5,1e-12):.3f}x)", flush=True)

        p5_a, r5_a = average_precision_score(y_tr, oof_v5), roc_auc_score(y_tr, oof_v5)
        p8_a, r8_a = average_precision_score(y_tr, oo_chk), roc_auc_score(y_tr, oo_chk)
        print(f"  OVERALL: PR {p5_a:.8f}->{p8_a:.8f} ({p8_a-p5_a:+.8f}) | ROC {r5_a:.10f}->{r8_a:.10f} (err ratio={(1-r8_a)/(1-r5_a):.3f}x)")

        for t in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
            mt = train_pd['type'].values == t
            print(
                f"  Type {t:8s}: PR {average_precision_score(y_tr[mt], oof_v5[mt]):.6f}->{average_precision_score(y_tr[mt], oo_chk[mt]):.6f} | "
                f"ROC {roc_auc_score(y_tr[mt], oof_v5[mt]):.8f}->{roc_auc_score(y_tr[mt], oo_chk[mt]):.8f}",
                flush=True,
            )

    run_causal_forward_check(
        O_mat, LO_mat, y_tr, folds, train_pd['type'].values, cand_tr,
        oof_solo_best, m_sco_tr, m_str_tr, hn_h, hp_h, vn_h, vp_h, oof_v5
    )

    pm_pub = (test_pd['step'].values <= 606) & cand_te
    sp8_unanc = spearmanr(te_unanchored[pm_pub], te_v5_h[pm_pub]).correlation
    sp8_champ = spearmanr(te_champ_horizon[pm_pub], te_v5_h[pm_pub]).correlation
    rt5 = pm_pub.sum() + 1 - rankdata(te_v5_h[pm_pub])
    rt8 = pm_pub.sum() + 1 - rankdata(te_champ_horizon[pm_pub])
    drp200 = int(((te_v5_h[pm_pub] >= 3e-3) & ((rt8 - rt5) > 200)).sum())

    print("\n=== TARGETED PUBLIC & PRIVATE LB FORENSIC DIAGNOSTIC CHECKS ===", flush=True)
    print(f"  Public window (step<=606, n={pm_pub.sum()}): Sp(v8_champ 80/20, v5)={sp8_champ:.6f} | Sp(v8_unanc, v5)={sp8_unanc:.6f} | drp>200 (v5>=3e-3)={drp200}")
    for tid, lbl in [
        (83865,  "st=525 PAYMENT $10.80 probe"),
        (245925, "st=530 PAYMENT $11.96 probe"),
        (289785, "st=519 known-mule TRANSFER"),
        (260669, "st=606 hung4 TRANSFER"),
        (96655,  "st=575 np=0 CO_SOLO citizen"),
        (316277, "st=505 repeat-agent seam"),
        (181593, "st=541 2-hop hung4 TRANSFER"),
        (61186,  "st=709 PrivLB linked CO"),
    ]:
        print(f"  tid={tid:6d} ({lbl:28s}): v5={te_v5_h[tid]:.6f} | v7={te_v7_h[tid]:.6f} | v8_unanc={te_unanchored[tid]:.6f} | v8_champ={te_champ_horizon[tid]:.6f}")

    np.save(f"{OUT_DIR}/oof_v8_champion.npy", oof_champ)
    np.save(f"{OUT_DIR}/oof_v8_unanchored.npy", oof_unanchored)
    np.save(f"{OUT_DIR}/test_v8_champion_horizon.npy", te_champ_horizon)
    np.save(f"{OUT_DIR}/test_v8_champion_pure.npy", te_champ_pure)
    np.save(f"{OUT_DIR}/test_v8_unanchored_horizon.npy", te_unanchored)

    write_verified_submission(f"{OUT_DIR}/test_v8_champion_horizon.npy", f"{ROOT_DIR}/submission_v8.csv")
    write_verified_submission(f"{OUT_DIR}/test_v8_champion_horizon.npy", f"{ROOT_DIR}/submission.csv")
    write_verified_submission(f"{OUT_DIR}/test_v8_champion_pure.npy", f"{SUB_DIR}/submission_v8_pure.csv")
    write_verified_submission(f"{OUT_DIR}/test_v8_unanchored_horizon.npy", f"{SUB_DIR}/submission_v8_unanchored.csv")

    print(f"Completed v8 Champion Finalization in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
