import json
import os
import time
import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from validation import assign_time_folds, evaluate_predictions, CANDIDATE_TYPES, N_FOLDS
from finalize_v5_champion import safe_logit, run_clean_mrf_step
from train_v7_s2_s3 import get_5_regimes

DATA_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\data"
OUT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\models"
SUB_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib\submissions"
ROOT_DIR = r"c:\Users\D Venkata Abhishek\OneDrive\Documents\projects\alib"


def count_inversions(y_true: np.ndarray, scores: np.ndarray) -> float:
    neg = np.sort(scores[y_true == 0])
    pos = scores[y_true == 1]
    n_neg = len(neg)
    gt = n_neg - np.searchsorted(neg, pos, side='right')
    eq = np.searchsorted(neg, pos, side='right') - np.searchsorted(neg, pos, side='left')
    return float(np.sum(gt + 0.5 * eq))


def write_verified_submission_v7(pred_npy_path: str, out_csv_path: str):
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
    print(f"=== VERIFIED V7 SUBMISSION (12-decimal): {out_csv_path} ===")
    print(f"  Shape          : {sub.shape} | Nulls: {sub.isnull().sum().to_dict()}")
    print(f"  Min / Mean / Max: {sub['isFraud'].min():.12f} / {sub['isFraud'].mean():.6f} / {sub['isFraud'].max():.12f}")
    print(f"  Unique cand vals: {n_unique_cand} / {cand_mask.sum()}")
    print(f"  Pred > 0.50    : {(sub['isFraud'] > 0.50).sum()} ({(sub['isFraud'] > 0.50).mean()*100:.4f}%)")


def fit_nested_stage_a(
    O_mat: np.ndarray, LO_mat: np.ndarray, T_mat: np.ndarray, LT_mat: np.ndarray,
    y_tr: np.ndarray, folds: np.ndarray, pillar_names: list[str],
    tr_masks: dict[str, np.ndarray], te_masks: dict[str, np.ndarray],
    label: str = "Per-Type"
):
    n_tr, n_te = len(y_tr), T_mat.shape[0]
    oof_out = np.zeros(n_tr, dtype=np.float64)
    te_out = np.zeros(n_te, dtype=np.float64)
    oof_ref = np.zeros(n_tr, dtype=np.float64)
    te_ref = np.zeros(n_te, dtype=np.float64)

    for g_name, g_tr_m in tr_masks.items():
        g_te_m = te_masks[g_name]
        a_lo, a_hi = (0.20, 0.65) if g_name == 'PAYMENT' else (0.50, 0.96)
        n_p = len(pillar_names)
        l2_pen = 0.005 if g_name == 'PAYMENT' else 0.03

        for f in range(N_FOLDS):
            tr_c, va_c = (folds != f) & g_tr_m, (folds == f) & g_tr_m
            yt, Om, LOm = y_tr[tr_c], O_mat[tr_c], LO_mat[tr_c]

            def reg_ll(v):
                w = np.maximum(v[:-1], 0.0)
                s = np.sum(w)
                if s <= 1e-12:
                    return 1e9
                w /= s
                a = np.clip(v[-1], a_lo, a_hi)
                p = np.clip(a * (Om @ w) + (1.0 - a) * expit(LOm @ w), 1e-7, 1.0 - 1e-7)
                return 10000.0 * log_loss(yt, p) + l2_pen * np.sum(w ** 2)

            v0 = np.append(np.ones(n_p) / n_p, 0.5 * (a_lo + a_hi))
            bnds = [(0.0, 1.0)] * n_p + [(a_lo, a_hi)]
            res = minimize(reg_ll, v0, method='L-BFGS-B', bounds=bnds, options={'ftol': 1e-12, 'maxiter': 450})
            w = np.maximum(res.x[:-1], 0.0)
            w /= np.sum(w)
            a = np.clip(res.x[-1], a_lo, a_hi)

            oof_out[va_c] = a * (O_mat[va_c] @ w) + (1.0 - a) * expit(LO_mat[va_c] @ w)
            te_out[g_te_m] += (a * (T_mat[g_te_m] @ w) + (1.0 - a) * expit(LT_mat[g_te_m] @ w)) / N_FOLDS

            act_idx = np.flatnonzero(w >= 0.015)
            if len(act_idx) >= 2:
                Om_act, LOm_act = Om[:, act_idx], LOm[:, act_idx]
                w_act0 = w[act_idx] / np.sum(w[act_idx])
                bnds_act = [(0.0, 1.0)] * len(act_idx) + [(a_lo, a_hi)]

                def joint_obj(v):
                    wj = np.maximum(v[:-1], 0.0)
                    sj = np.sum(wj)
                    if sj <= 1e-12:
                        return 1e9
                    wj /= sj
                    aj = np.clip(v[-1], a_lo, a_hi)
                    pj = np.clip(aj * (Om_act @ wj) + (1.0 - aj) * expit(LOm_act @ wj), 1e-7, 1.0 - 1e-7)
                    return (
                        -10000.0 * roc_auc_score(yt, pj)
                        - 3500.0 * average_precision_score(yt, pj)
                        + 15.0 * log_loss(yt, pj)
                        + l2_pen * np.sum(wj ** 2)
                    )

                v_act0 = np.append(w_act0, a)
                res_p = minimize(joint_obj, v_act0, method='Powell', bounds=bnds_act, options={'maxfev': 180, 'ftol': 1e-5})
                wp_act = np.maximum(res_p.x[:-1], 0.0)
                wp_act = wp_act / np.sum(wp_act) if np.sum(wp_act) > 1e-12 else w_act0
                ap = np.clip(res_p.x[-1], a_lo, a_hi)
                if joint_obj(v_act0) < joint_obj(np.append(wp_act, ap)):
                    wp_act, ap = w_act0, a
                wp = np.zeros(n_p, dtype=np.float64)
                wp[act_idx] = wp_act
            else:
                wp, ap = w, a

            oof_ref[va_c] = ap * (O_mat[va_c] @ wp) + (1.0 - ap) * expit(LO_mat[va_c] @ wp)
            te_ref[g_te_m] += (ap * (T_mat[g_te_m] @ wp) + (1.0 - ap) * expit(LT_mat[g_te_m] @ wp)) / N_FOLDS

            if f == N_FOLDS - 1:
                print(f"  [{label} | {g_name:7s}] alpha={a:.3f} | " + ", ".join(f"{k}={val:.3f}" for k, val in zip(pillar_names, w) if val >= 0.02), flush=True)

    pr0, roc0 = average_precision_score(y_tr, oof_out), roc_auc_score(y_tr, oof_out)
    pr1, roc1 = average_precision_score(y_tr, oof_ref), roc_auc_score(y_tr, oof_ref)
    print(f"  [{label}] LogLoss L-BFGS-B: PR={pr0:.8f} ROC={roc0:.10f} | Powell Refine: PR={pr1:.8f} ROC={roc1:.10f}", flush=True)
    if pr1 > pr0 and roc1 > roc0:
        print(f"  -> [{label}] KEPT Powell Metric Refinement!", flush=True)
        return oof_ref, te_ref
    return oof_out, te_out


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

    # 28 strictly-OOF v7 + v5/v4/v2 pillars (ZERO v6 files!)
    pillar_names = [
        's3_v7_moe_lgb', 's3_v7_moe_cat', 's3_v7_pt_lgb', 's3_v7_pt_cat', 's3_v7_pt_xgb',
        's2_v7_moe_lgb', 's2_v7_moe_cat', 's2_v7_pt_lgb', 's2_v7_pt_cat', 's2_v7_pt_xgb', 's2_v7_pt_nn',
        's3_v5_pt_lgb', 's3_v5_pt_cat', 's2_v5_pt_lgb', 's2_v5_pt_cat', 's2_v5_pt_xgb',
        'cat_v7_spec', 'cat_v7_uni', 'cat_v7_spw', 'lgb_v7_spec', 'lgb_v7_spw', 'xgb_v7_spec', 'nn_v7_cal',
        'lgb_v5_spec', 'cat_v5_spec', 'nn_v5_cal',
        's2_v4_lgb', 'lgb_v2_spec',
    ]
    pillars = [(m, np.load(f"{OUT_DIR}/oof_{m}.npy"), np.load(f"{OUT_DIR}/test_{m}.npy")) for m in pillar_names]
    O_mat = np.column_stack([np.where(cand_tr, x[1], 0.0) for x in pillars])
    T_mat = np.column_stack([np.where(cand_te, x[2], 0.0) for x in pillars])
    LO_mat = safe_logit(O_mat)
    LT_mat = safe_logit(T_mat)

    # =========================================================================
    # STAGE A: Strictly Nested Blend (Per-Type vs 5-Regime vs Hybrid)
    # =========================================================================
    print("=== STAGE A: Strictly Nested Blend (25 Pillars, Zero v6) ===", flush=True)
    pt_tr = {t: (train_pd['type'].values == t) for t in ['PAYMENT', 'TRANSFER', 'CASH_OUT']}
    pt_te = {t: (test_pd['type'].values == t) for t in ['PAYMENT', 'TRANSFER', 'CASH_OUT']}
    oof_pt, te_pt = fit_nested_stage_a(O_mat, LO_mat, T_mat, LT_mat, y_tr, folds, pillar_names, pt_tr, pt_te, label="Per-Type")

    reg_tr = get_5_regimes(train_pd, X7.iloc[:n_tr], L7.iloc[:n_tr])
    reg_te = get_5_regimes(test_pd, X7.iloc[n_tr:], L7.iloc[n_tr:])
    oof_reg, te_reg = fit_nested_stage_a(O_mat, LO_mat, T_mat, LT_mat, y_tr, folds, pillar_names, reg_tr, reg_te, label="5-Regime")

    oof_hyb = np.zeros(n_tr, dtype=np.float64)
    te_hyb = np.zeros(n_te, dtype=np.float64)
    for r_name, rm_tr in reg_tr.items():
        rm_te = reg_te[r_name]
        betas = []
        for f in range(N_FOLDS):
            tr_c, va_c = (folds != f) & rm_tr, (folds == f) & rm_tr
            best_b, best_sc = 0.5, -1e9
            for b in np.linspace(0.0, 1.0, 11):
                pb = np.clip((1.0 - b) * oof_pt[tr_c] + b * oof_reg[tr_c], 1e-7, 1.0 - 1e-7)
                sc = 10000.0 * roc_auc_score(y_tr[tr_c], pb) + 3500.0 * average_precision_score(y_tr[tr_c], pb) - 10.0 * log_loss(y_tr[tr_c], pb)
                if sc > best_sc:
                    best_sc, best_b = sc, float(b)
            betas.append(best_b)
            oof_hyb[va_c] = (1.0 - best_b) * oof_pt[va_c] + best_b * oof_reg[va_c]
        bm = float(np.mean(betas))
        te_hyb[rm_te] = (1.0 - bm) * te_pt[rm_te] + bm * te_reg[rm_te]
        print(f"  [Hybrid | {r_name:7s}] nested betas={[round(x,2) for x in betas]} (mean={bm:.3f})", flush=True)

    cands_a = [
        ('Per-Type', oof_pt, te_pt),
        ('5-Regime', oof_reg, te_reg),
        ('Hybrid',   oof_hyb, te_hyb),
    ]
    best_name_a, oof_blend, te_blend = max(
        cands_a, key=lambda x: 10.0 * roc_auc_score(y_tr, x[1]) + average_precision_score(y_tr, x[1])
    )
    for nm_a, oa, _ in cands_a:
        print(f"  Stage-A Candidate {nm_a:8s}: PR={average_precision_score(y_tr, oa):.8f} | ROC={roc_auc_score(y_tr, oa):.10f}", flush=True)
    print(f"  -> Selected {best_name_a} Stage-A Blend!", flush=True)
    evaluate_predictions(train_pd, oof_blend, folds, label="v7 Stage-A Nested Blend")

    # =========================================================================
    # STAGE B: Nested Solo-ATO Probability + Log-Odds Anchor
    # =========================================================================
    print("\n=== STAGE B: Nested Solo-ATO Probability + Log-Odds Anchor ===", flush=True)
    oof_s7 = np.load(f"{OUT_DIR}/oof_v7_solo_spec.npy")
    te_s7 = np.load(f"{OUT_DIR}/test_v7_solo_spec.npy")
    oof_s5 = np.load(f"{OUT_DIR}/oof_v5_solo_spec.npy")
    te_s5 = np.load(f"{OUT_DIR}/test_v5_solo_spec.npy")

    oof_solo = np.where(oof_s5 > 0, 0.75 * oof_s7 + 0.25 * oof_s5, oof_s7)
    te_solo = np.where(te_s5 > 0, 0.75 * te_s7 + 0.25 * te_s5, te_s7)

    Xtr_d, Xte_d = X7.iloc[:n_tr], X7.iloc[n_tr:]
    m_sco_tr = (
        (train_pd['type'].values == 'CASH_OUT') & (Xtr_d['is_eff_new_pair'].values == 1) &
        (Xtr_d['hung7_bwd_ratio'].values < 0) & (Xtr_d['pt_split_out'].values == 0) &
        (Xtr_d['pt_merge_out'].values == 0) & (Xtr_d['w12_orig_ntr'].values == 0)
    )
    m_sco_te = (
        (test_pd['type'].values == 'CASH_OUT') & (Xte_d['is_eff_new_pair'].values == 1) &
        (Xte_d['hung7_bwd_ratio'].values < 0) & (Xte_d['pt_split_out'].values == 0) &
        (Xte_d['pt_merge_out'].values == 0) & (Xte_d['w12_orig_ntr'].values == 0)
    )
    m_str_tr = (
        (train_pd['type'].values == 'TRANSFER') & (Xtr_d['is_eff_new_pair'].values == 1) &
        (Xtr_d['hung7_fwd_ratio'].values < 0) & (Xtr_d['hung7_bwd_ratio'].values < 0) &
        (Xtr_d['pt_split_in'].values == 0)
    )
    m_str_te = (
        (test_pd['type'].values == 'TRANSFER') & (Xte_d['is_eff_new_pair'].values == 1) &
        (Xte_d['hung7_fwd_ratio'].values < 0) & (Xte_d['hung7_bwd_ratio'].values < 0) &
        (Xte_d['pt_split_in'].values == 0)
    )

    oof_solo_step = oof_blend.copy()
    te_solo_step = te_blend.copy()
    l_base_tr, l_solo_tr = safe_logit(oof_blend), safe_logit(oof_solo)
    l_base_te, l_solo_te = safe_logit(te_blend), safe_logit(te_solo)

    for s_name, m_tr_s, m_te_s in [('Solo-CASH_OUT', m_sco_tr, m_sco_te), ('Solo-TRANSFER', m_str_tr, m_str_te)]:
        wp_used, wl_used = [], []
        for f in range(N_FOLDS):
            tr_c, va_c = (folds != f) & m_tr_s, (folds == f) & m_tr_s
            fm_c = (folds != f) & cand_tr
            best_pair, best_sc = (0.0, 0.0), -1e9
            for wp in [0.0, 0.08, 0.16, 0.24, 0.32]:
                for wl in [0.0, 0.08, 0.16, 0.24]:
                    if wp + wl > 0.45:
                        continue
                    ptmp = oof_blend.copy()
                    ws = 1.0 - wp - wl
                    ptmp[tr_c] = ws * oof_blend[tr_c] + wp * oof_solo[tr_c] + wl * expit(0.5 * (l_base_tr[tr_c] + l_solo_tr[tr_c]))
                    ll_c = log_loss(y_tr[fm_c], np.clip(ptmp[fm_c], 1e-7, 1.0 - 1e-7))
                    sc = 10000.0 * roc_auc_score(y_tr[fm_c], ptmp[fm_c]) + 3500.0 * average_precision_score(y_tr[fm_c], ptmp[fm_c]) - 10.0 * ll_c
                    if sc > best_sc:
                        best_sc, best_pair = sc, (wp, wl)
            wp_f, wl_f = best_pair
            wp_used.append(wp_f)
            wl_used.append(wl_f)
            ws_f = 1.0 - wp_f - wl_f
            oof_solo_step[va_c] = ws_f * oof_blend[va_c] + wp_f * oof_solo[va_c] + wl_f * expit(0.5 * (l_base_tr[va_c] + l_solo_tr[va_c]))

        wpm, wlm = float(np.mean(wp_used)), float(np.mean(wl_used))
        wsm = 1.0 - wpm - wlm
        te_solo_step[m_te_s] = wsm * te_blend[m_te_s] + wpm * te_solo[m_te_s] + wlm * expit(0.5 * (l_base_te[m_te_s] + l_solo_te[m_te_s]))
        print(f"  {s_name:14s} nested mean (wp, wl)=({wpm:.3f}, {wlm:.3f})", flush=True)

    print(f"  Before Solo Anchor: PR={average_precision_score(y_tr, oof_blend):.8f} | ROC={roc_auc_score(y_tr, oof_blend):.10f}")
    print(f"  After  Solo Anchor: PR={average_precision_score(y_tr, oof_solo_step):.8f} | ROC={roc_auc_score(y_tr, oof_solo_step):.10f}")
    if (10.0 * roc_auc_score(y_tr, oof_solo_step) + average_precision_score(y_tr, oof_solo_step)) > (10.0 * roc_auc_score(y_tr, oof_blend) + average_precision_score(y_tr, oof_blend)):
        oof_cur, te_cur = oof_solo_step, te_solo_step
        print("  -> KEPT Solo-ATO Anchor!", flush=True)
    else:
        oof_cur, te_cur = oof_blend, te_blend
        print("  -> Skipped Solo-ATO Anchor (no CV gain).", flush=True)

    # =========================================================================
    # STAGE C: Tight High-Purity `hung7` MRF Diffusion
    # =========================================================================
    print("\n=== STAGE C: Tight High-Purity hung7 MRF Diffusion ===", flush=True)
    hn7 = L7['hung7_next_tx'].values
    hp7 = L7['hung7_prev_tx'].values
    comp_in_t = X7['hung7_comp_in_tight'].values
    comp_out_t = X7['hung7_comp_out_tight'].values
    struct_arr = X7['pt_out_is_structuring'].values

    def make_clean_edges(max_dt_mrf: float):
        vn_m = (
            (hn7 >= 0) & (L7['hung7_fwd_eff_bn'].values == 1) &
            (L7['hung7_fwd_ratio'].values >= 0.90) & (L7['hung7_fwd_dt'].values <= max_dt_mrf) &
            (comp_in_t == 0) & (comp_out_t[np.maximum(hn7, 0)] == 0) & (struct_arr == 0)
        )
        vp_m = (
            (hp7 >= 0) & (L7['hung7_bwd_eff_bn'].values == 1) &
            (L7['hung7_bwd_ratio'].values >= 0.90) & (L7['hung7_bwd_dt'].values <= max_dt_mrf) &
            (comp_out_t == 0) & (comp_in_t[np.maximum(hp7, 0)] == 0) & (struct_arr[np.maximum(hp7, 0)] == 0)
        )
        return vn_m, vp_m

    edges_by_dt = {dt_v: make_clean_edges(dt_v) for dt_v in [24.0, 36.0]}
    print(f"  Clean tight hung7 edges: dt<=24 (fwd={edges_by_dt[24.0][0].sum()}, bwd={edges_by_dt[24.0][1].sum()}) | dt<=36 (fwd={edges_by_dt[36.0][0].sum()}, bwd={edges_by_dt[36.0][1].sum()})", flush=True)

    p_all_cur = np.concatenate([oof_cur, te_cur])
    oof_mrf = oof_cur.copy()
    wp_used, wl_used, dt_used = [], [], []
    for f in range(N_FOLDS):
        tr_m, va_m = (folds != f), (folds == f)
        best_cfg, best_sc = (24.0, 0.0, 0.0), -1e9
        for max_dt_mrf in [24.0, 36.0]:
            vn_m, vp_m = edges_by_dt[max_dt_mrf]
            for wp in [0.0, 0.08, 0.16, 0.24, 0.32]:
                for wl in [0.0, 0.05, 0.12]:
                    if wp == 0.0 and wl == 0.0 and max_dt_mrf == 36.0:
                        continue
                    p_tmp = run_clean_mrf_step(p_all_cur, y_tr, tr_m, hn7, hp7, vn_m, vp_m, wp, wl, n_iter=2)
                    sc = 10000.0 * roc_auc_score(y_tr[tr_m], p_tmp[:n_tr][tr_m]) + 3500.0 * average_precision_score(y_tr[tr_m], p_tmp[:n_tr][tr_m])
                    if sc > best_sc:
                        best_sc, best_cfg = sc, (max_dt_mrf, wp, wl)
        dt_f, wp_b, wl_b = best_cfg
        dt_used.append(dt_f)
        wp_used.append(wp_b)
        wl_used.append(wl_b)
        vn_b, vp_b = edges_by_dt[dt_f]
        p_out = run_clean_mrf_step(p_all_cur, y_tr, tr_m, hn7, hp7, vn_b, vp_b, wp_b, wl_b, n_iter=2)
        oof_mrf[va_m] = p_out[:n_tr][va_m]

    dt_final = 36.0 if dt_used.count(36.0) > dt_used.count(24.0) else 24.0
    wp_f, wl_f = float(np.mean(wp_used)), float(np.mean(wl_used))
    vn_f, vp_f = edges_by_dt[dt_final]
    te_mrf = run_clean_mrf_step(p_all_cur, y_tr, np.ones(n_tr, dtype=bool), hn7, hp7, vn_f, vp_f, wp_f, wl_f, n_iter=2)[n_tr:]
    print(f"  MRF nested dt_mode={dt_final:.0f}h (folds={dt_used}), (w_p, w_l)=({wp_f:.3f}, {wl_f:.3f}) | Before: PR={average_precision_score(y_tr, oof_cur):.8f} ROC={roc_auc_score(y_tr, oof_cur):.10f} -> After: PR={average_precision_score(y_tr, oof_mrf):.8f} ROC={roc_auc_score(y_tr, oof_mrf):.10f}")
    if roc_auc_score(y_tr, oof_mrf) >= roc_auc_score(y_tr, oof_cur) and average_precision_score(y_tr, oof_mrf) >= average_precision_score(y_tr, oof_cur):
        oof_cur, te_cur = oof_mrf, te_mrf
        print("  -> KEPT Tight hung7 MRF Diffusion!", flush=True)
    else:
        print("  -> Skipped MRF Diffusion (did not strictly maintain/improve both PR and ROC).", flush=True)

    # =========================================================================
    # STAGE D: Nested 5-Regime Lower-Tail (`p < 0.03`) Hazard Alignment
    # =========================================================================
    print("\n=== STAGE D: 5-Regime Lower-Tail (p < 0.03) Hazard Alignment ===", flush=True)
    TAU = 0.03
    reg_names = ['PAYMENT', 'TR_PT', 'TR_SOLO', 'CO_PT', 'CO_SOLO']
    reg_id_tr = np.zeros(n_tr, dtype=np.int32)
    reg_id_te = np.zeros(n_te, dtype=np.int32)
    for idx_r, rn in enumerate(reg_names):
        reg_id_tr[reg_tr[rn]] = idx_r
        reg_id_te[reg_te[rn]] = idx_r

    def apply_reg_warp(p_vec, rid_vec, gammas):
        p_out = p_vec.copy()
        for idx_r, g in enumerate(gammas):
            m = (rid_vec == idx_r) & (p_vec > 0) & (p_vec < TAU)
            if np.any(m):
                p_out[m] = TAU * ((p_vec[m] / TAU) ** g)
        return p_out

    oof_tail = oof_cur.copy()
    te_tail = np.zeros(n_te, dtype=np.float64)
    for f in range(N_FOLDS):
        tr_c, va_c = (folds != f) & cand_tr, (folds == f) & cand_tr
        yt, pt, r_t = y_tr[tr_c], oof_cur[tr_c], reg_id_tr[tr_c]

        def tail_obj(g_arr):
            gs = [float(np.clip(v, 0.70, 1.40)) for v in g_arr]
            pw = apply_reg_warp(pt, r_t, gs)
            return -(10000.0 * roc_auc_score(yt, pw) + 3500.0 * average_precision_score(yt, pw))

        res_g = minimize(tail_obj, np.ones(5), method='Powell', bounds=[(0.70, 1.40)] * 5, options={'maxfev': 220, 'ftol': 1e-5})
        gs = [float(np.clip(v, 0.70, 1.40)) for v in res_g.x]
        oof_tail[va_c] = apply_reg_warp(oof_cur[va_c], reg_id_tr[va_c], gs)
        te_tail += apply_reg_warp(te_cur, reg_id_te, gs) / N_FOLDS
        if f == N_FOLDS - 1:
            print("  Fold 4 lower-tail gammas:", {rn: round(gv, 3) for rn, gv in zip(reg_names, gs)}, flush=True)

    pr_b, roc_b = average_precision_score(y_tr, oof_cur), roc_auc_score(y_tr, oof_cur)
    pr_a, roc_a = average_precision_score(y_tr, oof_tail), roc_auc_score(y_tr, oof_tail)
    print(f"  Before Tail Warp: PR={pr_b:.8f} ROC={roc_b:.10f} -> After: PR={pr_a:.8f} ROC={roc_a:.10f}", flush=True)
    if roc_a > roc_b and pr_a > pr_b:
        oof_final, te_pure = oof_tail, te_tail
        print("  -> KEPT 5-Regime Lower-Tail Alignment!", flush=True)
    else:
        oof_final, te_pure = oof_cur, te_cur
        print("  -> Skipped Lower-Tail Alignment (did not strictly improve BOTH PR & ROC).", flush=True)

    oof_final[~cand_tr] = 0.0
    te_pure[~cand_te] = 0.0

    # =========================================================================
    # STAGE E: Surgical Private-LB Right-Horizon Blend (step 696..719)
    # =========================================================================
    tail_v7 = np.load(f"{OUT_DIR}/test_v7_tail_censored.npy")
    tail_v4 = np.load(f"{OUT_DIR}/test_tail_censored_v4.npy")
    tail_ens = 0.80 * tail_v7 + 0.20 * tail_v4

    with open(f"{OUT_DIR}/val_f4_v7_tail_metrics.json", "r") as fp:
        tail_metrics = json.load(fp)

    w_cens = 0.45 * np.clip((test_pd['step'].values.astype(np.float64) - 695.0) / 24.0, 0.0, 1.0)
    unl_tr_te = (
        (test_pd['type'].values == 'TRANSFER') &
        (hn7[n_tr:] < 0) &
        (X7['pt_split_in'].values[n_tr:] == 0) &
        (w_cens > 0)
    )
    apply_mask = unl_tr_te.copy()
    unl_co_applied = 0
    if tail_metrics.get('cens_beats_uncens_unl_co', False):
        unl_co_te = (
            (test_pd['type'].values == 'CASH_OUT') &
            (hp7[n_tr:] < 0) &
            (L7['hung_prev_tx'].values[n_tr:] < 0) &
            (X7['pt_split_out'].values[n_tr:] == 0) &
            (X7['pt_merge_out'].values[n_tr:] == 0) &
            (w_cens > 0)
        )
        apply_mask = apply_mask | unl_co_te
        unl_co_applied = int(unl_co_te.sum())

    te_horizon = te_pure.copy()
    te_horizon[apply_mask] = (1.0 - w_cens[apply_mask]) * te_pure[apply_mask] + w_cens[apply_mask] * tail_ens[apply_mask]
    print(f"\n=== STAGE E: Surgical Private-LB Right-Horizon Blend applied to {unl_tr_te.sum()} unlinked TRANSFER + {unl_co_applied} unlinked CASH_OUT rows in step 696..719 ===", flush=True)

    # =========================================================================
    # FINAL EVALUATION & DIAGNOSTIC COMPARISON vs v5
    # =========================================================================
    evaluate_predictions(train_pd, oof_final, folds, label="V7 CHAMPION GRAND ENSEMBLE")
    oof_v5 = np.load(f"{OUT_DIR}/oof_v5_champion.npy")

    print("\n=== SIDE-BY-SIDE COMPARISON: v5 CHAMPION vs v7 CHAMPION ===", flush=True)
    for f in range(N_FOLDS):
        fm = folds == f
        r5, r7 = roc_auc_score(y_tr[fm], oof_v5[fm]), roc_auc_score(y_tr[fm], oof_final[fm])
        p5, p7 = average_precision_score(y_tr[fm], oof_v5[fm]), average_precision_score(y_tr[fm], oof_final[fm])
        inv5, inv7 = count_inversions(y_tr[fm], oof_v5[fm]), count_inversions(y_tr[fm], oof_final[fm])
        print(f"  Fold {f}: PR {p5:.8f}->{p7:.8f} ({p7-p5:+.8f}) | ROC {r5:.10f}->{r7:.10f} | inv {inv5:.1f}->{inv7:.1f}", flush=True)

    p5_a, p7_a = average_precision_score(y_tr, oof_v5), average_precision_score(y_tr, oof_final)
    r5_a, r7_a = roc_auc_score(y_tr, oof_v5), roc_auc_score(y_tr, oof_final)
    inv5_a, inv7_a = count_inversions(y_tr, oof_v5), count_inversions(y_tr, oof_final)
    fp5, fp7 = int(((y_tr == 0) & (oof_v5 > 0.5)).sum()), int(((y_tr == 0) & (oof_final > 0.5)).sum())
    fn5, fn7 = int(((y_tr == 1) & (oof_v5 < 0.5)).sum()), int(((y_tr == 1) & (oof_final < 0.5)).sum())
    print(f"  OVERALL: PR {p5_a:.8f}->{p7_a:.8f} ({p7_a-p5_a:+.8f}) | ROC {r5_a:.10f}->{r7_a:.10f} (err ratio={(1-r7_a)/(1-r5_a):.3f}x)")
    print(f"           Inversions {inv5_a:.1f}->{inv7_a:.1f} | FP(>0.5) {fp5}->{fp7} | FN(<0.5) {fn5}->{fn7}")

    for t in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        mt = train_pd['type'].values == t
        print(f"  Type {t:8s}: PR {average_precision_score(y_tr[mt], oof_v5[mt]):.6f}->{average_precision_score(y_tr[mt], oof_final[mt]):.6f} | "
              f"ROC {roc_auc_score(y_tr[mt], oof_v5[mt]):.8f}->{roc_auc_score(y_tr[mt], oof_final[mt]):.8f}")

    te_v5_h = np.load(f"{OUT_DIR}/test_v5_champion_horizon.npy")
    print("\n=== TARGETED FORENSIC DIAGNOSTIC CHECKS ===", flush=True)
    for rid, lbl in [
        (90176, "FP#1 deadzone PAYMENT"),
        (485111, "FP#3 victim TRANSFER"),
        (764144, "Seam FN TRANSFER->316277"),
        (755571, "Hard Solo-CO Fold 4"),
        (299796, "Hard Solo-CO #1"),
        (15011, "Hard Solo-CO #2"),
    ]:
        print(f"  OOF  rid={rid:6d} ({lbl:26s}): v5={oof_v5[rid]:.6f} -> v7={oof_final[rid]:.6f}")
    print(f"  TEST tid=316277 (step 505 repeat-agent seam)    : v5={te_v5_h[316277]:.6f} -> v7_hor={te_horizon[316277]:.6f} (v7_pure={te_pure[316277]:.6f})")
    print(f"  TEST tid=61186  (step 709 already-linked CO)    : v5={te_v5_h[61186]:.6f} -> v7_hor={te_horizon[61186]:.6f} (v7_pure={te_pure[61186]:.6f})")
    print(f"  v7_horizon vs v5_horizon Spearman={spearmanr(te_horizon, te_v5_h).correlation:.6f} | agree@0.5={np.mean((te_horizon>0.5)==(te_v5_h>0.5)):.6f}", flush=True)

    np.save(f"{OUT_DIR}/oof_v7_champion.npy", oof_final)
    np.save(f"{OUT_DIR}/test_v7_champion_horizon.npy", te_horizon)
    np.save(f"{OUT_DIR}/test_v7_champion_pure.npy", te_pure)

    write_verified_submission_v7(f"{OUT_DIR}/test_v7_champion_horizon.npy", f"{ROOT_DIR}/submission_v7.csv")
    write_verified_submission_v7(f"{OUT_DIR}/test_v7_champion_horizon.npy", f"{SUB_DIR}/submission_v7_horizon.csv")
    write_verified_submission_v7(f"{OUT_DIR}/test_v7_champion_pure.npy", f"{SUB_DIR}/submission_v7_pure.csv")

    if p7_a > 0.99842060 and r7_a > 0.9999880021:
        write_verified_submission_v7(f"{OUT_DIR}/test_v7_champion_horizon.npy", f"{ROOT_DIR}/submission.csv")
        print("UPDATED root submission.csv -> v7 Champion (strictly beat v5 on BOTH OOF PR-AUC and ROC-AUC)!", flush=True)
    else:
        print("Did NOT overwrite root submission.csv because v7 did not strictly beat v5 on both metrics.", flush=True)

    print(f"Completed v7 Champion Finalization in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
