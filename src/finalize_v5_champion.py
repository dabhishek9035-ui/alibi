import os
import time
import numpy as np
import pandas as pd
import polars as pl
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


def run_clean_mrf_step(
    p_base: np.ndarray, y_tr: np.ndarray, train_known_mask: np.ndarray,
    hn: np.ndarray, hp: np.ndarray, vn: np.ndarray, vp: np.ndarray,
    w_p: float, w_l: float, n_iter: int = 2
) -> np.ndarray:
    """
    Propagates beliefs across clean (`competing == 0`, `structuring == 0`, `both_new == 1`)
    Hungarian pass-through edges (`99.701%` concordance). Gently anchors known `outer_train` positives
    at `max(p, 0.992)` without overriding `y == 0` rows.
    """
    n_tr = len(y_tr)
    p = p_base.copy()
    sn = np.maximum(hn, 0)
    sp = np.maximum(hp, 0)
    known_pos_all = np.zeros(len(p), dtype=bool)
    known_pos_all[:n_tr] = train_known_mask & (y_tr == 1)

    for _ in range(n_iter):
        src = p.copy()
        src[known_pos_all] = np.maximum(src[known_pos_all], 0.992)
        l_src = safe_logit(src)
        l_self = safe_logit(p)

        p_new = p.copy()
        w_self = 1.0 - w_p - w_l
        p_new[vn] = w_self * p[vn] + w_p * src[sn[vn]] + w_l * expit(0.5 * (l_self[vn] + l_src[sn[vn]]))
        p_new[vp] = w_self * p_new[vp] + w_p * src[sp[vp]] + w_l * expit(0.5 * (l_self[vp] + l_src[sp[vp]]))
        p = p_new
    return p


def main():
    t0 = time.time()
    train_pd = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_pd = pd.read_csv(f"{DATA_DIR}/test.csv")
    n_tr, n_te = len(train_pd), len(test_pd)
    y_tr = train_pd['isFraud'].values
    folds = assign_time_folds(train_pd['step'].values, N_FOLDS)
    cand_tr = train_pd['type'].isin(CANDIDATE_TYPES).values
    cand_te = test_pd['type'].isin(CANDIDATE_TYPES).values

    X5 = pl.read_parquet(f"{DATA_DIR}/features_v5_champ.parquet").to_pandas()
    links = pl.read_parquet(f"{DATA_DIR}/graph_links_v4.parquet").to_pandas()

    # Load ALL 31 Strictly Out-Of-Fold Candidate Pillars (zero cross-gen stacked target leaks!)
    pillar_names = [
        's3_v5_pt_lgb', 's3_v5_pt_cat',
        's2_v5_pt_lgb', 's2_v5_pt_cat', 's2_v5_pt_xgb', 's2_v5_pt_nn',
        'lgb_v5_spec', 'lgb_v5_uni', 'xgb_v5_spec', 'cat_v5_spec', 'nn_v5_cal',
        's3_v4_lgb', 's3_v4_cat', 's2_v4_lgb', 's2_v4_cat', 's2_v4_xgb',
        'cat_v4_spec', 'cat_v4_uni', 'cat_v4_spw',
        'lgb_v4_spec', 'lgb_v4_uni', 'lgb_v4_spw',
        'xgb_v4_spec', 'xgb_v4_uni', 'nn_v4_cal', 'nn_v4_spw',
        'cat_v3_spec', 'lgb_v3_spec', 'cat_v2_spec', 'xgb_v2_spec', 'nn_v2',
    ]
    pillars = [(m, np.load(f"{OUT_DIR}/oof_{m}.npy"), np.load(f"{OUT_DIR}/test_{m}.npy")) for m in pillar_names]

    O_mat = np.column_stack([np.where(cand_tr, x[1], 0.0) for x in pillars])
    T_mat = np.column_stack([np.where(cand_te, x[2], 0.0) for x in pillars])
    LO_mat = safe_logit(O_mat)
    LT_mat = safe_logit(T_mat)

    oof_blend = np.zeros(n_tr, dtype=np.float64)
    te_blend = np.zeros(n_te, dtype=np.float64)

    # =========================================================================
    # STAGE A: Strictly Nested Per-Type L2-Regularised L-BFGS-B Super-Blend
    # =========================================================================
    print("=== STAGE A: Strictly Nested Per-Type L2-Regularised Blend (31 Pillars) ===", flush=True)
    for t_name in ['PAYMENT', 'TRANSFER', 'CASH_OUT']:
        t_tr_m = (train_pd['type'].values == t_name)
        t_te_m = (test_pd['type'].values == t_name)
        a_lo, a_hi = (0.20, 0.55) if t_name == 'PAYMENT' else (0.65, 0.92)

        for f in range(N_FOLDS):
            tr_c, va_c = (folds != f) & t_tr_m, (folds == f) & t_tr_m
            yt, Om, LOm = y_tr[tr_c], O_mat[tr_c], LO_mat[tr_c]

            def reg_ll(v):
                w = np.maximum(v[:-1], 0.0)
                s = np.sum(w)
                if s <= 1e-12:
                    return 1e9
                w /= s
                a = np.clip(v[-1], a_lo, a_hi)
                p = np.clip(a * (Om @ w) + (1.0 - a) * expit(LOm @ w), 1e-7, 1.0 - 1e-7)
                return 10000.0 * log_loss(yt, p) + 0.50 * np.sum((w - 1.0 / len(w)) ** 2)

            v0 = np.append(np.ones(len(pillar_names)) / len(pillar_names), 0.5 * (a_lo + a_hi))
            bnds = [(0.0, 1.0)] * len(pillar_names) + [(a_lo, a_hi)]
            res = minimize(reg_ll, v0, method='L-BFGS-B', bounds=bnds, options={'ftol': 1e-12, 'maxiter': 450})
            w = np.maximum(res.x[:-1], 0.0)
            w /= np.sum(w)
            a = np.clip(res.x[-1], a_lo, a_hi)

            oof_blend[va_c] = a * (O_mat[va_c] @ w) + (1.0 - a) * expit(LO_mat[va_c] @ w)
            te_blend[t_te_m] += (a * (T_mat[t_te_m] @ w) + (1.0 - a) * expit(LT_mat[t_te_m] @ w)) / N_FOLDS

            if f == N_FOLDS - 1:
                print(f"  [{t_name:8s}] alpha={a:.3f} | " + ", ".join(f"{k}={val:.3f}" for k, val in zip(pillar_names, w) if val >= 0.015), flush=True)

    evaluate_predictions(train_pd, oof_blend, folds, label="v5 Stage-A Per-Type Nested Blend")

    # =========================================================================
    # STAGE B: Strictly Nested Solo-ATO Tail Anchor
    # =========================================================================
    print("\n=== STAGE B: Nested Solo-ATO Tail Anchor ===", flush=True)
    oof_solo = np.load(f"{OUT_DIR}/oof_v5_solo_spec.npy")
    te_solo = np.load(f"{OUT_DIR}/test_v5_solo_spec.npy")
    Xtr_d, Xte_d = X5.iloc[:n_tr], X5.iloc[n_tr:]

    m_sco_tr = (train_pd['type'].values == 'CASH_OUT') & (Xtr_d['is_new_pair_24h'].values == 1) & (Xtr_d['hung_bwd_ratio'].values < 0) & (Xtr_d['w12_orig_ntr'].values == 0)
    m_sco_te = (test_pd['type'].values == 'CASH_OUT') & (Xte_d['is_new_pair_24h'].values == 1) & (Xte_d['hung_bwd_ratio'].values < 0) & (Xte_d['w12_orig_ntr'].values == 0)
    m_str_tr = (train_pd['type'].values == 'TRANSFER') & (Xtr_d['is_new_pair_24h'].values == 1) & (Xtr_d['hung_fwd_ratio'].values < 0) & (Xtr_d['hung_bwd_ratio'].values < 0)
    m_str_te = (test_pd['type'].values == 'TRANSFER') & (Xte_d['is_new_pair_24h'].values == 1) & (Xte_d['hung_fwd_ratio'].values < 0) & (Xte_d['hung_bwd_ratio'].values < 0)

    oof_solo_step = oof_blend.copy()
    te_solo_step = te_blend.copy()
    for s_name, m_tr_s, m_te_s in [('Solo-CASH_OUT', m_sco_tr, m_sco_te), ('Solo-TRANSFER', m_str_tr, m_str_te)]:
        ws_used = []
        for f in range(N_FOLDS):
            tr_c, va_c = (folds != f) & m_tr_s, (folds == f) & m_tr_s
            best_w, best_sc = 0.0, -1e9
            for w_cand in np.linspace(0.0, 0.45, 19):
                ptmp = oof_blend.copy()
                ptmp[tr_c] = (1.0 - w_cand) * oof_blend[tr_c] + w_cand * oof_solo[tr_c]
                fm_c = (folds != f) & cand_tr
                ll_c = log_loss(y_tr[fm_c], np.clip(ptmp[fm_c], 1e-7, 1.0 - 1e-7))
                sc = 10000.0 * roc_auc_score(y_tr[fm_c], ptmp[fm_c]) + 2000.0 * average_precision_score(y_tr[fm_c], ptmp[fm_c]) - 10.0 * ll_c
                if sc > best_sc:
                    best_sc, best_w = sc, float(w_cand)
            ws_used.append(best_w)
            oof_solo_step[va_c] = (1.0 - best_w) * oof_blend[va_c] + best_w * oof_solo[va_c]
        w_avg = float(np.mean(ws_used))
        te_solo_step[m_te_s] = (1.0 - w_avg) * te_blend[m_te_s] + w_avg * te_solo[m_te_s]
        print(f"  {s_name:14s} nested fold weights={[round(x,3) for x in ws_used]} (mean={w_avg:.3f})", flush=True)

    print(f"  Before Solo Anchor: PR={average_precision_score(y_tr, oof_blend):.8f} | ROC={roc_auc_score(y_tr, oof_blend):.10f}")
    print(f"  After  Solo Anchor: PR={average_precision_score(y_tr, oof_solo_step):.8f} | ROC={roc_auc_score(y_tr, oof_solo_step):.10f}")
    if (10.0 * roc_auc_score(y_tr, oof_solo_step) + average_precision_score(y_tr, oof_solo_step)) >= (10.0 * roc_auc_score(y_tr, oof_blend) + average_precision_score(y_tr, oof_blend)):
        oof_cur, te_cur = oof_solo_step, te_solo_step
        print("  -> KEPT Solo-ATO Anchor!", flush=True)
    else:
        oof_cur, te_cur = oof_blend, te_blend
        print("  -> Skipped Solo-ATO Anchor (no CV gain).", flush=True)

    # =========================================================================
    # STAGE C: Clean Hungarian `both_new` Factor-Graph / MRF Chain Diffusion
    # =========================================================================
    print("\n=== STAGE C: Clean Hungarian Both-New MRF Diffusion ===", flush=True)
    hn = links['hung_next_tx'].values
    hp = links['hung_prev_tx'].values
    vn = (hn >= 0) & (X5['hung_fwd_bn'].values == 1) & (X5['pt_competing_in_cnt'].values == 0) & (X5['pt_out_is_structuring'].values == 0)
    vp = (hp >= 0) & (X5['hung_bwd_bn'].values == 1) & (X5['pt_competing_out_cnt'].values == 0) & (X5['pt_out_is_structuring'].values == 0)

    p_all_cur = np.concatenate([oof_cur, te_cur])
    oof_mrf = oof_cur.copy()
    wp_used, wl_used = [], []
    for f in range(N_FOLDS):
        tr_m = (folds != f)
        va_m = (folds == f)
        best_pair, best_sc = (0.0, 0.0), -1e9
        for wp in [0.10, 0.20, 0.28, 0.35]:
            for wl in [0.05, 0.12]:
                p_tmp = run_clean_mrf_step(p_all_cur, y_tr, tr_m, hn, hp, vn, vp, wp, wl, n_iter=2)
                sc = 10000.0 * roc_auc_score(y_tr[tr_m], p_tmp[:n_tr][tr_m]) + 2000.0 * average_precision_score(y_tr[tr_m], p_tmp[:n_tr][tr_m])
                if sc > best_sc:
                    best_sc, best_pair = sc, (wp, wl)
        wp_used.append(best_pair[0])
        wl_used.append(best_pair[1])
        p_out = run_clean_mrf_step(p_all_cur, y_tr, tr_m, hn, hp, vn, vp, best_pair[0], best_pair[1], n_iter=2)
        oof_mrf[va_m] = p_out[:n_tr][va_m]

    wp_f, wl_f = float(np.mean(wp_used)), float(np.mean(wl_used))
    te_mrf = run_clean_mrf_step(p_all_cur, y_tr, np.ones(n_tr, dtype=bool), hn, hp, vn, vp, wp_f, wl_f, n_iter=2)[n_tr:]
    print(f"  MRF nested (w_p, w_l) mean=({wp_f:.3f}, {wl_f:.3f}) | Before: PR={average_precision_score(y_tr, oof_cur):.8f} ROC={roc_auc_score(y_tr, oof_cur):.10f} -> After: PR={average_precision_score(y_tr, oof_mrf):.8f} ROC={roc_auc_score(y_tr, oof_mrf):.10f}")
    if roc_auc_score(y_tr, oof_mrf) >= roc_auc_score(y_tr, oof_cur) and average_precision_score(y_tr, oof_mrf) >= average_precision_score(y_tr, oof_cur):
        oof_cur, te_cur = oof_mrf, te_mrf
        print("  -> KEPT Clean Hungarian MRF Diffusion!", flush=True)
    else:
        print("  -> Skipped MRF Diffusion (did not strictly improve both PR and ROC).", flush=True)

    # =========================================================================
    # STAGE D: Lower-Tail-Only (`p < 0.025`) Cross-Type Hazard Alignment
    # =========================================================================
    print("\n=== STAGE D: Lower-Tail-Only (p < 0.025) Cross-Type Alignment Check ===", flush=True)
    oof_tail = oof_cur.copy()
    te_tail = np.zeros(n_te, dtype=np.float64)
    t_tr_arr, t_te_arr = train_pd['type'].values, test_pd['type'].values
    TAU = 0.025

    def apply_tail_warp(p_vec, tp_vec, g_tr, g_co):
        p_out = p_vec.copy()
        m_t = (tp_vec == 'TRANSFER') & (p_vec > 0) & (p_vec < TAU)
        m_c = (tp_vec == 'CASH_OUT') & (p_vec > 0) & (p_vec < TAU)
        p_out[m_t] = TAU * ((p_vec[m_t] / TAU) ** g_tr)
        p_out[m_c] = TAU * ((p_vec[m_c] / TAU) ** g_co)
        return p_out

    for f in range(N_FOLDS):
        tr_c = (folds != f) & cand_tr
        va_c = (folds == f) & cand_tr
        yt, pt, tpt = y_tr[tr_c], oof_cur[tr_c], t_tr_arr[tr_c]

        def tail_obj(g):
            pw = apply_tail_warp(pt, tpt, float(np.clip(g[0], 0.65, 1.45)), float(np.clip(g[1], 0.65, 1.45)))
            return -(10000.0 * roc_auc_score(yt, pw) + 1500.0 * average_precision_score(yt, pw))

        res_g = minimize(tail_obj, np.array([1.0, 1.0]), method='Powell', bounds=[(0.65, 1.45), (0.65, 1.45)], options={'maxiter': 150, 'ftol': 1e-7})
        gtr, gco = float(res_g.x[0]), float(res_g.x[1])
        oof_tail[va_c] = apply_tail_warp(oof_cur[va_c], t_tr_arr[va_c], gtr, gco)
        te_tail += apply_tail_warp(te_cur, t_te_arr, gtr, gco) / N_FOLDS
        if f == N_FOLDS - 1:
            print(f"  Fold 4 lower-tail gammas: TRANSFER={gtr:.3f}, CASH_OUT={gco:.3f}", flush=True)

    print(f"  Before Lower-Tail Warp: PR={average_precision_score(y_tr, oof_cur):.8f} ROC={roc_auc_score(y_tr, oof_cur):.10f}")
    print(f"  After  Lower-Tail Warp: PR={average_precision_score(y_tr, oof_tail):.8f} ROC={roc_auc_score(y_tr, oof_tail):.10f}")
    if roc_auc_score(y_tr, oof_tail) > roc_auc_score(y_tr, oof_cur) and average_precision_score(y_tr, oof_tail) >= average_precision_score(y_tr, oof_cur) - 1e-6:
        oof_final, te_pure = oof_tail, te_tail
        print("  -> KEPT Lower-Tail Cross-Type Alignment!", flush=True)
    else:
        oof_final, te_pure = oof_cur, te_cur
        print("  -> Skipped Lower-Tail Alignment (already well-aligned).", flush=True)

    oof_final[~cand_tr] = 0.0
    te_pure[~cand_te] = 0.0

    # =========================================================================
    # FINAL EVALUATION & VERIFIED SUBMISSION GENERATION
    # =========================================================================
    evaluate_predictions(train_pd, oof_final, folds, label="V5 CHAMPION GRAND ENSEMBLE")
    oof_v2 = np.load(f"{OUT_DIR}/oof_champion.npy")
    oof_v3 = np.load(f"{OUT_DIR}/oof_v3_super.npy")
    oof_v4 = np.load(f"{OUT_DIR}/oof_v4_champion.npy")

    print("\n=== STRICT FOLD-BY-FOLD PROGRESSION: v2 -> v3 -> v4 -> v5 CHAMPION ===", flush=True)
    for f in range(N_FOLDS):
        fm = folds == f
        r3, r4, r5 = roc_auc_score(y_tr[fm], oof_v3[fm]), roc_auc_score(y_tr[fm], oof_v4[fm]), roc_auc_score(y_tr[fm], oof_final[fm])
        p4, p5 = average_precision_score(y_tr[fm], oof_v4[fm]), average_precision_score(y_tr[fm], oof_final[fm])
        print(f"  Fold {f}: PR {p4:.8f}->{p5:.8f} ({p5-p4:+.8f}) | ROC {r4:.10f}->{r5:.10f} (err vs v4={(1-r5)/max(1-r4,1e-12):.3f}x, vs v3={(1-r5)/max(1-r3,1e-12):.3f}x)", flush=True)

    p4_a, r4_a = average_precision_score(y_tr, oof_v4), roc_auc_score(y_tr, oof_v4)
    p5_a, r5_a = average_precision_score(y_tr, oof_final), roc_auc_score(y_tr, oof_final)
    r2_a, r3_a = roc_auc_score(y_tr, oof_v2), roc_auc_score(y_tr, oof_v3)
    print(f"  OVERALL: PR {p4_a:.8f}->{p5_a:.8f} ({p5_a-p4_a:+.8f}) | ROC {r4_a:.10f}->{r5_a:.10f} (err vs v4={(1-r5_a)/(1-r4_a):.3f}x, vs v3={(1-r5_a)/(1-r3_a):.3f}x, vs v2={(1-r5_a)/(1-r2_a):.3f}x)", flush=True)

    # Apply Private-LB Right-Horizon Censoring Blend on step 696..719!
    tail_v4 = np.load(f"{OUT_DIR}/test_tail_censored_v4.npy")
    tail_v2 = np.load(f"{OUT_DIR}/test_tail_censored_lgb.npy")
    tail_ens = 0.80 * tail_v4 + 0.20 * tail_v2

    rem_hours = (719.0 - test_pd['step'].values).astype(np.float64)
    w_cens = 0.50 * np.clip((24.0 - rem_hours) / 24.0, 0.0, 1.0)
    tc_te = test_pd['type'].isin(['TRANSFER', 'CASH_OUT']).values & (w_cens > 0)
    te_horizon = te_pure.copy()
    te_horizon[tc_te] = (1.0 - w_cens[tc_te]) * te_pure[tc_te] + w_cens[tc_te] * tail_ens[tc_te]

    np.save(f"{OUT_DIR}/oof_v5_champion.npy", oof_final)
    np.save(f"{OUT_DIR}/test_v5_champion_horizon.npy", te_horizon)
    np.save(f"{OUT_DIR}/test_v5_champion_pure.npy", te_pure)

    create_and_verify_submission(f"{OUT_DIR}/test_v5_champion_horizon.npy", f"{ROOT_DIR}/submission_v5.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_v5_champion_horizon.npy", f"{ROOT_DIR}/submission.csv")
    create_and_verify_submission(f"{OUT_DIR}/test_v5_champion_pure.npy", f"{SUB_DIR}/submission_v5_pure.csv")
    print(f"Completed v5 Champion Finalization in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
