import numpy as np
import pandas as pd
from reputation_v4 import REP_V4_COLS, compute_nested_reputation_v4

REP_V7_EXTRA_COLS = [
    'rep_dest_f_purity',
    'rep_orig_f_purity',
    'rep_chain7_max_purity',
    'seam_hung7_eff_known_y',
    'seam_hung7_2hop_known_y',
    'seam_split_merge_known_y',
]

REP_V7_COLS = REP_V4_COLS + REP_V7_EXTRA_COLS


def compute_nested_reputation_v7(
    origs_all: np.ndarray, dests_all: np.ndarray, steps_all: np.ndarray,
    type_ids_all: np.ndarray, is_eff_np_all: np.ndarray, clean_tx_cnt_all,
    links7_df: pd.DataFrame, y_train: np.ndarray, folds_train: np.ndarray,
    outer_val_fold: int | None
) -> np.ndarray:
    """
    100% Nested Leak-Free v7 Reputation (27 columns):
      - Cols 0..20: exact v4 nested reputation using `is_eff_np_all` and `links7_df`
      - Cols 21..26: fraud-vs-clean purity ratios + tight `hung7_eff_bn` 1-hop/2-hop & split/merge seams.
    """
    n_all = len(origs_all)
    n_tr = len(y_train)

    base_rep = compute_nested_reputation_v4(
        origs_all, dests_all, steps_all, type_ids_all, is_eff_np_all,
        links7_df, y_train, folds_train, outer_val_fold
    )
    out = np.zeros((n_all, len(REP_V7_COLS)), dtype=np.float32)
    out[:, :21] = base_rep

    if isinstance(clean_tx_cnt_all, (tuple, list)):
        orig_clean_cnt = np.asarray(clean_tx_cnt_all[0], dtype=np.float32)
        dest_clean_cnt = np.asarray(clean_tx_cnt_all[1], dtype=np.float32)
    elif getattr(clean_tx_cnt_all, 'ndim', 1) == 2 and clean_tx_cnt_all.shape[1] == 2:
        orig_clean_cnt = np.asarray(clean_tx_cnt_all[:, 0], dtype=np.float32)
        dest_clean_cnt = np.asarray(clean_tx_cnt_all[:, 1], dtype=np.float32)
    else:
        c_s = pd.Series(np.asarray(clean_tx_cnt_all, dtype=np.float32)).groupby(origs_all).sum()
        orig_clean_cnt = pd.Series(origs_all).map(c_s).fillna(0.0).values.astype(np.float32)
        dest_clean_cnt = pd.Series(dests_all).map(c_s).fillna(0.0).values.astype(np.float32)

    # Cols 21..22: Fraud-vs-Clean Purity Ratios
    rep_dest_f_cnt = base_rep[:, 0]
    rep_orig_in_co_cnt = base_rep[:, 3] + base_rep[:, 6]
    rep_dest_f_purity = (rep_dest_f_cnt / (dest_clean_cnt + rep_dest_f_cnt + 3.0)).astype(np.float32)
    rep_orig_f_purity = (rep_orig_in_co_cnt / (orig_clean_cnt + rep_orig_in_co_cnt + 3.0)).astype(np.float32)

    # Col 23: Role-matched mule purity propagated 1 hop along hung7
    hn7 = links7_df['hung7_next_tx'].values
    hp7 = links7_df['hung7_prev_tx'].values
    fwd_bn7 = links7_df['hung7_fwd_eff_bn'].values == 1
    bwd_bn7 = links7_df['hung7_bwd_eff_bn'].values == 1

    mule_pur = np.where(
        type_ids_all == 1, rep_dest_f_purity,
        np.where(type_ids_all == 2, rep_orig_f_purity, 0.0)
    ).astype(np.float32)
    rep_chain7_max_purity = mule_pur.copy()
    vf = hn7 >= 0
    vb = hp7 >= 0
    if np.any(vf):
        rep_chain7_max_purity[vf] = np.maximum(rep_chain7_max_purity[vf], mule_pur[hn7[vf]])
    if np.any(vb):
        rep_chain7_max_purity[vb] = np.maximum(rep_chain7_max_purity[vb], mule_pur[hp7[vb]])

    # Build known_y & block_id strictly matching outer_val_fold
    known_y = np.full(n_all, -1, dtype=np.int8)
    if outer_val_fold is not None:
        known_mask_tr = (folds_train != outer_val_fold)
        known_y[:n_tr][known_mask_tr] = y_train[known_mask_tr].astype(np.int8)
    else:
        known_y[:n_tr] = y_train.astype(np.int8)
    block_id = np.full(n_all, 99, dtype=np.int8)
    block_id[:n_tr] = folds_train.astype(np.int8)

    def _cross_seam_max(cur_arr: np.ndarray, partner_idx: np.ndarray, cond: np.ndarray):
        p_c = np.maximum(partner_idx, 0)
        ok = cond & (partner_idx >= 0) & (known_y[p_c] >= 0) & (block_id[p_c] != block_id)
        if np.any(ok):
            cur_arr[ok] = np.maximum(cur_arr[ok], known_y[p_c[ok]].astype(np.float32))

    # Col 24: 1-hop cross-block known y restricted to hung7_eff_bn == 1
    seam_h7_1hop = np.full(n_all, -1.0, dtype=np.float32)
    _cross_seam_max(seam_h7_1hop, hp7, bwd_bn7)
    _cross_seam_max(seam_h7_1hop, hn7, fwd_bn7)

    # Col 25: 2-hop cross-block known y along hung7_eff_bn == 1 chains
    seam_h7_2hop = np.full(n_all, -1.0, dtype=np.float32)
    hp7_s = np.maximum(hp7, 0)
    hp7_2 = np.where((hp7 >= 0) & bwd_bn7, hp7[hp7_s], -1)
    hp7_2_ok = (hp7 >= 0) & bwd_bn7 & (hp7_2 >= 0) & bwd_bn7[hp7_s]
    _cross_seam_max(seam_h7_2hop, hp7_2, hp7_2_ok)

    hn7_s = np.maximum(hn7, 0)
    hn7_2 = np.where((hn7 >= 0) & fwd_bn7, hn7[hn7_s], -1)
    hn7_2_ok = (hn7 >= 0) & fwd_bn7 & (hn7_2 >= 0) & fwd_bn7[hn7_s]
    _cross_seam_max(seam_h7_2hop, hn7_2, hn7_2_ok)

    # Col 26: Split / Merge partner cross-block known y
    seam_sm = np.full(n_all, -1.0, dtype=np.float32)
    for col_sm in ['split_p1', 'split_p2', 'merge_p1', 'merge_p2']:
        p_sm = links7_df[col_sm].values
        _cross_seam_max(seam_sm, p_sm, np.ones(n_all, dtype=bool))

    out[:, 21] = rep_dest_f_purity
    out[:, 22] = rep_orig_f_purity
    out[:, 23] = rep_chain7_max_purity
    out[:, 24] = seam_h7_1hop
    out[:, 25] = seam_h7_2hop
    out[:, 26] = seam_sm
    return out
