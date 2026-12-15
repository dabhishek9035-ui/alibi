"""Fold-local soft reputation and transfer graph features from a frozen score vector."""

import numpy as np
from scipy.sparse import csr_matrix


def soft_graph(frame, scores):
    """Use the supplied timeline only. Evidence at distance <=30h is excluded."""
    hour = frame.step.to_numpy()
    if hour.max() - hour.min() >= 720:
        raise ValueError("Expected at most 720 hourly steps")
    n = len(hour)
    ids, inv = np.unique(np.r_[frame.nameOrig, frame.nameDest], return_inverse=True)
    sender, dest = np.split(inv, [n])
    transfer = frame.type.to_numpy() == "TRANSFER"
    cash = frame.type.to_numpy() == "CASH_OUT"
    mule = np.where(transfer, dest, sender)
    graph = csr_matrix(
        (np.ones(transfer.sum()), (sender[transfer], dest[transfer])), shape=(len(ids), len(ids))
    )
    graph.data[:] = 1
    reverse = graph.T.tocsr()
    degree_s = np.asarray(graph.sum(axis=1)).ravel()
    degree_m = np.asarray(reverse.sum(axis=1)).ravel()
    result = np.zeros((n, 7), np.float32)
    inv_s = 1 / np.maximum(1, degree_s)
    inv_m = 1 / np.maximum(1, degree_m)
    self_m = reverse @ inv_s
    self_s = graph @ inv_m
    sender_mass = np.zeros(len(ids))
    sender_count = np.zeros(len(ids))
    events = transfer | cash
    # Sweep the two ends of the excluded episode, updating only affected accounts.
    by_hour = np.argsort(hour, kind="stable")

    def at(h):
        return by_hour[np.searchsorted(hour_sorted, h) : np.searchsorted(hour_sorted, h + 1)]

    hour_sorted = hour[by_hour]
    mass = np.zeros(len(ids))
    count = np.zeros(len(ids))

    def update(rows, sign):
        transfers = rows[transfer[rows]]
        np.add.at(sender_mass, sender[transfers], sign * scores[transfers])
        np.add.at(sender_count, sender[transfers], sign)
        rows = rows[events[rows]]
        np.add.at(mass, mule[rows], sign * scores[rows])
        np.add.at(count, mule[rows], sign)

    start = int(hour.min())
    update(np.flatnonzero(hour > start + 30), 1)
    for h in range(start, int(hour.max()) + 1):
        if h > start:
            update(at(h - 31), 1)
            update(at(h + 30), -1)
        rows = at(h)
        # A sender's other destinations and a mule's other senders' destinations.
        risk = np.maximum(0, mass) / (2 + count)
        neighbor_sum = graph @ risk
        sender_mean = neighbor_sum / np.maximum(1, degree_s)
        other_sum = reverse @ sender_mean - risk * self_m
        other_weight = degree_m - self_m
        m = mule[rows]
        s = sender[rows]
        result[rows, 0] = mass[m].clip(0)
        result[rows, 1] = count[m]
        result[rows, 2] = (mass[m].clip(0) + 0.02) / (count[m] + 2)
        result[rows, 3] = risk[s]
        result[rows, 4] = np.where(
            transfer[rows], (neighbor_sum[s] - risk[m]) / np.maximum(1, degree_s[s] - 1), sender_mean[s]
        )
        result[rows, 5] = other_sum[m].clip(0) / np.maximum(1e-8, other_weight[m])
        sender_risk = sender_mass.clip(0) / (2 + sender_count)
        shared_mule = graph @ ((reverse @ sender_risk) * inv_m) - sender_risk * self_s
        result[rows, 6] = shared_mule[s].clip(0) / np.maximum(1e-8, degree_s[s] - self_s[s])
    return result
