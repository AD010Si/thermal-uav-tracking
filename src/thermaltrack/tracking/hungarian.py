"""Hungarian algorithm (Kuhn-Munkres with dual potentials), O(n^2 m).

Finds the one-to-one assignment of rows to columns with the smallest total cost.
Each row is added in turn; a shortest augmenting path (Dijkstra on reduced costs
c[i, j] - u[i] - v[j]) is found, and the potentials u, v are shifted so that every
cost on that path becomes zero. Reduced costs never go negative, which is what
proves the final assignment optimal (LP duality).
"""
import numpy as np


def linear_assignment(cost):
    """Return (rows, cols) index arrays of a minimum-cost assignment.

    Works for rectangular matrices: min(n, m) pairs are returned. Costs must be finite;
    to forbid a pair, give it a large cost and filter the result afterwards.
    """
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2:
        raise ValueError("cost must be a 2-D matrix")
    if cost.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost must be finite")
    transposed = cost.shape[0] > cost.shape[1]
    if transposed:  # the algorithm needs rows <= columns
        cost = cost.T
    n, m = cost.shape

    # 1-indexed: column 0 is a virtual start column, p[j] = row assigned to column j (0 = none)
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            reduced = cost[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (reduced < minv[1:])
            minv[1:][better] = reduced[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:  # flip the augmenting path
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    cols = np.nonzero(p[1:])[0]
    rows = p[1:][cols] - 1
    order = np.argsort(rows)
    rows, cols = rows[order], cols[order]
    if transposed:
        rows, cols = cols, rows
        order = np.argsort(rows)
        rows, cols = rows[order], cols[order]
    return rows, cols
