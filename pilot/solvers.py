"""Ways of reconstructing the map from the text alone.

Everything here reads only the corpus text: town identities come from the
names that appear in it, never from the hidden world.

- majority:   take the median claim for each pair of towns, fit a map.
- corrected:  majority map, then the best single global linear correction
              (stretch/shear/scale) that fits the surveyor's few true distances.
- joint:      fit the map and a personal distortion for every speaker at the
              same time, with the surveyor assumed accurate. This solver knows
              the *form* of the per-speaker bias, which is what makes it the
              solvability check: if even this can't recover the map, a
              language model trained on the same text can't be expected to.
"""

import re
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

LINE = re.compile(r"^From (\w+) to (\w+) is (\d+) km\.$")


@dataclass
class Parsed:
    towns: list[str]
    speakers: list[str]       # index len(speakers)-1 is the surveyor
    spk: np.ndarray           # speaker index per statement
    j: np.ndarray
    k: np.ndarray
    d: np.ndarray             # claimed km

    @property
    def surveyor(self) -> int:
        return len(self.speakers) - 1


def parse(corpus: str, survey: str) -> Parsed:
    speakers, rows = [], []
    for line in (corpus + "\n" + survey).splitlines():
        line = line.strip()
        if line.startswith("#"):
            speakers.append(line.lstrip("# "))
        elif m := LINE.match(line):
            rows.append((len(speakers) - 1, m[1], m[2], float(m[3])))
    towns = sorted({r[1] for r in rows} | {r[2] for r in rows})
    idx = {t: i for i, t in enumerate(towns)}
    spk = np.array([r[0] for r in rows])
    j = np.array([idx[r[1]] for r in rows])
    k = np.array([idx[r[2]] for r in rows])
    d = np.array([r[3] for r in rows])
    return Parsed(towns, speakers, spk, j, k, d)


def median_claims(p: Parsed) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = np.minimum(p.j, p.k), np.maximum(p.j, p.k)
    keys = a * len(p.towns) + b
    uniq, inv = np.unique(keys, return_inverse=True)
    med = np.array([np.median(p.d[inv == u]) for u in range(len(uniq))])
    return uniq // len(p.towns), uniq % len(p.towns), med


def _classical_mds_init(n, j, k, d) -> np.ndarray:
    g = coo_matrix((d, (j, k)), shape=(n, n)).tocsr()
    ncomp, _ = connected_components(g, directed=False)
    if ncomp > 1:
        raise ValueError(f"statement graph has {ncomp} disconnected pieces")
    sp = shortest_path(g, directed=False)
    h = np.eye(n) - 1.0 / n
    b = -0.5 * h @ (sp ** 2) @ h
    w, v = np.linalg.eigh(b)
    return v[:, -2:] * np.sqrt(np.maximum(w[-2:], 1e-9))


def _fit_map(n, j, k, d, x0) -> np.ndarray:
    """Minimise sum (log claimed - log |x_j - x_k|)^2 over positions."""
    m = len(d)
    rows = np.repeat(np.arange(m), 4)
    cols = np.stack([2 * j, 2 * j + 1, 2 * k, 2 * k + 1], axis=1).ravel()
    logd = np.log(d)

    def res(theta):
        x = theta.reshape(n, 2)
        u = x[j] - x[k]
        return logd - 0.5 * np.log((u ** 2).sum(1) + 1e-9)

    def jac(theta):
        x = theta.reshape(n, 2)
        u = x[j] - x[k]
        g = -u / ((u ** 2).sum(1, keepdims=True) + 1e-9)
        vals = np.concatenate([g, -g], axis=1).ravel()
        return coo_matrix((vals, (rows, cols)), shape=(m, 2 * n)).tocsr()

    out = least_squares(res, x0.ravel(), jac=jac, method="trf", max_nfev=500)
    return out.x.reshape(n, 2)


def majority(p: Parsed) -> np.ndarray:
    a, b, med = median_claims(p)
    x0 = _classical_mds_init(len(p.towns), a, b, med)
    return _fit_map(len(p.towns), a, b, med, x0)


def corrected(p: Parsed, x_major: np.ndarray | None = None) -> np.ndarray:
    x = majority(p) if x_major is None else x_major
    s = p.spk == p.surveyor
    j, k, logd = p.j[s], p.k[s], np.log(p.d[s])
    u = x[j] - x[k]

    def res(g):
        v = u @ g.reshape(2, 2).T
        return logd - 0.5 * np.log((v ** 2).sum(1))

    g = least_squares(res, np.eye(2).ravel()).x.reshape(2, 2)
    return x @ g.T


def joint(p: Parsed, x_init: np.ndarray) -> np.ndarray:
    """Fit positions plus a symmetric 2x2 distortion per speaker (surveyor = I)."""
    n, ns, m = len(p.towns), len(p.speakers) - 1, len(p.d)
    j, k, spk, logd = p.j, p.k, p.spk, np.log(p.d)
    free = spk != p.surveyor
    nx = 2 * n
    rows_x = np.repeat(np.arange(m), 4)
    cols_x = np.stack([2 * j, 2 * j + 1, 2 * k, 2 * k + 1], axis=1).ravel()
    rows_a = np.repeat(np.flatnonzero(free), 3)
    cols_a = (nx + 3 * spk[free][:, None] + np.arange(3)).ravel()

    def unpack(theta):
        x = theta[:nx].reshape(n, 2)
        a = theta[nx:].reshape(ns, 3)
        aa = np.ones(m); bb = np.zeros(m); dd = np.ones(m)
        aa[free], bb[free], dd[free] = a[spk[free]].T
        return x, aa, bb, dd

    def fwd(theta):
        x, aa, bb, dd = unpack(theta)
        u = x[j] - x[k]
        v = np.stack([aa * u[:, 0] + bb * u[:, 1], bb * u[:, 0] + dd * u[:, 1]], 1)
        n2 = (v ** 2).sum(1) + 1e-9
        return u, v, n2, aa, bb, dd

    def res(theta):
        _, _, n2, *_ = fwd(theta)
        return logd - 0.5 * np.log(n2)

    def jac(theta):
        u, v, n2, aa, bb, dd = fwd(theta)
        av = np.stack([aa * v[:, 0] + bb * v[:, 1], bb * v[:, 0] + dd * v[:, 1]], 1)
        gu = -av / n2[:, None]
        vals_x = np.concatenate([gu, -gu], axis=1).ravel()
        ga = -np.stack([v[:, 0] * u[:, 0],
                        v[:, 0] * u[:, 1] + v[:, 1] * u[:, 0],
                        v[:, 1] * u[:, 1]], 1) / n2[:, None]
        vals_a = ga[free].ravel()
        return coo_matrix((np.concatenate([vals_x, vals_a]),
                           (np.concatenate([rows_x, rows_a]),
                            np.concatenate([cols_x, cols_a]))),
                          shape=(m, nx + 3 * ns)).tocsr()

    theta0 = np.concatenate([x_init.ravel(), np.tile([1.0, 0.0, 1.0], ns)])
    out = least_squares(res, theta0, jac=jac, method="trf", max_nfev=1000)
    return out.x[:nx].reshape(n, 2)


def rescale_to_surveyor(p: Parsed, x: np.ndarray) -> np.ndarray:
    """Fix the overall scale exactly from the surveyor's distances.

    In `joint`, scaling every speaker's distortion up and the map down fits the
    speakers equally well; only the surveyor's few sentences pin the scale, and
    with ~1M other sentences the optimiser can stop before settling it.
    """
    s = p.spk == p.surveyor
    u = np.linalg.norm(x[p.j[s]] - x[p.k[s]], axis=1)
    return x * np.exp(np.median(np.log(p.d[s]) - np.log(u)))
