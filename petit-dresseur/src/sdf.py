"""Petit modeleur organique : formes implicites fusionnées -> maillage lisse + poids d'os."""
import numpy as np
from skimage import measure
from scipy import sparse


def rot(ax, ay, az):
    ax, ay, az = np.radians([ax, ay, az])
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    X = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Z @ Y @ X


def ell(P, c, r, R=None):
    q = P - np.asarray(c, np.float32)
    if R is not None:
        q = q @ np.asarray(R, np.float32)          # monde -> local
    r = np.asarray(r, np.float32)
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / (r * r), axis=-1) + 1e-9
    return k0 * (k0 - 1) / k1


def cone(P, a, b, ra, rb):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    ab = b - a
    t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(P - (a + t[..., None] * ab), axis=-1) - (ra + (rb - ra) * t)


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * h * k / 6


def smax(a, b, k):
    return -smin(-a, -b, k)


class Forme:
    """Suite de primitives (distance, os, lissage)."""

    def __init__(self):
        self.ops = []

    def ell(self, c, r, os, k=.05, R=None):
        r = (r,) * 3 if np.isscalar(r) else r
        self.ops.append(('u', lambda P: ell(P, c, r, R), os, k)); return self

    def cone(self, a, b, ra, rb, os, k=.05):
        self.ops.append(('u', lambda P: cone(P, a, b, ra, rb), os, k)); return self

    def moins(self, f, k=.01):
        self.ops.append(('s', f, None, k)); return self

    def plus(self, f, os, k=.01):
        self.ops.append(('u', f, os, k)); return self

    def d(self, P):
        D = None
        for t, f, _, k in self.ops:
            v = f(P)
            if D is None: D = v
            elif t == 'u': D = smin(D, v, k)
            else: D = smax(D, -v, k)
        return D

    def poids(self, V, tau=.03):
        os = sorted({o for t, _, o, _ in self.ops if o})
        A = np.full((len(V), len(os)), 1e9)
        for t, f, o, _ in self.ops:
            if t == 'u':
                j = os.index(o); A[:, j] = np.minimum(A[:, j], f(V.astype(np.float32)))
        A -= A.min(1, keepdims=True)
        W = np.exp(-A / tau)
        W[W < .02] = 0
        W /= W.sum(1, keepdims=True)
        return {o: W[:, i] for i, o in enumerate(os) if W[:, i].max() > 0}

    def maille(self, lo, hi, h, lisse=4):
        lo = np.array(lo, float); hi = np.array(hi, float)
        n = np.ceil((hi - lo) / h).astype(int) + 1
        xs = [lo[i] + h * np.arange(n[i]) for i in range(3)]
        vol = np.empty(n, np.float32)
        YZ = np.stack(np.meshgrid(xs[1], xs[2], indexing='ij'), -1)
        for s in range(0, n[0], 12):               # par tranches : mémoire bornée
            xx = xs[0][s:s + 12]
            P = np.empty((len(xx), n[1], n[2], 3), np.float32)
            P[..., 0] = xx[:, None, None]; P[..., 1:] = YZ
            vol[s:s + 12] = self.d(P)
        V, F, _, _ = measure.marching_cubes(vol, 0.0, spacing=(h, h, h))
        V = V + lo
        V = lissage(V, F, lisse)
        return V, F[:, ::-1]


def lissage(V, F, n, lam=.5, mu=-.52):
    if not n: return V
    N = len(V)
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = sparse.csr_matrix((np.ones(len(i)), (i, j)), (N, N)); A.data[:] = 1
    L = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(n):
        V = V + lam * (L @ V - V)
        V = V + mu * (L @ V - V)
    return V
