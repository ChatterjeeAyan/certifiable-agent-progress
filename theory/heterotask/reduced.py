"""Exact size of the sign test on the reduced family (Lemma R in hetero_validity.md):
   nA tasks fully discordant (+1 w.p. th, -1 w.p. 1-th),
   nB tasks (+1 w.p. a, 0 otherwise), nC tasks (-1 w.p. b, 0 otherwise),
   dp deterministic +1, dm deterministic -1.
   Null boundary: nA(2th-1) + nB a + dp = nC b + dm.
"""
import numpy as np
from scipy.stats import binom
from common import sign_region, alpha_star, joint

def size_reduced(R, nA, th, nB, a, nC, b, dp, dm):
    pA = binom.pmf(np.arange(nA + 1), nA, th)
    pB = binom.pmf(np.arange(nB + 1), nB, a)
    pC = binom.pmf(np.arange(nC + 1), nC, b)
    x = np.arange(nA + 1)[:, None, None]; y = np.arange(nB + 1)[None, :, None]; z = np.arange(nC + 1)[None, None, :]
    T = R[x + y + dp, nA - x + z + dm]
    return float(np.einsum('x,y,z,xyz->', pA, pB, pC, T))

def grid_tuple(R, nA, nB, nC, dp, dm, G=41):
    """Max of size over the 2-parameter null slice for this tuple, on a grid.
    Returns (best value, (th,a,b))."""
    x = np.arange(nA + 1); y = np.arange(nB + 1); z = np.arange(nC + 1)
    T = R[x[:, None, None] + y[None, :, None] + dp, nA - x[:, None, None] + z[None, None, :] + dm].astype(float)
    if nC > 0:
        th = np.linspace(0, 1, G) if nA > 0 else np.array([0.5])
        av = np.linspace(0, 1, G) if nB > 0 else np.array([0.0])
        b = (nA * (2 * th[:, None] - 1) + nB * av[None, :] + dp - dm) / nC
        ok = (b >= -1e-12) & (b <= 1 + 1e-12); b = np.clip(b, 0, 1)
        pA = binom.pmf(x[None, :], nA, th[:, None]); pB = binom.pmf(y[None, :], nB, av[:, None])
        pC = binom.pmf(z[None, None, :], nC, b[:, :, None])
        M = np.einsum('ix,xyz->iyz', pA, T); Q = np.einsum('jy,iyz->ijz', pB, M)
        P = np.einsum('ijz,ijz->ij', pC, Q); P[~ok] = -1
        i, j = np.unravel_index(np.argmax(P), P.shape)
        return P[i, j], (th[i], av[j], b[i, j])
    elif nB > 0:
        th = np.linspace(0, 1, G * 4) if nA > 0 else np.array([0.5])
        av = (dm - dp - nA * (2 * th - 1)) / nB
        ok = (av >= -1e-12) & (av <= 1 + 1e-12); av = np.clip(av, 0, 1)
        pA = binom.pmf(x[None, :], nA, th[:, None]); pB = binom.pmf(y[None, :], nB, av[:, None])
        P = np.einsum('ix,iy,xy->i', pA, pB, T[:, :, 0]); P[~ok] = -1
        i = np.argmax(P); return P[i], (th[i], av[i], 0.0)
    elif nA > 0:
        th = (dm - dp + nA) / (2 * nA)
        if th < 0 or th > 1: return -1, None
        return float(binom.pmf(x, nA, th) @ T[:, 0, 0]), (th, 0.0, 0.0)
    else:
        if dp != dm: return -1, None
        return float(T[0, 0, 0]), (0.5, 0, 0)

if __name__ == "__main__":
    # consistency check against the generic DP
    rng = np.random.default_rng(1)
    R = sign_region(30, 0.05)
    for _ in range(5):
        nA, nB, nC, dp, dm = 6, 4, 9, 2, 0
        th, a = rng.random(), rng.random()
        b = (nA * (2 * th - 1) + nB * a + dp - dm) / nC
        if not 0 <= b <= 1: continue
        p = [th] * nA + [a] * nB + [0] * nC + [1] * dp + [0] * dm
        q = [1 - th] * nA + [0] * nB + [b] * nC + [0] * dp + [1] * dm
        J = joint(np.array(p), np.array(q)); s1 = (J * R[:J.shape[0], :J.shape[1]]).sum()
        print(s1, size_reduced(R, nA, th, nB, a, nC, b, dp, dm))
