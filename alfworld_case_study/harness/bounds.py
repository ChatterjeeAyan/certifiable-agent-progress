"""Certificates (shared definitions of the paper).
All functions return (1-delta) LOWER confidence bounds.
"""
import math
import numpy as np
from scipy.stats import beta

LN2 = math.log(2.0)

def kl_bern(q, p):
    eps = 1e-15
    q = min(max(q, eps), 1 - eps); p = min(max(p, eps), 1 - eps)
    return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))

def kl_inv_lower(phat, c):
    """inf{p <= phat : kl(phat || p) <= c}  (bisection)."""
    if c <= 0: return phat
    if phat <= 0: return 0.0
    lo, hi = 0.0, phat
    for _ in range(100):
        mid = (lo + hi) / 2
        if kl_bern(phat, mid) > c: lo = mid
        else: hi = mid
    return hi

def complexity(n, delta, bits=0.0):
    """c = (b ln2 + ln(2 sqrt(n)/delta)) / n  (Maurer / Langford-Seeger Occam form)."""
    return (bits * LN2 + math.log(2 * math.sqrt(n) / delta)) / n

def occam_lower(values, delta=0.05, bits=0.0):
    """kl-inverse lower bound on the mean of [0,1]-valued iid values with prior mass 2^-bits."""
    v = np.asarray(values, float); n = len(v)
    return kl_inv_lower(float(v.mean()), complexity(n, delta, bits))

def clopper_pearson_lower(k, n, delta=0.05):
    """one-sided exact (1-delta) lower bound."""
    return 0.0 if k == 0 else float(beta.ppf(delta, k, n - k + 1))

def emp_bernstein_lower(values, delta=0.05, bits=0.0):
    """Maurer & Pontil (2009) empirical Bernstein lower bound for [0,1] values;
    union cost enters as ln(2^bits * 2/delta)."""
    v = np.asarray(values, float); n = len(v)
    if n < 2: return 0.0
    L = bits * LN2 + math.log(2.0 / delta)
    var = v.var(ddof=1)
    return max(0.0, float(v.mean() - math.sqrt(2 * var * L / n) - 7 * L / (3 * (n - 1))))

def paired_gain_lower(x_h, x_0, delta=0.05, bits=0.0):
    """Lower bound on mu(h)-mu(0) from paired per-unit differences d in [-1,1]
    via kl-inverse on (d+1)/2 in [0,1]."""
    d = (np.asarray(x_h, float) - np.asarray(x_0, float) + 1.0) / 2.0
    return 2.0 * occam_lower(d, delta, bits) - 1.0

def paired_gain_lower_eb(x_h, x_0, delta=0.05, bits=0.0):
    d = (np.asarray(x_h, float) - np.asarray(x_0, float) + 1.0) / 2.0
    return 2.0 * emp_bernstein_lower(d, delta, bits) - 1.0

def kl_inv_upper(phat, c):
    """sup{p >= phat : kl(phat || p) <= c}."""
    if c <= 0: return phat
    if phat >= 1: return 1.0
    lo, hi = phat, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if kl_bern(phat, mid) > c: hi = mid
        else: lo = mid
    return lo

def paired_gain_lower_split(x_h, x_0, delta=0.05, bits=0.0):
    """McNemar-type split-kl bound: mu(h)-mu(0) = E[d+] - E[d-] with d+ = max(d,0), d- = max(-d,0) in [0,1];
    lower kl-inverse on E[d+] and upper kl-inverse on E[d-], each at delta/2 (and prior mass 2^-bits)."""
    d = np.asarray(x_h, float) - np.asarray(x_0, float); n = len(d)
    c = complexity(n, delta / 2, bits)
    return kl_inv_lower(float(np.maximum(d, 0).mean()), c) - kl_inv_upper(float(np.maximum(-d, 0).mean()), c)
