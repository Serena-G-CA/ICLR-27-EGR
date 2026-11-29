from __future__ import annotations
import hashlib, json, math, os, platform, sys
from pathlib import Path
import numpy as np

LAMBDAS = np.array([0.03,0.06,0.10,0.18,0.30,0.45,0.65,0.82], dtype=float)


def stable_seed(*parts) -> int:
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16)


def gamma_log(T: int) -> np.ndarray:
    t = np.arange(1, T+1, dtype=float)
    g = 1.0/(t*np.log(t+1.0)**2)
    return g/g.sum()


def evalue_from_rademacher_plus_count(k: np.ndarray, B: int, lambdas=LAMBDAS) -> np.ndarray:
    k = np.asarray(k)
    logw = k[..., None]*np.log1p(lambdas) + (B-k)[..., None]*np.log1p(-lambdas)
    return np.exp(logw).mean(axis=-1)


def mixture_update(wealth: np.ndarray, y: np.ndarray, lambdas=LAMBDAS) -> np.ndarray:
    wealth *= (1.0 + y[:, None] * lambdas[None, :])
    return wealth.mean(axis=1)


def mc_mean_se(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    m = float(np.nanmean(x))
    if np.sum(~np.isnan(x)) <= 1:
        return m, float('nan')
    se = float(np.nanstd(x, ddof=1)/np.sqrt(np.sum(~np.isnan(x))))
    return m, se


def wilson_interval(k: int, n: int, z: float=1.959963984540054):
    if n <= 0:
        return (float('nan'), float('nan'))
    p = k/n
    den = 1 + z*z/n
    cen = (p + z*z/(2*n))/den
    half = z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return max(0.0, cen-half), min(1.0, cen+half)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding='utf-8')


def env_info():
    import numpy, pandas, scipy, sklearn, matplotlib
    return {
        'python': sys.version,
        'platform': platform.platform(),
        'numpy': numpy.__version__,
        'pandas': pandas.__version__,
        'scipy': scipy.__version__,
        'scikit_learn': sklearn.__version__,
        'matplotlib': matplotlib.__version__,
    }


def sha256_file(path: Path, chunk=1<<20):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while True:
            b=f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()
