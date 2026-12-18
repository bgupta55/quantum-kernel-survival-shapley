import numpy as np
from scipy import stats


def nb(d, ratio=4.0):
    d = np.asarray(d, float); K = len(d); m = d.mean(); v = d.var(ddof=1)
    se = np.sqrt(max((1 / K + 1 / ratio) * v, 1e-12)); t95 = stats.t.ppf(.975, K - 1); t90 = stats.t.ppf(.95, K - 1)
    p = max(1 - stats.t.cdf((m + .02) / se, K - 1), 1 - stats.t.cdf((.02 - m) / se, K - 1))
    ci90 = [m - t90 * se, m + t90 * se]; ci95 = [m - t95 * se, m + t95 * se]
    verdict = "equivalent" if (ci90[0] > -.02 and ci90[1] < .02) else "quantum superior" if ci95[0] > 0 else "quantum inferior" if ci95[1] < 0 else "inconclusive"
    return dict(mean=float(m), se=float(se), ci95=[float(x) for x in ci95], ci90=[float(x) for x in ci90], delta_star=float(max(abs(ci90[0]), abs(ci90[1]))),
                tost_p_002=float(p), verdict=verdict, K=int(K))




def pool(y, se, delta=0.02):
    y, se = np.asarray(y), np.asarray(se); k = len(y); w = 1 / se ** 2
    fe = (w * y).sum() / w.sum(); Q = (w * (y - fe) ** 2).sum()
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); ws = 1 / (se ** 2 + tau2)
    mu = (ws * y).sum() / ws.sum(); sedl = 1 / np.sqrt(ws.sum()); q = (ws * (y - mu) ** 2).sum() / (k - 1)
    se_t = max(sedl, np.sqrt(q) * sedl); df = k - 1
    t95, t90 = stats.t.ppf(.975, df), stats.t.ppf(.95, df)
    p = max(1 - stats.t.cdf((mu + delta) / se_t, df), 1 - stats.t.cdf((delta - mu) / se_t, df))
    return dict(k=k, mean=float(mu), se=float(se_t), ci95=[float(mu - t95 * se_t), float(mu + t95 * se_t)], delta_star=float(abs(mu) + t90 * se_t), tost_p_002=float(p),
                Q=float(Q), I2_pct=float(max(0, (Q - (k - 1)) / Q) * 100) if Q > 0 else 0.0, tau2=float(tau2), weights_pct=(100 * w / w.sum()).tolist())
