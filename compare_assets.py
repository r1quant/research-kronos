"""
compare_assets.py — compara o edge do Kronos (parcial K|trailing,Parkinson) entre
ativos, a partir dos CSVs gerados por kronos_features.py. Reprodutível e reusável:
basta apontar ASSETS para os arquivos. Gera fig6_generalization.png e imprime a tabela.
"""
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib import rcParams

ASSETS = {"BTC": "features_kronos_btc.csv", "ETH": "features_kronos_eth.csv"}
COLORS = {"BTC": "#27406b", "ETH": "#7a5195"}
HOR = [6, 12, 24]
ANN = np.sqrt(8760) * 100.0
rcParams.update({"font.family": "serif", "font.size": 10.5, "axes.edgecolor": "#444",
                 "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#e6e6e6",
                 "grid.linewidth": 0.7, "figure.dpi": 150, "savefig.dpi": 150, "axes.axisbelow": True})


def fwd_rv(c, h):
    o = np.full(len(c), np.nan)
    for i in range(len(c) - h):
        o[i] = np.std(np.diff(np.log(c[i:i + h + 1]))) * ANN
    return o


def partial(x, y, ctrls):
    m = np.isfinite(x) & np.isfinite(y)
    for cc in ctrls:
        m &= np.isfinite(cc)
    R = lambda v: stats.rankdata(v[m])
    X = R(x); Y = R(y); C = np.column_stack([np.ones(m.sum())] + [R(cc) for cc in ctrls])
    rx = X - C @ np.linalg.lstsq(C, X, rcond=None)[0]
    ry = Y - C @ np.linalg.lstsq(C, Y, rcond=None)[0]
    return np.corrcoef(rx, ry)[0, 1]


def pci(x, y, ctrls, B=1500, seed=0):
    rng = np.random.default_rng(seed); m = np.isfinite(x) & np.isfinite(y)
    for cc in ctrls:
        m &= np.isfinite(cc)
    xs, ys = x[m], y[m]; cs = [cc[m] for cc in ctrls]; n = m.sum(); e = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        e.append(partial(xs[i], ys[i], [cc[i] for cc in cs]))
    return np.percentile(e, 2.5), np.percentile(e, 97.5)


res = {}
print("ativo | h  | parcial(K|tr,pk)  IC95%")
for asset, path in ASSETS.items():
    d = pd.read_csv(path); c = d["close"].values
    t = d["trail_vol"].values; p = d["park_vol"].values
    res[asset] = []
    for h in HOR:
        rv = fwd_rv(c, h); k = d[f"kvol_{h}h"].values
        pr = partial(k, rv, [t, p]); lo, hi = pci(k, rv, [t, p])
        res[asset].append((pr, pr - lo, hi - pr))
        print(f"{asset:5s} | {h:2d}h|   {pr:+.3f}      [{lo:+.3f},{hi:+.3f}]")

fig, ax = plt.subplots(figsize=(8.4, 5.4))
x = np.arange(len(HOR)); w = 0.8 / len(ASSETS)
for j, asset in enumerate(ASSETS):
    vals = [r[0] for r in res[asset]]
    err = np.array([[r[1] for r in res[asset]], [r[2] for r in res[asset]]])
    off = (j - (len(ASSETS) - 1) / 2) * w
    ax.bar(x + off, vals, w, yerr=err, capsize=4, label=asset, color=COLORS[asset],
           error_kw=dict(lw=1.1, ecolor="#333"))
    for xi, v in zip(x + off, vals):
        ax.annotate(f"{v:+.2f}", (xi, v), ha="center", va="bottom", fontsize=8.5,
                    xytext=(0, 5), textcoords="offset points")
ax.axhline(0, color="#444", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([f"{h}h" for h in HOR])
ax.set_ylabel("parcial de Spearman: Kronos | (trailing + Parkinson)")
ax.set_xlabel("horizonte")
ax.set_title("Generalização: o edge do Kronos sobre as baselines, BTC vs ETH",
             fontweight="bold", fontsize=12)
ax.legend(frameon=False, fontsize=10, title="ativo")
ax.annotate("ETH mantém o sinal (robusto, IC>0), porém menor no curto prazo;\n"
            "converge com o BTC no horizonte de 24h",
            (0.5, 0.97), xycoords="axes fraction", ha="center", va="top", fontsize=8.6, color="#555")
fig.tight_layout(); fig.savefig("fig6_generalization.png", bbox_inches="tight", facecolor="white")
print("[ok] fig6_generalization.png")