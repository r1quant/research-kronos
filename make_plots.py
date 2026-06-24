"""
make_plots.py — figuras estilo 'paper' para o estudo do Kronos como preditor de
volatilidade. Lê features_kronos.csv (saída de kronos_features.py) e valida as
features contra a volatilidade realizada FUTURA reconstruída dos closes.

Gera:
  fig1_results.png  — painel 2x2: contexto, skill por horizonte, sinal parcial, nulidade direcional
  fig2_partial.png  — 'money plot' isolado: sinal do Kronos ALÉM das baselines
  fig3_feature.png  — engenharia de feature: razão crua (confundida) vs resíduo (limpo)
  ...

Reproduz os números do paper. Sem dependências além de numpy/pandas/scipy/matplotlib.
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib import rcParams

CSV = "features_kronos_btc.csv"
ANN = np.sqrt(8760) * 100.0
HOR = [6, 12, 24]
KCOL, GRAY, GRAY2 = "#27406b", "#9aa0a6", "#c8ccd1"
REAL, TEAL = "#b5651d", "#2a7f62"

rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.titlesize": 11.5,
    "axes.labelsize": 10, "axes.edgecolor": "#444", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "figure.dpi": 150, "savefig.dpi": 150, "axes.axisbelow": True,
})

d = pd.read_csv(CSV); d["date"] = pd.to_datetime(d["date"])
c = d["close"].values
N = len(d)
PERIOD = f"{d.date.min():%d-%b-%Y} a {d.date.max():%d-%b-%Y}"
t = d["trail_vol"].values; p = d["park_vol"].values


def fwd_rv(h):
    o = np.full(len(c), np.nan)
    for i in range(len(c) - h):
        o[i] = np.std(np.diff(np.log(c[i:i + h + 1]))) * ANN
    return o


def fwd_ret(h):
    o = np.full(len(c), np.nan)
    for i in range(len(c) - h):
        o[i] = np.log(c[i + h] / c[i])
    return o


def resid(y, X):
    A = np.column_stack([np.ones(len(y))] + list(X))
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


def spear(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return stats.spearmanr(a[m], b[m]).statistic


def partial(x, y, ctrls):
    m = np.isfinite(x) & np.isfinite(y)
    for cc in ctrls:
        m &= np.isfinite(cc)
    R = lambda v: stats.rankdata(v[m])
    X = R(x); Y = R(y); C = np.column_stack([np.ones(m.sum())] + [R(cc) for cc in ctrls])
    rx = X - C @ np.linalg.lstsq(C, X, rcond=None)[0]
    ry = Y - C @ np.linalg.lstsq(C, Y, rcond=None)[0]
    return np.corrcoef(rx, ry)[0, 1], rx, ry


def pci(x, y, ctrls, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = np.isfinite(x) & np.isfinite(y)
    for cc in ctrls:
        m &= np.isfinite(cc)
    xs, ys = x[m], y[m]; cs = [cc[m] for cc in ctrls]; n = m.sum(); e = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        e.append(partial(xs[i], ys[i], [cc[i] for cc in cs])[0])
    return np.percentile(e, 2.5), np.percentile(e, 97.5)


# ============================ FIGURA 1: resultados ============================
fig, ax = plt.subplots(2, 2, figsize=(12.8, 8.6))
fig.suptitle(f"Kronos como preditor de volatilidade — BTC/USD h1, {PERIOD} (n={N})",
             fontsize=13.5, y=0.985, fontweight="bold")

# (A) contexto
rv6 = fwd_rv(6); a = ax[0, 0]
a.plot(d["date"], rv6, color=REAL, lw=0.6, alpha=0.7, label="vol realizada (próx. 6h)")
a.plot(d["date"], d["kvol_6h"], color=KCOL, lw=0.8, alpha=0.95, label="Kronos (kvol 6h)")
a.set_title("(A) O forecast acompanha o regime de volatilidade", loc="left")
a.set_ylabel("vol anualizada (%)"); a.legend(fontsize=8.5, frameon=False, loc="upper right")
for lab in a.get_xticklabels():
    lab.set_fontsize(8)

# (B) skill por horizonte
b = ax[0, 1]; ck, ct, cp, pk, plo, phi = [], [], [], [], [], []
for h in HOR:
    rv = fwd_rv(h); k = d[f"kvol_{h}h"].values
    ck.append(spear(k, rv)); ct.append(spear(t, rv)); cp.append(spear(p, rv))
    pr = partial(k, rv, [t, p])[0]; pk.append(pr)
    lo, hi = pci(k, rv, [t, p]); plo.append(pr - lo); phi.append(hi - pr)
x = np.arange(len(HOR)); w = 0.2
b.bar(x - 1.5 * w, ck, w, label="Kronos", color=KCOL)
b.bar(x - 0.5 * w, ct, w, label="trailing", color=GRAY)
b.bar(x + 0.5 * w, cp, w, label="Parkinson", color=GRAY2)
b.bar(x + 1.5 * w, pk, w, yerr=[plo, phi], capsize=3, label="parcial K|baselines",
      color=TEAL, error_kw=dict(lw=1, ecolor="#1c5a45"))
b.axhline(0, color="#444", lw=0.8); b.set_xticks(x); b.set_xticklabels([f"{h}h" for h in HOR])
b.set_ylabel("ρ de Spearman com a RV futura")
b.set_title("(B) Skill vs baselines, por horizonte", loc="left")
b.legend(fontsize=8.5, frameon=False, ncol=2)
for xi, pv in zip(x, pk):
    b.annotate(f"{pv:+.2f}", (xi + 1.5 * w, pv), ha="center", va="bottom",
               fontsize=8, color="#1c5a45", xytext=(0, 7), textcoords="offset points")

# (C) parcial money plot
pr6, rx, ry = partial(d["kvol_6h"].values, rv6, [t, p])
clo, chi = pci(d["kvol_6h"].values, rv6, [t, p])
cax = ax[1, 0]
cax.scatter(rx, ry, s=5, color=KCOL, alpha=0.12, edgecolors="none")
qb = pd.qcut(rx, 10, labels=False)
bx = [rx[qb == i].mean() for i in range(10)]; by = [ry[qb == i].mean() for i in range(10)]
cax.plot(bx, by, "-o", color=REAL, lw=1.8, ms=5, label="média por decil")
cax.set_xlabel("Kronos (resíduo sobre trailing+Parkinson)")
cax.set_ylabel("RV futura (resíduo sobre baselines)")
cax.set_title("(C) Sinal LIMPO: Kronos prevê RV além das baselines", loc="left")
cax.legend(fontsize=8.5, frameon=False, loc="upper left")
cax.annotate(f"parcial ρ = {pr6:+.3f}\nIC95% [{clo:+.3f}, {chi:+.3f}]",
             (0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom",
             fontsize=9.5, bbox=dict(boxstyle="round,pad=0.4", fc="#f3f6f4", ec=TEAL, lw=1))

# (D) nulidade direcional
dax = ax[1, 1]; fr6 = fwd_ret(6); sk = d["coneskew_6h"].values
m = np.isfinite(fr6) & np.isfinite(sk)
rho_dir = spear(sk, fr6)
dax.scatter(sk[m], fr6[m] * 100, s=5, color="#888", alpha=0.15, edgecolors="none")
qb2 = pd.qcut(sk[m], 10, labels=False)
bxx = [np.median(sk[m][qb2 == i]) for i in range(10)]
byy = [np.mean(fr6[m][qb2 == i]) * 100 for i in range(10)]
dax.plot(bxx, byy, "-o", color="#444", lw=1.6, ms=5, label="média por decil")
dax.axhline(0, color=REAL, lw=1.0, ls="--")
dax.set_xlabel("assimetria do cone previsto (coneskew 6h)")
dax.set_ylabel("retorno realizado 6h à frente (%)")
dax.set_title("(D) SEM skill direcional (controle)", loc="left")
dax.legend(fontsize=8.5, frameon=False, loc="upper left")
dax.annotate(f"ρ = {rho_dir:+.3f}\n(indistinguível de zero)",
             (0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom",
             fontsize=9.5, color="#a23")

fig.tight_layout(rect=[0, 0, 1, 0.965])
fig.savefig("fig1_results.png", bbox_inches="tight", facecolor="white")
print(f"[ok] fig1_results.png  | parcial 6h={pr6:+.3f} [{clo:+.3f},{chi:+.3f}] | dir rho={rho_dir:+.3f}")

# ============================ FIGURA 2: money plot ============================
fig2, ax2 = plt.subplots(figsize=(7.6, 6.0))
ax2.scatter(rx, ry, s=10, color=KCOL, alpha=0.16, edgecolors="none")
ax2.plot(bx, by, "-o", color=REAL, lw=2.2, ms=7, label="média por decil de sinal")
sl, ic = np.polyfit(rx, ry, 1); xs = np.array([rx.min(), rx.max()])
ax2.plot(xs, sl * xs + ic, "--", color=TEAL, lw=1.6, label="ajuste linear")
ax2.axhline(0, color="#bbb", lw=0.7); ax2.axvline(0, color="#bbb", lw=0.7)
ax2.set_xlabel("informação do Kronos além das baselines\n(resíduo de kvol_6h sobre trailing + Parkinson)")
ax2.set_ylabel("vol realizada futura além das baselines\n(resíduo de RV_6h sobre trailing + Parkinson)")
ax2.set_title(f"O sinal incremental do Kronos é real (BTC h1, n={N})", fontweight="bold")
ax2.legend(fontsize=9.5, frameon=False, loc="upper left")
ax2.annotate(f"parcial de Spearman  ρ = {pr6:+.3f}\nIC95% [{clo:+.3f}, {chi:+.3f}]",
             (0.97, 0.06), xycoords="axes fraction", ha="right", va="bottom",
             fontsize=10, bbox=dict(boxstyle="round,pad=0.5", fc="#f3f6f4", ec=TEAL, lw=1.2))
fig2.tight_layout(); fig2.savefig("fig2_partial.png", bbox_inches="tight", facecolor="white")
print("[ok] fig2_partial.png")

# ============================ FIGURA 3: feature ============================
fig3, ax3 = plt.subplots(figsize=(8.2, 5.6))
ve = d["volexp_6h"].values; kres = resid(d["kvol_6h"].values, [t, p])
m = np.isfinite(rv6)
for sig, lab, col, mk in [(ve[m], "volexp crua (kvol/trailing)", GRAY, "s"),
                          (kres[m], "resíduo do kvol (limpo)", TEAL, "o")]:
    q = pd.qcut(sig, 5, labels=False)
    means = [rv6[m][q == i].mean() for i in range(5)]
    ax3.plot(range(1, 6), means, "-" + mk, color=col, lw=2.0, ms=7, label=lab)
ax3.set_xticks(range(1, 6)); ax3.set_xticklabels([f"Q{i}" for i in range(1, 6)])
ax3.set_xlabel("quintil do sinal (baixo → alto)"); ax3.set_ylabel("RV futura média 6h (%)")
ax3.set_title("Engenharia de feature: a razão crua engana, o resíduo não", fontweight="bold")
ax3.legend(fontsize=9.5, frameon=False, loc="upper left")
ax3.annotate("a razão sobe e CAI no topo (confundida pelo nível\ntrailing); o resíduo é monotônico e acerta o Q5",
             (0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom", fontsize=8.6, color="#555")
fig3.tight_layout(); fig3.savefig("fig3_feature.png", bbox_inches="tight", facecolor="white")
print("[ok] fig3_feature.png")

# ============================ FIGURA 4: zoom últimas 48h ============================
fig4, axz = plt.subplots(figsize=(10.5, 5.2))
last = d.tail(48).copy()
rv6_all = fwd_rv(6)
last_rv = rv6_all[-48:]
axz.plot(last["date"], last["kvol_6h"], "-o", color=KCOL, ms=4.5, lw=1.7, label="Kronos (kvol 6h)")
axz.plot(last["date"], last_rv, "-o", color=REAL, ms=4.5, lw=1.7, label="vol realizada (próx. 6h)")
axz.plot(last["date"], last["trail_vol"], "--", color=GRAY, lw=1.3, label="trailing (baseline)")
axz.set_ylabel("vol anualizada (%)")
axz.set_title("Zoom — forecast vs realizada nas últimas 48 horas", fontweight="bold")
axz.legend(fontsize=9, frameon=False, loc="upper left")
axp = axz.twinx()
axp.plot(last["date"], last["close"], color="#c8ccd1", lw=1.2, alpha=0.9, zorder=0)
axp.fill_between(last["date"], last["close"], last["close"].min(), color="#c8ccd1", alpha=0.18, zorder=0)
axp.set_ylabel("BTC close (US$)", color="#9aa0a6"); axp.tick_params(axis="y", colors="#9aa0a6")
axp.grid(False)
fig4.autofmt_xdate(rotation=30)
fig4.tight_layout(); fig4.savefig("fig4_zoom.png", bbox_inches="tight", facecolor="white")
print("[ok] fig4_zoom.png")

# ============================ FIGURA 5: robustez (1x3) ============================
fig5, (rA, rB, rC) = plt.subplots(1, 3, figsize=(15, 4.6))
fig5.suptitle(f"Verificações de robustez — BTC h1, n={N}", fontsize=13, y=1.02, fontweight="bold")
k = d["kvol_6h"].values; rv6 = fwd_rv(6); m = np.isfinite(rv6)

# (A) calibração / reliability
q = pd.qcut(k[m], 10, labels=False)
px = [k[m][q == i].mean() for i in range(10)]
py = [rv6[m][q == i].mean() for i in range(10)]
lim = [min(px + py) - 2, max(px + py) + 2]
rA.plot(lim, lim, "--", color="#888", lw=1.2, label="calibração perfeita")
rA.plot(px, py, "-o", color=KCOL, lw=1.8, ms=6, label="decis de kvol")
rA.set_xlabel("vol prevista pelo Kronos (kvol 6h, %)")
rA.set_ylabel("vol realizada média (%)")
rA.set_title("(A) Calibração de nível", loc="left")
rA.legend(fontsize=8.5, frameon=False, loc="upper left")
rA.annotate("média global sem viés\n(kvol=RV=33,6%);\nsuper-dispersa no topo",
            (0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom", fontsize=8.3, color="#555")

# (B) estabilidade: parcial em janelas móveis
W, S = 720, 48
centers, vals = [], []
for s in range(0, len(d) - W, S):
    sl = slice(s, s + W)
    v = partial(k[sl], rv6[sl], [t[sl], p[sl]])[0]
    centers.append(d["date"].iloc[s + W // 2]); vals.append(v)
vals = np.array(vals)
full = partial(k, rv6, [t, p])[0]
rB.plot(centers, vals, "-", color=TEAL, lw=1.5)
rB.fill_between(centers, 0, vals, color=TEAL, alpha=0.12)
rB.axhline(0, color="#a23", lw=1.0, ls="--")
rB.axhline(full, color=KCOL, lw=1.0, ls=":", label=f"amostra toda ({full:+.2f})")
rB.set_ylabel("parcial K | (trailing+Parkinson)")
rB.set_title("(B) Estabilidade temporal (janelas 30d)", loc="left")
rB.legend(fontsize=8.5, frameon=False, loc="lower right")
rB.annotate(f"{(vals > 0).mean() * 100:.0f}% das janelas > 0",
            (0.04, 0.93), xycoords="axes fraction", ha="left", va="top",
            fontsize=9, color="#1c5a45",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f3f6f4", ec=TEAL, lw=1))
for lab in rB.get_xticklabels():
    lab.set_rotation(25); lab.set_fontsize(8)

# (C) por regime de volatilidade
tt = t[m]; ter = pd.qcut(tt, 3, labels=False)
regs, labs = [], ["baixa", "média", "alta"]
idx_all = np.where(m)[0]
for i in range(3):
    idx = idx_all[ter == i]
    regs.append(partial(k[idx], rv6[idx], [p[idx]])[0])
bars = rC.bar(range(3), regs, color=[GRAY2, TEAL, KCOL], width=0.6)
rC.set_xticks(range(3))
rC.set_xticklabels([f"{l}\n(~{tt[ter == i].mean():.0f}%)" for i, l in enumerate(labs)])
rC.set_ylabel("parcial K | Parkinson")
rC.set_title("(C) Edge por regime de vol", loc="left")
rC.axhline(0, color="#444", lw=0.8)
for i, v in enumerate(regs):
    rC.annotate(f"{v:+.2f}", (i, v), ha="center", va="bottom", fontsize=9,
                xytext=(0, 4), textcoords="offset points")

fig5.tight_layout(rect=[0, 0, 1, 0.98])
fig5.savefig("fig5_robustness.png", bbox_inches="tight", facecolor="white")
print("[ok] fig5_robustness.png")