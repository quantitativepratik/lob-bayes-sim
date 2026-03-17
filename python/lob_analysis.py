"""
lob_analysis.py
---------------
Python analysis and visualisation layer for the LOB Bayesian Simulator.

Reads JSON output produced by lob_sim (see --json flag) and generates:
  - GBM path fan with mean ± 1σ / 2σ bands
  - P&L histogram with VaR / CVaR overlays
  - MCMC trace plots and posterior KDEs
  - Joint (μ, σ) posterior scatter + contour
  - Multi-regime risk heatmap
  - Quantile-sliced P&L surface

Usage
-----
# After building and running the C++ binary:
./build/lob_sim --json > results.json
python python/lob_analysis.py results.json

# Or run the pure-Python simulation directly (slower, for prototyping):
python python/lob_analysis.py --simulate
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

# Optional heavy deps – degrade gracefully
try:
    import numpy as np
    HAS_NP = True
except ImportError:
    HAS_NP = False

try:
    import matplotlib
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import LinearSegmentedColormap
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    from scipy import stats as sp_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ------------------------------------------------------------------ #
#  Pure-Python simulation (fallback / prototyping)                    #
# ------------------------------------------------------------------ #

@dataclass
class GBMParams:
    mu: float    = 0.10
    sigma: float = 0.20
    S0: float    = 100.0
    dt: float    = 1 / 252
    steps: int   = 252


@dataclass
class StrategyParams:
    vwap_bid_pct:   float = 0.98
    profit_ask_pct: float = 0.05


@dataclass
class PathResult:
    prices:     List[float]
    pnl:        float
    max_dd:     float
    profitable: bool


@dataclass
class MCResult:
    n_paths:     int
    mean_pnl:    float
    std_pnl:     float
    var_5pct:    float
    cvar_5pct:   float
    win_rate:    float
    sharpe:      float
    avg_max_dd:  float
    sorted_pnls: List[float]


def _randn() -> float:
    """Box-Muller normal sample."""
    u, v = 0.0, 0.0
    while u == 0:
        u = random.random()
    while v == 0:
        v = random.random()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


def run_path(g: GBMParams, s: StrategyParams, seed: Optional[int] = None) -> PathResult:
    if seed is not None:
        random.seed(seed)
    sqdt  = math.sqrt(g.dt)
    drift = (g.mu - 0.5 * g.sigma ** 2) * g.dt

    S       = g.S0
    peak    = S
    min_S   = S
    pnl     = 0.0
    bought  = False
    entry   = 0.0
    prices  = [S]
    vwap_s  = S
    vwap_n  = 1

    for _ in range(g.steps):
        S *= math.exp(drift + g.sigma * sqdt * _randn())
        prices.append(S)
        vwap_s += S
        vwap_n += 1
        vwap_price = (vwap_s / vwap_n) * s.vwap_bid_pct

        if S > peak:
            peak = S
        if S < min_S:
            min_S = S

        if not bought and S <= vwap_price:
            pnl  -= S
            entry = S
            bought = True

        if bought and S >= entry * (1.0 + s.profit_ask_pct):
            pnl   += S
            bought = False

    if bought:
        pnl += S

    max_dd = (peak - min_S) / peak if peak > 0 else 0.0
    return PathResult(prices=prices, pnl=pnl,
                      max_dd=max_dd, profitable=pnl > 0)


def run_monte_carlo(n_paths: int, gbm: GBMParams,
                    strat: StrategyParams) -> MCResult:
    pnls, dds = [], []
    for i in range(n_paths):
        r = run_path(gbm, strat)
        pnls.append(r.pnl)
        dds.append(r.max_dd)

    sorted_pnls = sorted(pnls)
    mean_pnl    = sum(pnls) / n_paths
    var_acc     = sum((v - mean_pnl) ** 2 for v in pnls) / n_paths
    std_pnl     = math.sqrt(var_acc)
    sharpe      = (mean_pnl / std_pnl * math.sqrt(252)) if std_pnl > 0 else 0.0
    win_rate    = sum(1 for p in pnls if p > 0) / n_paths
    avg_max_dd  = sum(dds) / n_paths

    var_idx  = int(0.05 * n_paths)
    var_5    = sorted_pnls[var_idx]
    cvar_5   = sum(sorted_pnls[:var_idx]) / var_idx if var_idx > 0 else sorted_pnls[0]

    return MCResult(
        n_paths=n_paths, mean_pnl=mean_pnl, std_pnl=std_pnl,
        var_5pct=var_5, cvar_5pct=cvar_5,
        win_rate=win_rate, sharpe=sharpe,
        avg_max_dd=avg_max_dd, sorted_pnls=sorted_pnls,
    )


# ------------------------------------------------------------------ #
#  MCMC sampler                                                        #
# ------------------------------------------------------------------ #

def log_likelihood(log_returns: List[float], mu: float,
                   sigma: float, dt: float = 1 / 252) -> float:
    if sigma <= 0:
        return -math.inf
    mean_r  = (mu - 0.5 * sigma ** 2) * dt
    var_r   = sigma ** 2 * dt
    inv2v   = 1 / (2 * var_r)
    log_den = 0.5 * math.log(2 * math.pi * var_r)
    return sum(-log_den - (r - mean_r) ** 2 * inv2v for r in log_returns)


def log_prior(mu: float, sigma: float) -> float:
    if sigma <= 0:
        return -math.inf
    lp_mu  = -0.5 * mu ** 2 / (0.3 ** 2) - math.log(0.3)
    log_s  = math.log(sigma)
    lp_sig = (-0.5 * (log_s - math.log(0.2)) ** 2 / (0.5 ** 2)
              - math.log(0.5) - log_s)
    return lp_mu + lp_sig


def run_mcmc(prices: List[float], n_iter: int = 11_000,
             burn_in: int = 1_000, seed: int = 42) -> dict:
    random.seed(seed)
    log_returns = [math.log(prices[i] / prices[i - 1])
                   for i in range(1, len(prices))]
    dt = 1 / 252

    mean_r = sum(log_returns) / len(log_returns)
    var_r  = sum((r - mean_r) ** 2 for r in log_returns) / len(log_returns)
    cur_mu  = mean_r / dt + 0.5 * var_r / dt
    cur_sig = math.sqrt(max(var_r / dt, 1e-6))

    cur_lp = log_likelihood(log_returns, cur_mu, cur_sig, dt) + \
             log_prior(cur_mu, cur_sig)

    mu_chain, sig_chain = [], []
    accepted = 0

    for i in range(n_iter):
        prop_mu  = cur_mu  + 0.015 * _randn()
        prop_sig = cur_sig * math.exp(0.05 * _randn())
        prop_lp  = (log_likelihood(log_returns, prop_mu, prop_sig, dt) +
                    log_prior(prop_mu, prop_sig))

        if math.log(max(random.random(), 1e-300)) < prop_lp - cur_lp:
            cur_mu, cur_sig, cur_lp = prop_mu, prop_sig, prop_lp
            accepted += 1

        if i >= burn_in:
            mu_chain.append(cur_mu)
            sig_chain.append(cur_sig)

    return dict(mu_chain=mu_chain, sig_chain=sig_chain,
                acceptance_rate=accepted / n_iter,
                n_samples=len(mu_chain))


# ------------------------------------------------------------------ #
#  Plotting                                                            #
# ------------------------------------------------------------------ #

REGIMES = [
    dict(name="Low vol",   mu=0.12,  sigma=0.10),
    dict(name="Bull",      mu=0.25,  sigma=0.18),
    dict(name="Base",      mu=0.10,  sigma=0.20),
    dict(name="High vol",  mu=0.05,  sigma=0.35),
    dict(name="Bear",      mu=-0.15, sigma=0.30),
    dict(name="Crash",     mu=-0.40, sigma=0.60),
    dict(name="Recovery",  mu=0.20,  sigma=0.22),
]

_BLUE  = "#185fa5"
_GREEN = "#1a7a4a"
_RED   = "#c0392b"
_AMBER = "#ba7517"
_GRAY  = "#888780"


def _percentile(arr: list, p: float) -> float:
    idx = max(0, min(len(arr) - 1, int(p / 100 * len(arr))))
    return sorted(arr)[idx]


def plot_gbm_paths(ax: "plt.Axes", sample_paths: List[List[float]],
                   gbm: GBMParams) -> None:
    if not HAS_NP:
        return

    arr = np.array(sample_paths)          # (paths, steps+1)
    t   = np.arange(arr.shape[1])
    mn  = arr.mean(axis=0)
    sd  = arr.std(axis=0)

    for path in arr[:25]:
        ax.plot(t, path, color=_BLUE, alpha=0.08, linewidth=0.6)

    ax.fill_between(t, mn - 2 * sd, mn + 2 * sd,
                    color=_BLUE, alpha=0.08, label="±2σ band")
    ax.fill_between(t, mn - sd, mn + sd,
                    color=_BLUE, alpha=0.18, label="±1σ band")
    ax.plot(t, mn, color=_BLUE, linewidth=2.0, label="Mean path")

    ax.set_xlabel("Step", fontsize=10)
    ax.set_ylabel("Price", fontsize=10)
    ax.set_title(f"GBM paths  μ={gbm.mu}  σ={gbm.sigma}", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)


def plot_pnl_hist(ax: "plt.Axes", mc: MCResult) -> None:
    if not HAS_NP:
        return

    pnls = np.array(mc.sorted_pnls)
    n, bins, patches = ax.hist(pnls, bins=80, edgecolor="none", alpha=0.85)

    # Colour by region
    for patch, left in zip(patches, bins[:-1]):
        if left < mc.cvar_5pct:
            patch.set_facecolor(_RED)
        elif left < mc.var_5pct:
            patch.set_facecolor(_AMBER)
        elif left < 0:
            patch.set_facecolor(_GRAY)
        else:
            patch.set_facecolor(_GREEN)

    ax.axvline(mc.var_5pct,  color=_RED,   linewidth=1.8, linestyle="--",
               label=f"5% VaR={mc.var_5pct:.2f}")
    ax.axvline(mc.cvar_5pct, color="#8b0000", linewidth=1.8, linestyle=":",
               label=f"5% CVaR={mc.cvar_5pct:.2f}")
    ax.axvline(mc.mean_pnl,  color=_BLUE, linewidth=1.8,
               label=f"Mean={mc.mean_pnl:.2f}")

    ax.set_xlabel("P&L", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("P&L distribution", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)


def plot_mcmc_trace(ax: "plt.Axes", chain: List[float],
                    param: str, true_val: Optional[float] = None) -> None:
    ax.plot(chain, color=_BLUE, linewidth=0.6, alpha=0.8)
    if true_val is not None:
        ax.axhline(true_val, color=_RED, linewidth=1.5,
                   linestyle="--", label=f"True {param}={true_val:.2f}")
    ax.set_xlabel("Iteration", fontsize=10)
    ax.set_ylabel(param, fontsize=10)
    ax.set_title(f"MCMC trace — {param}", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)


def plot_posterior_kde(ax: "plt.Axes", chain: List[float],
                       param: str, true_val: Optional[float] = None) -> None:
    if not HAS_NP:
        return

    arr = np.array(chain)
    lo, hi = arr.min(), arr.max()
    x = np.linspace(lo - (hi - lo) * 0.1, hi + (hi - lo) * 0.1, 500)

    if HAS_SCIPY:
        kde = sp_stats.gaussian_kde(arr)
        y   = kde(x)
    else:
        # Histogram as fallback
        counts, edges = np.histogram(arr, bins=60, density=True)
        x = 0.5 * (edges[:-1] + edges[1:])
        y = counts

    ax.fill_between(x, y, alpha=0.3, color=_BLUE)
    ax.plot(x, y, color=_BLUE, linewidth=1.8)

    mean_v   = float(arr.mean())
    ci_lo    = float(np.percentile(arr, 2.5))
    ci_hi    = float(np.percentile(arr, 97.5))

    ax.axvline(mean_v, color=_BLUE,  linewidth=1.8, linestyle="-",
               label=f"Mean={mean_v:.3f}")
    ax.axvline(ci_lo,  color=_GRAY,  linewidth=1.2, linestyle="--",
               label=f"95% CI [{ci_lo:.3f}, {ci_hi:.3f}]")
    ax.axvline(ci_hi,  color=_GRAY,  linewidth=1.2, linestyle="--")

    if true_val is not None:
        ax.axvline(true_val, color=_RED, linewidth=1.8, linestyle=":",
                   label=f"True={true_val:.3f}")

    ax.set_xlabel(param, fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title(f"Posterior — {param}", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)


def plot_joint_posterior(ax: "plt.Axes",
                         mu_chain: List[float],
                         sig_chain: List[float],
                         true_mu: float, true_sigma: float) -> None:
    if not HAS_NP:
        return

    thin = max(1, len(mu_chain) // 2000)
    mu_s  = np.array(mu_chain[::thin])
    sig_s = np.array(sig_chain[::thin])

    ax.scatter(mu_s, sig_s, alpha=0.15, s=4, color=_BLUE)
    ax.scatter([true_mu], [true_sigma], color=_RED, s=80, zorder=5,
               marker="*", label=f"True (μ={true_mu}, σ={true_sigma})")

    if HAS_SCIPY and len(mu_s) > 10:
        try:
            xmin, xmax = mu_s.min(),  mu_s.max()
            ymin, ymax = sig_s.min(), sig_s.max()
            xx, yy = np.mgrid[xmin:xmax:60j, ymin:ymax:60j]
            kde    = sp_stats.gaussian_kde(np.vstack([mu_s, sig_s]))
            zz     = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(60, 60)
            ax.contour(xx, yy, zz, levels=5, colors=_BLUE, alpha=0.5,
                       linewidths=0.8)
        except Exception:
            pass

    ax.set_xlabel("μ (drift)", fontsize=10)
    ax.set_ylabel("σ (volatility)", fontsize=10)
    ax.set_title("Joint posterior  (μ, σ)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)


def plot_regime_risk(ax_pnl: "plt.Axes", ax_risk: "plt.Axes",
                     regime_results: List[dict]) -> None:
    if not HAS_NP:
        return

    names  = [r["name"] for r in regime_results]
    means  = [r["mean_pnl"]  for r in regime_results]
    stds   = [r["std_pnl"]   for r in regime_results]
    vars_  = [r["var_5pct"]  for r in regime_results]
    cvars  = [r["cvar_5pct"] for r in regime_results]

    x      = np.arange(len(names))
    colors = [_GREEN if m >= 0 else _RED for m in means]

    bars = ax_pnl.bar(x, means, yerr=stds, color=colors, alpha=0.8,
                      error_kw=dict(ecolor=_GRAY, capsize=4), width=0.6)
    ax_pnl.axhline(0, color=_GRAY, linewidth=0.8, linestyle="--")
    ax_pnl.set_xticks(x)
    ax_pnl.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax_pnl.set_ylabel("Mean P&L ± 1σ", fontsize=10)
    ax_pnl.set_title("P&L by regime", fontsize=11)
    ax_pnl.grid(axis="y", alpha=0.2)

    w = 0.35
    ax_risk.bar(x - w / 2, vars_,  width=w, color=_RED,   alpha=0.75,
                label="5% VaR")
    ax_risk.bar(x + w / 2, cvars,  width=w, color="#8b0000", alpha=0.6,
                label="5% CVaR")
    ax_risk.axhline(0, color=_GRAY, linewidth=0.8, linestyle="--")
    ax_risk.set_xticks(x)
    ax_risk.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax_risk.set_ylabel("Loss", fontsize=10)
    ax_risk.set_title("VaR / CVaR by regime", fontsize=11)
    ax_risk.legend(fontsize=9)
    ax_risk.grid(axis="y", alpha=0.2)


def plot_quantile_surface(ax: "plt.Axes",
                          regime_results: List[dict]) -> None:
    if not HAS_NP:
        return

    quantiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    qlabels   = ["1%", "5%", "10%", "25%", "50%", "75%", "90%", "95%", "99%"]
    palette   = [_BLUE, _GREEN, _AMBER, _RED, "#534ab7",
                 "#0f6e56", "#8b0000"]

    for i, reg in enumerate(regime_results):
        pnls = sorted(reg.get("sorted_pnls", []))
        if not pnls:
            continue
        qs = [pnls[max(0, min(len(pnls) - 1, int(q * len(pnls))))]
              for q in quantiles]
        ax.plot(qlabels, qs, marker="o", markersize=4, linewidth=1.8,
                color=palette[i % len(palette)],
                label=reg["name"], alpha=0.85)

    ax.axhline(0, color=_GRAY, linewidth=0.8, linestyle="--")
    ax.set_xlabel("Quantile", fontsize=10)
    ax.set_ylabel("P&L", fontsize=10)
    ax.set_title("Quantile-sliced P&L surface — all regimes", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)


def build_full_report(mc: MCResult,
                      sample_paths: List[List[float]],
                      gbm: GBMParams,
                      mcmc: dict,
                      regime_results: List[dict],
                      true_mu: float = 0.10,
                      true_sigma: float = 0.20,
                      save_path: Optional[str] = None) -> None:
    if not HAS_MPL:
        print("[warn] matplotlib not installed — skipping plots.")
        return

    fig = plt.figure(figsize=(20, 24))
    fig.suptitle(
        "LOB Simulator + Bayesian Monte Carlo  |  μ=0.1  σ=0.2  |  "
        "VWAP 98% bids  +5% profit asks",
        fontsize=14, fontweight="bold", y=0.995
    )

    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)

    ax_gbm  = fig.add_subplot(gs[0, :2])
    ax_pnl  = fig.add_subplot(gs[0,  2])
    ax_tr1  = fig.add_subplot(gs[1,  0])
    ax_tr2  = fig.add_subplot(gs[1,  1])
    ax_jnt  = fig.add_subplot(gs[1,  2])
    ax_kd1  = fig.add_subplot(gs[2,  0])
    ax_kd2  = fig.add_subplot(gs[2,  1])
    ax_qs   = fig.add_subplot(gs[2,  2])
    ax_rp   = fig.add_subplot(gs[3,  0])
    ax_rv   = fig.add_subplot(gs[3,  1])
    ax_tbl  = fig.add_subplot(gs[3,  2])

    # Row 0
    plot_gbm_paths(ax_gbm, sample_paths, gbm)
    plot_pnl_hist(ax_pnl, mc)

    # Row 1 – MCMC traces
    plot_mcmc_trace(ax_tr1, mcmc["mu_chain"],  "μ",  true_mu)
    plot_mcmc_trace(ax_tr2, mcmc["sig_chain"], "σ",  true_sigma)
    plot_joint_posterior(ax_jnt, mcmc["mu_chain"], mcmc["sig_chain"],
                         true_mu, true_sigma)

    # Row 2 – posteriors + quantile surface
    plot_posterior_kde(ax_kd1, mcmc["mu_chain"],  "μ",  true_mu)
    plot_posterior_kde(ax_kd2, mcmc["sig_chain"], "σ",  true_sigma)
    plot_quantile_surface(ax_qs, regime_results)

    # Row 3 – regime risk
    plot_regime_risk(ax_rp, ax_rv, regime_results)

    # Summary table
    ax_tbl.axis("off")
    rows = [
        ["Paths",        f"{mc.n_paths:,}"],
        ["Mean P&L",     f"{mc.mean_pnl:.4f}"],
        ["Std P&L",      f"{mc.std_pnl:.4f}"],
        ["5% VaR",       f"{mc.var_5pct:.4f}"],
        ["5% CVaR",      f"{mc.cvar_5pct:.4f}"],
        ["Win rate",     f"{mc.win_rate*100:.1f}%"],
        ["Sharpe",       f"{mc.sharpe:.3f}"],
        ["Avg MaxDD",    f"{mc.avg_max_dd*100:.1f}%"],
        ["MCMC iters",   f"{len(mcmc['mu_chain']) + 1000:,}"],
        ["Accept rate",  f"{mcmc['acceptance_rate']*100:.1f}%"],
    ]
    tbl = ax_tbl.table(cellText=rows,
                       colLabels=["Metric", "Value"],
                       loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)
    ax_tbl.set_title("Summary statistics", fontsize=11, pad=12)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[info] Saved report to {save_path}")
    else:
        plt.show()


# ------------------------------------------------------------------ #
#  CLI                                                                 #
# ------------------------------------------------------------------ #

def _simulate_all(n_paths: int = 5000, n_steps: int = 252,
                  n_sample_paths: int = 100) -> tuple:
    gbm   = GBMParams(mu=0.10, sigma=0.20, steps=n_steps)
    strat = StrategyParams(vwap_bid_pct=0.98, profit_ask_pct=0.05)

    print(f"[sim] Running {n_paths:,} Monte Carlo paths …")
    mc = run_monte_carlo(n_paths, gbm, strat)

    print(f"[sim] Generating {n_sample_paths} sample paths …")
    sample_paths = [run_path(gbm, strat).prices
                    for _ in range(n_sample_paths)]

    print("[sim] Running MCMC (11K iterations) …")
    ref_path = run_path(GBMParams(steps=500), strat).prices
    mcmc = run_mcmc(ref_path, n_iter=11_000, burn_in=1_000)

    print("[sim] Stress-testing across regimes …")
    regime_results = []
    for reg in REGIMES:
        reg_gbm = GBMParams(mu=reg["mu"], sigma=reg["sigma"], steps=n_steps)
        reg_mc  = run_monte_carlo(max(500, n_paths // 10), reg_gbm, strat)
        regime_results.append({
            "name":        reg["name"],
            "mean_pnl":    reg_mc.mean_pnl,
            "std_pnl":     reg_mc.std_pnl,
            "var_5pct":    reg_mc.var_5pct,
            "cvar_5pct":   reg_mc.cvar_5pct,
            "sorted_pnls": reg_mc.sorted_pnls,
        })

    return gbm, strat, mc, sample_paths, mcmc, regime_results


def main() -> None:
    parser = argparse.ArgumentParser(description="LOB Bayes Sim — Python analysis layer")
    parser.add_argument("json_file", nargs="?",
                        help="JSON results file from lob_sim --json")
    parser.add_argument("--simulate", action="store_true",
                        help="Run Python-native simulation instead of loading JSON")
    parser.add_argument("--paths",  type=int, default=5000)
    parser.add_argument("--steps",  type=int, default=252)
    parser.add_argument("--save",   type=str, default=None,
                        help="Save figure to this path instead of showing it")
    args = parser.parse_args()

    if args.json_file and not args.simulate:
        data = json.loads(Path(args.json_file).read_text())
        gbm           = GBMParams(**data.get("gbm_params", {}))
        mc_data       = data["mc_result"]
        mc = MCResult(**mc_data)
        sample_paths  = data["sample_paths"]
        mcmc          = data["mcmc"]
        regime_results = data["regime_results"]
    else:
        gbm, _, mc, sample_paths, mcmc, regime_results = \
            _simulate_all(n_paths=args.paths, n_steps=args.steps)

    print(f"\n{'='*50}")
    print("Monte Carlo Summary")
    print(f"{'='*50}")
    print(f"  Paths       : {mc.n_paths:,}")
    print(f"  Mean P&L    : {mc.mean_pnl:.4f}")
    print(f"  5%% VaR      : {mc.var_5pct:.4f}")
    print(f"  5%% CVaR     : {mc.cvar_5pct:.4f}")
    print(f"  Win rate    : {mc.win_rate*100:.1f}%%")
    print(f"  Sharpe      : {mc.sharpe:.3f}")
    print(f"\nMCMC Summary")
    print(f"{'='*50}")
    print(f"  Samples     : {mcmc['n_samples']:,}")
    print(f"  Accept rate : {mcmc['acceptance_rate']*100:.1f}%%")
    if mcmc["mu_chain"]:
        mu_arr  = mcmc["mu_chain"]
        sig_arr = mcmc["sig_chain"]
        print(f"  μ mean      : {sum(mu_arr)/len(mu_arr):.4f}")
        print(f"  σ mean      : {sum(sig_arr)/len(sig_arr):.4f}")

    build_full_report(
        mc=mc,
        sample_paths=sample_paths,
        gbm=gbm,
        mcmc=mcmc,
        regime_results=regime_results,
        true_mu=0.10,
        true_sigma=0.20,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
