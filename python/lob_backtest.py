"""
lob_backtest.py
---------------
Replay a historical OHLCV CSV through the VWAP-bid / profit-ask strategy
and compute the same risk metrics as the C++ Monte Carlo engine.

Expected CSV columns (case-insensitive):
    date, open, high, low, close, volume

Usage
-----
python python/lob_backtest.py --csv data/sample_prices.csv
python python/lob_backtest.py --csv data/sample_prices.csv --vwap 0.97 --profit 0.06
python python/lob_backtest.py --generate               # creates a synthetic CSV first
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    HAS_FULL = True
except ImportError:
    HAS_FULL = False
    print("[warn] numpy/pandas/matplotlib missing – running in minimal mode.")


# ------------------------------------------------------------------ #
#  Data types                                                          #
# ------------------------------------------------------------------ #

@dataclass
class Bar:
    date:   str
    open:   float
    high:   float
    low:    float
    close:  float
    volume: float


@dataclass
class Trade:
    date_enter:  str
    date_exit:   str
    entry_price: float
    exit_price:  float
    pnl:         float
    pnl_pct:     float
    bars_held:   int


@dataclass
class BacktestResult:
    trades:       List[Trade]
    equity_curve: List[float]
    dates:        List[str]
    total_pnl:    float
    n_trades:     int
    win_rate:     float
    mean_pnl:     float
    std_pnl:      float
    sharpe:       float
    max_drawdown: float
    var_5pct:     float
    cvar_5pct:    float


# ------------------------------------------------------------------ #
#  CSV loader                                                          #
# ------------------------------------------------------------------ #

def load_csv(path: str) -> List[Bar]:
    bars = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lrow = {k.strip().lower(): v.strip() for k, v in row.items()}
            bars.append(Bar(
                date   = lrow.get("date", ""),
                open   = float(lrow.get("open",   lrow.get("o", 0))),
                high   = float(lrow.get("high",   lrow.get("h", 0))),
                low    = float(lrow.get("low",    lrow.get("l", 0))),
                close  = float(lrow.get("close",  lrow.get("c", 0))),
                volume = float(lrow.get("volume", lrow.get("v", 1))),
            ))
    return bars


def generate_synthetic_csv(path: str, n_bars: int = 500,
                             mu: float = 0.10, sigma: float = 0.20,
                             seed: int = 42) -> None:
    random.seed(seed)
    S, dt = 100.0, 1 / 252
    sqdt  = math.sqrt(dt)
    drift = (mu - 0.5 * sigma ** 2) * dt

    def _randn() -> float:
        u = v = 0.0
        while u == 0: u = random.random()
        while v == 0: v = random.random()
        return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "open", "high", "low", "close", "volume"])
        for i in range(n_bars):
            o  = S
            S *= math.exp(drift + sigma * sqdt * _randn())
            hi = max(o, S) * (1 + abs(_randn()) * 0.002)
            lo = min(o, S) * (1 - abs(_randn()) * 0.002)
            vol = max(1, int(100_000 + _randn() * 20_000))
            date = f"2022-{(i//21)+1:02d}-{(i%21)+1:02d}"
            w.writerow([date, f"{o:.4f}", f"{hi:.4f}",
                        f"{lo:.4f}", f"{S:.4f}", vol])
    print(f"[info] Synthetic CSV written to {path}  ({n_bars} bars)")


# ------------------------------------------------------------------ #
#  Strategy engine                                                     #
# ------------------------------------------------------------------ #

def run_backtest(bars: List[Bar],
                 vwap_bid_pct: float = 0.98,
                 profit_ask_pct: float = 0.05) -> BacktestResult:
    pv_sum = bars[0].close * bars[0].volume
    vol_sum = bars[0].volume

    trades:       List[Trade] = []
    equity_curve: List[float] = [0.0]
    dates:        List[str]   = [bars[0].date]

    position       = False
    entry_price    = 0.0
    entry_date     = ""
    entry_bar      = 0
    cumulative_pnl = 0.0

    for i, bar in enumerate(bars):
        # Rolling VWAP using close × volume
        pv_sum  += bar.close * bar.volume
        vol_sum += bar.volume
        vwap     = pv_sum / vol_sum
        bid_trig = vwap * vwap_bid_pct

        if not position and bar.low <= bid_trig:
            # Entry: buy at bid trigger price (assume filled at low ≥ bid_trig)
            entry_price = max(bar.low, bid_trig)
            entry_date  = bar.date
            entry_bar   = i
            position    = True

        elif position:
            ask_trig = entry_price * (1.0 + profit_ask_pct)
            if bar.high >= ask_trig:
                exit_price = ask_trig
                pnl        = exit_price - entry_price
                pnl_pct    = pnl / entry_price
                cumulative_pnl += pnl
                trades.append(Trade(
                    date_enter  = entry_date,
                    date_exit   = bar.date,
                    entry_price = entry_price,
                    exit_price  = exit_price,
                    pnl         = pnl,
                    pnl_pct     = pnl_pct,
                    bars_held   = i - entry_bar,
                ))
                position = False

        equity_curve.append(cumulative_pnl)
        dates.append(bar.date)

    # Close open position at last close
    if position:
        exit_price = bars[-1].close
        pnl        = exit_price - entry_price
        cumulative_pnl += pnl
        trades.append(Trade(
            date_enter  = entry_date,
            date_exit   = bars[-1].date,
            entry_price = entry_price,
            exit_price  = exit_price,
            pnl         = pnl,
            pnl_pct     = pnl / entry_price,
            bars_held   = len(bars) - 1 - entry_bar,
        ))
        equity_curve[-1] = cumulative_pnl

    # ---- Risk metrics ----
    pnls = [t.pnl for t in trades]
    n    = len(pnls)

    if n == 0:
        return BacktestResult([], equity_curve, dates, 0, 0,
                               0, 0, 0, 0, 0, 0, 0)

    mean_pnl = sum(pnls) / n
    var_acc  = sum((p - mean_pnl) ** 2 for p in pnls) / n
    std_pnl  = math.sqrt(var_acc) if var_acc > 0 else 0.0
    sharpe   = (mean_pnl / std_pnl * math.sqrt(252)) if std_pnl > 0 else 0.0
    win_rate = sum(1 for p in pnls if p > 0) / n

    # Max drawdown on equity curve
    peak   = equity_curve[0]
    max_dd = 0.0
    for v in equity_curve:
        if v > peak:
            peak = v
        dd = (peak - v) / (abs(peak) + 1e-9)
        if dd > max_dd:
            max_dd = dd

    sorted_pnls = sorted(pnls)
    var_idx  = max(1, int(0.05 * n))
    var_5    = sorted_pnls[var_idx - 1]
    cvar_5   = sum(sorted_pnls[:var_idx]) / var_idx

    return BacktestResult(
        trades       = trades,
        equity_curve = equity_curve,
        dates        = dates,
        total_pnl    = cumulative_pnl,
        n_trades     = n,
        win_rate     = win_rate,
        mean_pnl     = mean_pnl,
        std_pnl      = std_pnl,
        sharpe       = sharpe,
        max_drawdown = max_dd,
        var_5pct     = var_5,
        cvar_5pct    = cvar_5,
    )


# ------------------------------------------------------------------ #
#  Reporting                                                           #
# ------------------------------------------------------------------ #

def print_report(res: BacktestResult) -> None:
    sep = "=" * 50
    print(f"\n{sep}")
    print("  Backtest Report")
    print(sep)
    print(f"  Trades        : {res.n_trades}")
    print(f"  Total P&L     : {res.total_pnl:.4f}")
    print(f"  Mean P&L      : {res.mean_pnl:.4f}")
    print(f"  Std P&L       : {res.std_pnl:.4f}")
    print(f"  5%% VaR        : {res.var_5pct:.4f}")
    print(f"  5%% CVaR       : {res.cvar_5pct:.4f}")
    print(f"  Win rate      : {res.win_rate*100:.1f}%%")
    print(f"  Sharpe (ann.) : {res.sharpe:.3f}")
    print(f"  Max drawdown  : {res.max_drawdown*100:.2f}%%")
    print(sep)


def plot_backtest(res: BacktestResult, bars: List[Bar],
                  save_path: Optional[str] = None) -> None:
    if not HAS_FULL:
        return

    fig, axes = plt.subplots(3, 1, figsize=(14, 11))
    fig.suptitle("LOB Strategy Backtest  |  VWAP 98% bids  +5% profit asks",
                 fontsize=13, fontweight="bold")

    # --- Price + trade signals ---
    closes = [b.close for b in bars]
    ax0    = axes[0]
    ax0.plot(closes, color="#185fa5", linewidth=1.2, label="Close price")
    for t in res.trades:
        en_i = next((i for i, b in enumerate(bars) if b.date == t.date_enter), None)
        ex_i = next((i for i, b in enumerate(bars) if b.date == t.date_exit),  None)
        if en_i is not None:
            ax0.axvline(en_i, color="#1a7a4a", alpha=0.4, linewidth=0.8)
        if ex_i is not None:
            ax0.axvline(ex_i, color="#c0392b", alpha=0.4, linewidth=0.8)
    ax0.set_title("Price series  (green=buy trigger, red=sell trigger)", fontsize=10)
    ax0.set_ylabel("Price")
    ax0.grid(alpha=0.2)

    # --- Equity curve ---
    ax1 = axes[1]
    eq  = res.equity_curve
    col = ["#1a7a4a" if v >= 0 else "#c0392b" for v in eq]
    ax1.fill_between(range(len(eq)), eq,
                     color="#185fa5", alpha=0.25)
    ax1.plot(eq, color="#185fa5", linewidth=1.5)
    ax1.axhline(0, color="#888", linewidth=0.8, linestyle="--")
    ax1.set_title("Equity curve (cumulative P&L)", fontsize=10)
    ax1.set_ylabel("Cumulative P&L")
    ax1.grid(alpha=0.2)

    # --- Per-trade P&L ---
    ax2    = axes[2]
    pnls   = [t.pnl for t in res.trades]
    colors = ["#1a7a4a" if p >= 0 else "#c0392b" for p in pnls]
    ax2.bar(range(len(pnls)), pnls, color=colors, alpha=0.8)
    ax2.axhline(0, color="#888", linewidth=0.8, linestyle="--")
    ax2.set_title("Per-trade P&L", fontsize=10)
    ax2.set_ylabel("P&L")
    ax2.set_xlabel("Trade #")
    ax2.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[info] Chart saved to {save_path}")
    else:
        plt.show()


# ------------------------------------------------------------------ #
#  CLI                                                                 #
# ------------------------------------------------------------------ #

def main() -> None:
    parser = argparse.ArgumentParser(description="LOB strategy backtest on OHLCV CSV")
    parser.add_argument("--csv",      default="data/sample_prices.csv")
    parser.add_argument("--vwap",     type=float, default=0.98)
    parser.add_argument("--profit",   type=float, default=0.05)
    parser.add_argument("--generate", action="store_true",
                        help="Generate a synthetic CSV before running")
    parser.add_argument("--save",     default=None,
                        help="Save chart to this file path")
    args = parser.parse_args()

    csv_path = args.csv
    if args.generate or not Path(csv_path).exists():
        generate_synthetic_csv(csv_path)

    bars = load_csv(csv_path)
    print(f"[info] Loaded {len(bars)} bars from {csv_path}")

    result = run_backtest(bars, args.vwap, args.profit)
    print_report(result)
    plot_backtest(result, bars, save_path=args.save)


if __name__ == "__main__":
    main()
