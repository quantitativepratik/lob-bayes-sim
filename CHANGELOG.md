# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### Added
- Python analysis layer (`python/lob_analysis.py`) with full matplotlib report
- Python backtesting harness on OHLCV CSV (`python/lob_backtest.py`)
- Benchmark suite (`benchmarks/bench_main.cpp`) covering LOB, MC, MCMC, risk
- Parameter-sweep example (`examples/example_param_sweep.cpp`)
- Custom EMA strategy example (`examples/example_custom_strategy.cpp`)
- GitHub Actions CI for Ubuntu + macOS (Release + Debug)

---

## [1.0.0] — 2025-01-01

### Added
- `LimitOrderBook` — O(log n) price-level order book with FIFO time priority
- Poisson order-flow generator with configurable λ and liquidity shock probability
- `Simulator` — GBM path engine with multi-threaded Monte Carlo (std::thread)
- VWAP-bid (98%) + profit-taking ask (+5%) strategy
- Quantile-sliced P&L sorting for VaR / CVaR extraction
- Metropolis-Hastings MCMC sampler for joint (μ, σ) posterior estimation
- Geyer-sequence ESS estimator and acceptance-rate diagnostics
- Multi-regime stress test across 7 GBM parameter sets
- Unit tests for all four modules (22 tests total)
- CMake build system with optional test / benchmark / example targets
- MIT License
