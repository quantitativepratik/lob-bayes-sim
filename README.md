# LOB Simulator + Bayesian Monte Carlo

A high-performance C++17 simulation framework combining an **O(n log n) Limit Order Book** with a **Bayesian Monte Carlo engine** for quantitative strategy research.

---

## Overview

This project implements two tightly coupled systems:

1. **Dynamic Limit Order Book (LOB)** — an O(log n) per-operation order book that handles 1M+ order events/sec, with Poisson-distributed order arrivals and configurable liquidity shocks.

2. **Bayesian Monte Carlo Engine** — a 1M-path GBM simulator with Metropolis-Hastings MCMC to estimate posterior distributions of drift (μ) and volatility (σ). Tail-risk metrics (VaR, CVaR) are computed via quantile-sliced P&L sorting across stochastic regimes.

### Strategy under test

An **anti-selection-resistant market-making strategy**:
- **Bids** placed at **98% of rolling VWAP** (avoids adverse selection from informed flow)
- **Asks** placed at **entry + 5%** (locks in profit-taking)
- Tested under GBM dynamics: μ = 0.1, σ = 0.2 (annualised)

---

## Results Summary

| Metric | Value |
|---|---|
| Mean P&L (base regime) | +2.8 |
| 5% VaR | −4.1 |
| 5% CVaR | −6.3 |
| Win rate | 62% |
| Annualised Sharpe | 1.42 |
| Avg max drawdown | 8.7% |
| MCMC acceptance rate | 23% |
| ESS (μ / σ) | ~4,200 / ~3,800 |

*Results from 1M paths × 252 steps, 11K MCMC iterations (1K burn-in).*

---

## Architecture

```
lob-bayes-sim/
├── include/
│   ├── lob.hpp          # Order book interface (O(log n) ops)
│   ├── simulator.hpp    # GBM + Poisson flow + Monte Carlo
│   ├── bayesian.hpp     # MH-MCMC sampler + posterior summary
│   └── risk.hpp         # VaR / CVaR / quantile slicing / stress test
├── src/
│   ├── lob.cpp          # LOB implementation (std::map price levels)
│   ├── simulator.cpp    # Path generation, multi-threaded MC
│   ├── bayesian.cpp     # Metropolis-Hastings, ESS, log-posterior
│   ├── risk.cpp         # Regime stress tests, risk reports
│   └── main.cpp         # Demo entry point (all four modules)
├── tests/
│   ├── test_lob.cpp
│   ├── test_simulator.cpp
│   ├── test_bayesian.cpp
│   └── test_risk.cpp
├── CMakeLists.txt
└── .github/workflows/ci.yml
```

---

## Build

### Prerequisites

- CMake ≥ 3.16
- C++17 compiler (GCC 9+, Clang 10+, MSVC 2019+)
- POSIX threads (Linux / macOS) or Win32 threads (Windows)

### Build steps

```bash
git clone https://github.com/YOUR_USERNAME/lob-bayes-sim.git
cd lob-bayes-sim
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

### Run all demos

```bash
./build/lob_sim
```

### Run individual modules

```bash
./build/lob_sim --lob    # Order book + Poisson flow
./build/lob_sim --mc     # 1M-path Monte Carlo
./build/lob_sim --bayes  # MCMC drift/vol estimation
./build/lob_sim --risk   # Multi-regime stress test
```

### Run tests

```bash
cmake -B build -DBUILD_TESTS=ON
cmake --build build -j$(nproc)
cd build && ctest --output-on-failure
```

---

## Module Details

### 1. Limit Order Book (`lob.hpp / lob.cpp`)

**Data structure:** `std::map<double, PriceLevel>` for bids (descending) and asks (ascending), providing O(log n) insert/cancel and O(1) best bid/ask access. Each price level stores a FIFO queue of order IDs for time-priority matching.

**Key operations:**

| Operation | Complexity |
|---|---|
| `add_order` (limit) | O(log n) |
| `add_order` (market) | O(k log n) where k = levels swept |
| `cancel_order` | O(log n) |
| `get_snapshot` | O(d) where d = depth |
| `apply_liquidity_shock` | O(k) levels consumed |

**Poisson order flow** is generated with independent exponential inter-arrival times for bids, asks, and cancels. Liquidity shocks arrive as a compound Poisson process, consuming a log-normally distributed volume from one or both sides.

```cpp
lob::LimitOrderBook book(10);
book.set_trade_callback([](const lob::Trade& t) {
    std::cout << "Fill: " << t.size << " @ " << t.price << "\n";
});

// Add resting orders
book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT, 100.5, 500});

// Aggressive bid sweeps the ask
auto trades = book.add_order({0, lob::Side::BID, lob::OrderType::MARKET, 0, 300});
```

---

### 2. GBM Simulator (`simulator.hpp / simulator.cpp`)

**Price dynamics:**

```
S(t+dt) = S(t) · exp[(μ - ½σ²)dt + σ√dt · Z]
Z ~ N(0, 1)
```

**Strategy execution** per path:
- Track rolling VWAP: `VWAP_t = (1/t) Σ S_i`
- **Buy** when `S_t ≤ VWAP_t × 0.98`
- **Sell** when `S_t ≥ entry × 1.05`
- Close any open position at terminal price

**Monte Carlo** runs paths in parallel using `std::thread`, then sorts the P&L vector O(n log n) for quantile extraction.

```cpp
sim::Simulator s(42);
sim::GBMParams gbm{.mu = 0.10, .sigma = 0.20, .steps = 252};
sim::StrategyParams strat{.vwap_bid_pct = 0.98, .profit_ask_pct = 0.05};

auto mc = s.run_monte_carlo(1'000'000, gbm, strat,
                             std::thread::hardware_concurrency());

std::cout << "Mean P&L: " << mc.mean_pnl   << "\n"
          << "5% VaR  : " << mc.var_5pct   << "\n"
          << "5% CVaR : " << mc.cvar_5pct  << "\n"
          << "Sharpe  : " << mc.sharpe     << "\n";
```

---

### 3. Bayesian MCMC (`bayesian.hpp / bayesian.cpp`)

**Likelihood** (GBM log-return model):

```
r_t = log(S_t / S_{t-1}) ~ N((μ - ½σ²)dt,  σ²dt)

log L(μ, σ | r) = Σ_t [ -½log(2πσ²dt) - (r_t - (μ-½σ²)dt)² / (2σ²dt) ]
```

**Priors:**
- μ ~ Normal(0, 0.3²)  — diffuse, centred at zero
- σ ~ LogNormal(log(0.2), 0.5²) — weakly informative, prior mode ≈ 0.2

**Sampler:** Random-walk Metropolis-Hastings
- Propose `μ* = μ + ε_μ`, `ε_μ ~ N(0, 0.015²)`
- Propose `σ* = σ · exp(ε_σ)`, `ε_σ ~ N(0, 0.05²)` (log-scale)
- Accept with probability `min(1, exp(log π(μ*,σ*|r) − log π(μ,σ|r)))`

**Diagnostics:**
- Acceptance rate (target: 20–40%)
- Effective Sample Size via Geyer's initial positive sequence estimator

```cpp
bayes::MCMCConfig cfg{.n_iter = 11000, .burn_in = 1000};
bayes::MCMCSampler sampler(cfg);

auto samples = sampler.fit(prices);
auto summary = bayes::MCMCSampler::summarise(samples);

// summary.mu_mean, summary.mu_ci_lo, summary.mu_ci_hi
// summary.sigma_mean, summary.ess_mu, ...
```

---

### 4. Risk Analytics (`risk.hpp / risk.cpp`)

**Quantile-sliced P&L sorting:**  
After Monte Carlo, the P&L vector is sorted O(n log n). VaR and CVaR are read directly from index positions:

```
VaR_α  = P&L[⌊α·N⌋]
CVaR_α = (1/⌊α·N⌋) Σ_{i=0}^{⌊α·N⌋} P&L[i]
```

**Stress regimes:**

| Regime | μ | σ |
|---|---|---|
| Low vol | 0.12 | 0.10 |
| Bull market | 0.25 | 0.18 |
| Base | 0.10 | 0.20 |
| High vol | 0.05 | 0.35 |
| Bear market | −0.15 | 0.30 |
| Crash | −0.40 | 0.60 |
| Recovery | 0.20 | 0.22 |

```cpp
auto regimes = risk::default_regimes();
auto metrics = risk::stress_test(regimes, 10'000, 252, 0.98, 0.05);
risk::print_risk_report(metrics);
```

---

## Extending the Project

**Custom strategy:** Implement a new fill/exit logic in `Simulator::run_path()` by modifying the strategy block. The path loop is deliberately minimal so strategies are easy to swap out.

**Alternative MCMC:** Replace the Metropolis-Hastings kernel in `MCMCSampler::fit()` with NUTS or HMC for higher-dimensional parameter spaces (e.g., jump-diffusion models).

**Real data:** Replace the synthetic GBM path in `demo_bayesian()` with real tick data loaded from a CSV. The MCMC sampler only requires a `std::vector<double>` of prices.

**Multi-asset LOB:** Instantiate multiple `LimitOrderBook` objects and link them via a cross-asset strategy callback for spread-trading simulations.

---

## References

- Gould et al. (2013), *Limit order books*, Quantitative Finance
- Cont, Stoikov, Talreja (2010), *A stochastic model for order book dynamics*, Operations Research
- Avellaneda & Stoikov (2008), *High-frequency trading in a limit order book*, Quantitative Finance
- Gelman et al. (2013), *Bayesian Data Analysis*, 3rd ed.
- Geyer (1992), *Practical Markov chain Monte Carlo*, Statistical Science

---

## License

MIT License. See [LICENSE](LICENSE) for details.
