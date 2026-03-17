# Mathematical Foundations

This document contains the full derivations underlying each module.

---

## 1. Geometric Brownian Motion

The asset price follows the SDE:

```
dS = μ S dt + σ S dW_t
```

where `W_t` is a standard Brownian motion. By Itô's lemma, the exact discrete solution is:

```
S(t + Δt) = S(t) · exp[(μ − ½σ²)Δt + σ√Δt · Z]
Z ~ N(0, 1)
```

With Δt = 1/252 (daily), μ and σ are annualised.

**Log-return distribution:**

```
r_t = log(S_t / S_{t-1}) ~ N((μ − ½σ²)Δt,  σ²Δt)
```

---

## 2. Strategy P&L

Let `VWAP_t = (1/t) Σ_{i=1}^{t} S_i` be the rolling volume-weighted average price (uniform weights for simplicity).

**Entry rule:** Buy one unit when `S_t ≤ α · VWAP_t` where `α = 0.98`.

**Exit rule:** Sell when `S_t ≥ entry × (1 + β)` where `β = 0.05`.

**Terminal close:** If still long at `t = T`, close at `S_T`.

**P&L per path:**

```
PnL = Σ_{exits} (exit_price − entry_price) + [open position at T] × (S_T − last_entry)
```

The 98% VWAP entry provides anti-selection resistance by ensuring the bid is placed below the fair market price, reducing the probability of trading against informed order flow.

---

## 3. Risk Metrics

Given `N` sorted P&L observations `p_{(1)} ≤ p_{(2)} ≤ … ≤ p_{(N)}`:

**Value at Risk (α = 5%):**
```
VaR_α = p_{(⌊αN⌋)}
```

**Conditional Value at Risk (Expected Shortfall):**
```
CVaR_α = (1 / ⌊αN⌋) · Σ_{i=1}^{⌊αN⌋} p_{(i)}
```

CVaR is a coherent risk measure satisfying sub-additivity; VaR is not. This implementation uses quantile-sliced sorting (O(n log n)) to compute both in a single pass.

**Sharpe Ratio (annualised):**
```
SR = (E[PnL] / σ[PnL]) · √252
```

**Maximum Drawdown:**
```
MDD = max_{t ∈ [0,T]} { (peak_t − S_t) / peak_t }
where peak_t = max_{s ≤ t} S_s
```

---

## 4. Bayesian Inference

### 4.1 Likelihood

From the log-return distribution:

```
log L(μ, σ | r_1, …, r_n) =
  − n/2 · log(2π σ²Δt)
  − 1/(2σ²Δt) · Σ_t (r_t − (μ − ½σ²)Δt)²
```

### 4.2 Prior distributions

```
μ ~ Normal(0, 0.3²)           — diffuse prior centred at zero drift
σ ~ LogNormal(log(0.2), 0.5²) — prior mode ≈ 0.2, fat-tailed to the right
```

The log-normal prior on σ automatically enforces σ > 0 without truncation.

### 4.3 Posterior

By Bayes' theorem:

```
π(μ, σ | r) ∝ L(μ, σ | r) · π(μ) · π(σ)
```

There is no closed-form normalising constant for this posterior, so we use MCMC.

### 4.4 Metropolis-Hastings Algorithm

Random-walk proposals on a log scale for σ:

```
μ*  = μ + ε_μ,    ε_μ  ~ N(0, δ_μ²)      δ_μ  = 0.015
σ*  = σ · exp(ε_σ), ε_σ  ~ N(0, δ_σ²)    δ_σ  = 0.05
```

Acceptance probability:

```
α(μ*, σ* | μ, σ) = min(1, exp[log π(μ*, σ* | r) − log π(μ, σ | r)])
```

The log-scale proposal for σ preserves positivity and gives symmetric acceptance probabilities under the log-normal prior.

**Tuning:** Step sizes δ_μ, δ_σ are chosen to achieve acceptance rates in [0.20, 0.40], the Goldilocks zone for random-walk MH in 2D.

### 4.5 Effective Sample Size

The Geyer initial positive sequence estimator:

```
ESS = n / (1 + 2 Σ_{k=1}^{K} ρ_k)
```

where ρ_k is the lag-k autocorrelation and K is the first lag where ρ_k < 0.05. This gives a conservative but reliable estimate of the number of effectively independent samples.

---

## 5. Limit Order Book Complexity

The LOB uses two `std::map` containers (one ascending for asks, one descending for bids):

| Operation | Complexity |
|---|---|
| Best bid / best ask | O(1) amortised |
| Insert limit order | O(log P) where P = distinct price levels |
| Cancel order | O(log P) |
| Market order sweep (k levels) | O(k log P) |
| Snapshot (d levels) | O(d) |

Under Poisson order flow with arrival rate λ and cancel rate μ_c, the steady-state number of active price levels is O(λ / μ_c). In the benchmark configuration (λ=15, μ_c=5), this gives ~3× cancels-to-inserts ratio, keeping the book compact.

---

## 6. Poisson Order Flow

Inter-arrival times for each order type are modelled as independent exponential random variables:

```
τ_bid    ~ Exp(λ_bid)
τ_ask    ~ Exp(λ_ask)
τ_cancel ~ Exp(λ_cancel)
```

The next event type is the one with the smallest inter-arrival time drawn simultaneously. Liquidity shocks arrive as a compound Poisson process:

```
N_shock(t) ~ Poisson(λ_shock · t)
shock_size  ~ LogNormal(log(μ_shock), 0.5²)
```

Shocks consume depth from one or both sides of the book, modelling sudden institutional order flow or news-driven liquidity withdrawal.
