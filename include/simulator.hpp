#pragma once
#include <vector>
#include <random>
#include <functional>
#include <cstdint>

namespace sim {

// ---------------------------------------------------------------
// GBM parameters
// ---------------------------------------------------------------
struct GBMParams {
    double mu    = 0.10;   // annualised drift
    double sigma = 0.20;   // annualised volatility
    double S0    = 100.0;  // initial price
    double dt    = 1.0/252.0;
    int    steps = 252;
};

// ---------------------------------------------------------------
// Strategy parameters
// ---------------------------------------------------------------
struct StrategyParams {
    double vwap_bid_pct  = 0.98;  // bid at 98% of VWAP
    double profit_ask_pct = 0.05; // sell when price rises 5% above entry
};

// ---------------------------------------------------------------
// Poisson order-flow parameters
// ---------------------------------------------------------------
struct PoissonFlowParams {
    double lambda_bid   = 15.0;  // average bid arrivals per second
    double lambda_ask   = 15.0;  // average ask arrivals per second
    double lambda_cancel = 5.0;  // average cancel arrivals per second
    double shock_prob   = 0.05;  // probability of a liquidity shock per second
    double shock_size   = 500.0; // mean shock size (shares)
    int    sim_seconds  = 60;
};

// ---------------------------------------------------------------
// Result from a single GBM path + strategy execution
// ---------------------------------------------------------------
struct PathResult {
    std::vector<double> prices;   // full price path
    double              pnl;      // realised P&L
    double              max_dd;   // maximum drawdown (fractional)
    bool                profitable;
};

// ---------------------------------------------------------------
// Aggregate Monte Carlo results
// ---------------------------------------------------------------
struct MCResult {
    uint64_t           n_paths;
    double             mean_pnl;
    double             std_pnl;
    double             var_5pct;      // 5th percentile P&L
    double             cvar_5pct;     // expected loss in worst 5%
    double             win_rate;
    double             sharpe;        // annualised
    double             avg_max_dd;
    std::vector<double> sorted_pnls;  // for downstream quantile slicing
};

// ---------------------------------------------------------------
// Simulator class
// ---------------------------------------------------------------
class Simulator {
public:
    explicit Simulator(uint64_t seed = 42);

    // Single GBM path + strategy
    PathResult run_path(const GBMParams& gbm,
                        const StrategyParams& strat) const;

    // Monte Carlo over N paths (multi-threaded friendly)
    MCResult run_monte_carlo(int n_paths,
                             const GBMParams& gbm,
                             const StrategyParams& strat,
                             int n_threads = 1) const;

    // Poisson order-flow event stream
    struct FlowEvent {
        double   time;
        char     side;    // 'B', 'A', 'C' (cancel), 'S' (shock)
        double   price;
        int64_t  size;
    };
    std::vector<FlowEvent> generate_flow(double mid_price,
                                         const PoissonFlowParams& p) const;

    void set_seed(uint64_t seed);

private:
    mutable std::mt19937_64 rng_;

    double randn() const;
    double rand_exp(double lambda) const;
};

} // namespace sim
