#pragma once
#include <vector>
#include <string>
#include <map>

namespace risk {

struct RegimeParams {
    std::string name;
    double mu;
    double sigma;
};

struct RiskMetrics {
    std::string regime;
    double mean_pnl;
    double std_pnl;
    double var_5pct;
    double cvar_5pct;
    double win_rate;
    double sharpe;
    double avg_max_dd;
};

struct QuantileSlice {
    double quantile;       // e.g. 0.05, 0.10, ..., 0.95
    double pnl;            // P&L at this quantile
};

// Compute VaR and CVaR from a sorted P&L vector
double compute_var(const std::vector<double>& sorted_pnl, double level = 0.05);
double compute_cvar(const std::vector<double>& sorted_pnl, double level = 0.05);

// Quantile-slice a P&L distribution at given percentile points
std::vector<QuantileSlice> quantile_slice(
        const std::vector<double>& sorted_pnl,
        const std::vector<double>& quantiles = {
            0.01,0.05,0.10,0.25,0.50,0.75,0.90,0.95,0.99});

// Run risk across multiple stochastic regimes
std::vector<RiskMetrics> stress_test(
        const std::vector<RegimeParams>& regimes,
        int n_paths,
        int n_steps,
        double vwap_pct,
        double profit_ask_pct,
        uint64_t seed = 42);

// Print a formatted risk report to stdout
void print_risk_report(const std::vector<RiskMetrics>& metrics);

// Predefined regime set matching the paper
std::vector<RegimeParams> default_regimes();

} // namespace risk
