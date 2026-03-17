#include "risk.hpp"
#include "simulator.hpp"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <iostream>
#include <iomanip>

namespace risk {

double compute_var(const std::vector<double>& sorted_pnl, double level) {
    if (sorted_pnl.empty()) return 0.0;
    size_t idx = static_cast<size_t>(level * sorted_pnl.size());
    return sorted_pnl[std::min(idx, sorted_pnl.size() - 1)];
}

double compute_cvar(const std::vector<double>& sorted_pnl, double level) {
    if (sorted_pnl.empty()) return 0.0;
    size_t idx = static_cast<size_t>(level * sorted_pnl.size());
    if (idx == 0) return sorted_pnl[0];
    return std::accumulate(sorted_pnl.begin(),
                            sorted_pnl.begin() + idx, 0.0) / idx;
}

std::vector<QuantileSlice> quantile_slice(
        const std::vector<double>& sorted_pnl,
        const std::vector<double>& quantiles) {
    std::vector<QuantileSlice> out;
    out.reserve(quantiles.size());
    for (double q : quantiles) {
        size_t idx = static_cast<size_t>(q * sorted_pnl.size());
        idx = std::min(idx, sorted_pnl.size() - 1);
        out.push_back({q, sorted_pnl[idx]});
    }
    return out;
}

std::vector<RegimeParams> default_regimes() {
    return {
        {"low_vol",  0.12, 0.10},
        {"bull",     0.25, 0.18},
        {"base",     0.10, 0.20},
        {"high_vol", 0.05, 0.35},
        {"bear",    -0.15, 0.30},
        {"crash",   -0.40, 0.60},
        {"recovery", 0.20, 0.22},
    };
}

std::vector<RiskMetrics> stress_test(
        const std::vector<RegimeParams>& regimes,
        int n_paths, int n_steps,
        double vwap_pct, double profit_ask_pct,
        uint64_t seed) {

    sim::Simulator simulator(seed);
    sim::StrategyParams strat{vwap_pct, profit_ask_pct};

    std::vector<RiskMetrics> results;
    results.reserve(regimes.size());

    for (const auto& reg : regimes) {
        sim::GBMParams gbm;
        gbm.mu    = reg.mu;
        gbm.sigma = reg.sigma;
        gbm.steps = n_steps;

        auto mc = simulator.run_monte_carlo(n_paths, gbm, strat);

        RiskMetrics rm;
        rm.regime    = reg.name;
        rm.mean_pnl  = mc.mean_pnl;
        rm.std_pnl   = mc.std_pnl;
        rm.var_5pct  = mc.var_5pct;
        rm.cvar_5pct = mc.cvar_5pct;
        rm.win_rate  = mc.win_rate;
        rm.sharpe    = mc.sharpe;
        rm.avg_max_dd = mc.avg_max_dd;
        results.push_back(rm);
    }

    return results;
}

void print_risk_report(const std::vector<RiskMetrics>& metrics) {
    using std::setw; using std::left; using std::right; using std::fixed;
    int w = 12;
    std::cout << std::string(90, '-') << "\n";
    std::cout << left  << setw(14) << "Regime"
              << right << setw(w)  << "Mean P&L"
              << setw(w)           << "Std P&L"
              << setw(w)           << "5% VaR"
              << setw(w)           << "5% CVaR"
              << setw(w)           << "Win Rate"
              << setw(w)           << "Sharpe"
              << setw(w)           << "Avg MaxDD"
              << "\n";
    std::cout << std::string(90, '-') << "\n";

    for (const auto& m : metrics) {
        std::cout << fixed << std::setprecision(4)
                  << left  << setw(14) << m.regime
                  << right << setw(w)  << m.mean_pnl
                  << setw(w)           << m.std_pnl
                  << setw(w)           << m.var_5pct
                  << setw(w)           << m.cvar_5pct
                  << setw(w)           << m.win_rate
                  << setw(w)           << m.sharpe
                  << setw(w)           << m.avg_max_dd
                  << "\n";
    }
    std::cout << std::string(90, '-') << "\n";
}

} // namespace risk
