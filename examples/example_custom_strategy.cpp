#include "lob.hpp"
#include "simulator.hpp"
#include <iostream>
#include <iomanip>
#include <vector>
#include <numeric>
#include <cmath>

/**
 * example_custom_strategy.cpp
 * ---------------------------
 * Shows how to wire a custom strategy into the LOB and simulator.
 *
 * Strategy: Momentum mean-reversion
 *   - Short-term EMA (fast) vs long-term EMA (slow)
 *   - Buy when fast EMA crosses above slow EMA + price below VWAP
 *   - Sell when fast crosses below slow OR profit target reached
 *
 * Build: included via CMakeLists.txt as target `example_strategy`
 * Run  : ./build/example_strategy
 */

struct EMAStrategy {
    int    fast_period  = 10;
    int    slow_period  = 30;
    double profit_tgt   = 0.04;
    double stop_loss    = 0.03;

    struct State {
        double ema_fast = 0, ema_slow = 0;
        bool   bought   = false;
        double entry    = 0;
        double vwap_sum = 0;
        double vwap_vol = 0;
        int    bars     = 0;
    };

    static double ema_alpha(int period) { return 2.0 / (period + 1); }

    // Returns P&L for a single price series
    double run(const std::vector<double>& prices) const {
        State st;
        double pnl = 0;
        double af  = ema_alpha(fast_period);
        double as_ = ema_alpha(slow_period);

        for (double S : prices) {
            st.vwap_sum += S;
            st.vwap_vol += 1;
            double vwap = st.vwap_sum / st.vwap_vol;

            // EMA updates
            if (st.bars == 0) { st.ema_fast = st.ema_slow = S; }
            else {
                st.ema_fast = af * S + (1 - af) * st.ema_fast;
                st.ema_slow = as_ * S + (1 - as_) * st.ema_slow;
            }
            ++st.bars;

            if (!st.bought && st.bars > slow_period) {
                // Buy on fast-above-slow with price below VWAP
                if (st.ema_fast > st.ema_slow && S < vwap) {
                    pnl      -= S;
                    st.entry  = S;
                    st.bought = true;
                }
            } else if (st.bought) {
                bool take_profit = S >= st.entry * (1 + profit_tgt);
                bool stop        = S <= st.entry * (1 - stop_loss);
                bool cross_down  = st.ema_fast < st.ema_slow;
                if (take_profit || stop || cross_down) {
                    pnl      += S;
                    st.bought = false;
                }
            }
        }
        if (st.bought) pnl += prices.back();
        return pnl;
    }
};

int main() {
    const int N_PATHS = 10000;
    sim::Simulator s(42);
    sim::GBMParams gbm; gbm.mu=0.10; gbm.sigma=0.20; gbm.steps=252;

    EMAStrategy strat;

    std::vector<double> pnls;
    pnls.reserve(N_PATHS);

    for (int n = 0; n < N_PATHS; ++n) {
        auto path = s.run_path(gbm, {}).prices;
        pnls.push_back(strat.run(path));
    }

    std::sort(pnls.begin(), pnls.end());
    double mean = std::accumulate(pnls.begin(), pnls.end(), 0.0) / N_PATHS;
    double var  = 0;
    for (double p : pnls) var += (p - mean) * (p - mean);
    double std_pnl = std::sqrt(var / N_PATHS);

    int var_idx  = (int)(0.05 * N_PATHS);
    double var5  = pnls[var_idx];
    double cvar5 = std::accumulate(pnls.begin(), pnls.begin() + var_idx, 0.0) / var_idx;
    double win   = (double)std::count_if(pnls.begin(), pnls.end(),
                                          [](double v){ return v > 0; }) / N_PATHS;
    double sharpe = (std_pnl > 0) ? mean / std_pnl * std::sqrt(252) : 0;

    std::cout << "\nEMA Momentum-Reversion Strategy\n";
    std::cout << "================================\n";
    std::cout << "Fast EMA   : " << strat.fast_period  << "\n";
    std::cout << "Slow EMA   : " << strat.slow_period  << "\n";
    std::cout << "Profit tgt : +" << strat.profit_tgt * 100 << "%\n";
    std::cout << "Stop loss  : -" << strat.stop_loss  * 100 << "%\n\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Mean P&L   : " << mean    << "\n";
    std::cout << "Std P&L    : " << std_pnl << "\n";
    std::cout << "5% VaR     : " << var5    << "\n";
    std::cout << "5% CVaR    : " << cvar5   << "\n";
    std::cout << "Win rate   : " << win * 100 << "%\n";
    std::cout << "Sharpe     : " << sharpe  << "\n\n";

    return 0;
}
