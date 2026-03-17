#include "simulator.hpp"
#include <cassert>
#include <iostream>
#include <cmath>
#include <numeric>

void test_gbm_path_length() {
    sim::Simulator s(42);
    sim::GBMParams g; g.steps = 252;
    auto r = s.run_path(g, {});
    assert(r.prices.size() == 253);  // S0 + 252 steps
    std::cout << "[PASS] test_gbm_path_length\n";
}

void test_gbm_positive_prices() {
    sim::Simulator s(42);
    sim::GBMParams g; g.steps = 1000; g.sigma = 0.5;
    for (int i = 0; i < 100; ++i) {
        auto r = s.run_path(g, {});
        for (double p : r.prices) assert(p > 0.0);
    }
    std::cout << "[PASS] test_gbm_positive_prices\n";
}

void test_mc_statistics_consistent() {
    sim::Simulator s(1);
    sim::GBMParams g; g.mu = 0.0; g.sigma = 0.20; g.steps = 252;
    sim::StrategyParams st; st.vwap_bid_pct = 0.98; st.profit_ask_pct = 0.05;

    auto mc = s.run_monte_carlo(5000, g, st);
    assert(mc.n_paths == 5000);
    assert(mc.sorted_pnls.size() == 5000);
    // Sorted check
    for (size_t i = 1; i < mc.sorted_pnls.size(); ++i)
        assert(mc.sorted_pnls[i] >= mc.sorted_pnls[i-1]);
    // VaR <= CVaR (both negative-ish in loss region)
    assert(mc.cvar_5pct <= mc.var_5pct + 1e-9);
    std::cout << "[PASS] test_mc_statistics_consistent\n";
}

void test_poisson_flow_ordering() {
    sim::Simulator s(7);
    sim::PoissonFlowParams p; p.sim_seconds = 10;
    auto events = s.generate_flow(100.0, p);
    assert(!events.empty());
    for (size_t i = 1; i < events.size(); ++i)
        assert(events[i].time >= events[i-1].time);
    std::cout << "[PASS] test_poisson_flow_ordering\n";
}

void test_win_rate_positive_drift() {
    sim::Simulator s(42);
    sim::GBMParams g; g.mu = 0.30; g.sigma = 0.10; g.steps = 252;
    sim::StrategyParams st; st.vwap_bid_pct = 0.98; st.profit_ask_pct = 0.02;
    auto mc = s.run_monte_carlo(2000, g, st);
    // With high positive drift, most paths should be profitable
    assert(mc.win_rate > 0.4);
    std::cout << "[PASS] test_win_rate_positive_drift\n";
}

int main() {
    std::cout << "=== Simulator Unit Tests ===\n";
    test_gbm_path_length();
    test_gbm_positive_prices();
    test_mc_statistics_consistent();
    test_poisson_flow_ordering();
    test_win_rate_positive_drift();
    std::cout << "\nAll Simulator tests passed.\n";
    return 0;
}
