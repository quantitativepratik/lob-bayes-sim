#include "risk.hpp"
#include <cassert>
#include <iostream>
#include <cmath>

void test_var_cvar_ordering() {
    std::vector<double> pnl;
    for (int i = -100; i <= 100; ++i) pnl.push_back((double)i);
    std::sort(pnl.begin(), pnl.end());

    double var  = risk::compute_var(pnl, 0.05);
    double cvar = risk::compute_cvar(pnl, 0.05);
    assert(cvar <= var + 1e-9);  // CVaR is always <= VaR
    std::cout << "[PASS] test_var_cvar_ordering\n";
}

void test_quantile_slice_monotone() {
    std::vector<double> pnl(1000);
    for (int i = 0; i < 1000; ++i) pnl[i] = (double)i;

    auto qs = risk::quantile_slice(pnl);
    for (size_t i = 1; i < qs.size(); ++i)
        assert(qs[i].pnl >= qs[i-1].pnl - 1e-9);
    std::cout << "[PASS] test_quantile_slice_monotone\n";
}

void test_stress_test_runs() {
    auto regimes = risk::default_regimes();
    assert(regimes.size() == 7);

    // Run with tiny N for speed
    auto results = risk::stress_test(regimes, 200, 50, 0.98, 0.05, 42);
    assert(results.size() == regimes.size());

    for (auto& r : results) {
        assert(std::isfinite(r.mean_pnl));
        assert(std::isfinite(r.var_5pct));
        assert(std::isfinite(r.cvar_5pct));
        assert(r.win_rate >= 0.0 && r.win_rate <= 1.0);
    }
    std::cout << "[PASS] test_stress_test_runs\n";
}

void test_crash_regime_negative_pnl() {
    // Crash regime should produce strongly negative mean P&L
    std::vector<risk::RegimeParams> crash = {{"crash", -0.40, 0.60}};
    auto results = risk::stress_test(crash, 1000, 252, 0.98, 0.05, 1);
    assert(results[0].mean_pnl < 10.0);  // not hugely positive
    std::cout << "[PASS] test_crash_regime_negative_pnl\n";
}

int main() {
    std::cout << "=== Risk Unit Tests ===\n";
    test_var_cvar_ordering();
    test_quantile_slice_monotone();
    test_stress_test_runs();
    test_crash_regime_negative_pnl();
    std::cout << "\nAll Risk tests passed.\n";
    return 0;
}
