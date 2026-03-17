#include "simulator.hpp"
#include "risk.hpp"
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>

/**
 * example_param_sweep.cpp
 * -----------------------
 * Sweeps the strategy across a (mu, sigma) grid and prints a P&L / Sharpe
 * heatmap to stdout. Demonstrates how to use the library programmatically.
 *
 * Build: included via CMakeLists.txt as target `example_sweep`
 * Run  : ./build/example_sweep
 */

int main() {
    const std::vector<double> mus    = {-0.20, -0.10, 0.00, 0.10, 0.20, 0.30};
    const std::vector<double> sigmas = {0.05, 0.10, 0.20, 0.30, 0.40, 0.50};

    const int    N_PATHS   = 5000;
    const int    N_STEPS   = 252;
    const double VWAP_PCT  = 0.98;
    const double PROFIT_PCT = 0.05;

    sim::Simulator s(42);
    sim::StrategyParams strat{VWAP_PCT, PROFIT_PCT};

    // ---- Header ----
    std::cout << "\nP&L Heatmap (Mean / VaR / Sharpe)  "
              << N_PATHS << " paths × " << N_STEPS << " steps\n";
    std::cout << "VWAP bid=" << VWAP_PCT*100 << "%  profit ask=+"
              << PROFIT_PCT*100 << "%\n\n";

    std::cout << std::setw(8) << "mu\\sig";
    for (double sig : sigmas)
        std::cout << std::setw(14) << sig;
    std::cout << "\n" << std::string(8 + 14 * sigmas.size(), '-') << "\n";

    for (double mu : mus) {
        std::cout << std::setw(8) << std::fixed << std::setprecision(2) << mu;
        for (double sigma : sigmas) {
            sim::GBMParams gbm;
            gbm.mu    = mu;
            gbm.sigma = sigma;
            gbm.steps = N_STEPS;

            auto mc = s.run_monte_carlo(N_PATHS, gbm, strat);

            // Compact cell: mean | sharpe
            std::ostringstream cell;
            cell << std::fixed << std::setprecision(2)
                 << mc.mean_pnl << "|" << mc.sharpe;
            std::cout << std::setw(14) << cell.str();
        }
        std::cout << "\n";
    }

    std::cout << "\nFormat: mean_pnl | annualised_sharpe\n";

    // ---- Best / worst cells ----
    double best_sharpe = -1e9, worst_sharpe = 1e9;
    double best_mu = 0, best_sig = 0, worst_mu = 0, worst_sig = 0;

    for (double mu : mus) {
        for (double sigma : sigmas) {
            sim::GBMParams gbm; gbm.mu=mu; gbm.sigma=sigma; gbm.steps=N_STEPS;
            auto mc = s.run_monte_carlo(N_PATHS, gbm, strat);
            if (mc.sharpe > best_sharpe) {
                best_sharpe=mc.sharpe; best_mu=mu; best_sig=sigma;
            }
            if (mc.sharpe < worst_sharpe) {
                worst_sharpe=mc.sharpe; worst_mu=mu; worst_sig=sigma;
            }
        }
    }

    std::cout << "\nBest  Sharpe : " << best_sharpe
              << " at (mu=" << best_mu << ", sigma=" << best_sig << ")\n";
    std::cout << "Worst Sharpe : " << worst_sharpe
              << " at (mu=" << worst_mu << ", sigma=" << worst_sig << ")\n\n";

    return 0;
}
