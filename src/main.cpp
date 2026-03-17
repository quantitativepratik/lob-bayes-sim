#include <iostream>
#include <iomanip>
#include <chrono>
#include <string>

#include "lob.hpp"
#include "simulator.hpp"
#include "bayesian.hpp"
#include "risk.hpp"

using namespace std::chrono;

static void banner(const std::string& title) {
    std::cout << "\n" << std::string(70, '=') << "\n"
              << "  " << title << "\n"
              << std::string(70, '=') << "\n";
}

// ---------------------------------------------------------------
// Demo 1: LOB with Poisson order flow
// ---------------------------------------------------------------
void demo_lob() {
    banner("Limit Order Book — Poisson Flow Demo");

    lob::LimitOrderBook book(10);
    sim::Simulator sim(42);

    // Seed the book with resting orders around mid = 100
    for (int i = 0; i < 20; ++i) {
        double price = 100.0 - 0.05 * (i + 1);
        book.add_order({0, lob::Side::BID, lob::OrderType::LIMIT,
                         price, 100 + i * 10});
    }
    for (int i = 0; i < 20; ++i) {
        double price = 100.0 + 0.05 * (i + 1);
        book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT,
                         price, 100 + i * 10});
    }

    // Generate Poisson flow
    sim::PoissonFlowParams fp;
    fp.lambda_bid  = 15.0;
    fp.lambda_ask  = 15.0;
    fp.shock_prob  = 0.05;
    fp.sim_seconds = 5;

    auto events = sim.generate_flow(100.0, fp);

    int trades_total = 0;
    auto t0 = high_resolution_clock::now();

    for (auto& ev : events) {
        lob::Order o;
        o.side  = (ev.side == 'B') ? lob::Side::BID : lob::Side::ASK;
        o.type  = lob::OrderType::LIMIT;
        o.price = ev.price;
        o.size  = ev.size;

        if (ev.side == 'S') {
            book.apply_liquidity_shock(lob::Side::BID, 0.0, ev.size / 2);
            book.apply_liquidity_shock(lob::Side::ASK, 0.0, ev.size / 2);
        } else if (ev.side == 'C') {
            // cancel a random resting order – skip for demo simplicity
        } else {
            auto trades = book.add_order(o);
            trades_total += static_cast<int>(trades.size());
        }
    }

    auto t1  = high_resolution_clock::now();
    double ms = duration_cast<microseconds>(t1 - t0).count() / 1000.0;

    auto snap  = book.get_snapshot(5);
    auto stats = book.get_stats();

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Events processed : " << events.size() << "\n";
    std::cout << "Trades generated : " << trades_total  << "\n";
    std::cout << "Wall time        : " << ms            << " ms\n";
    std::cout << "Mid price        : " << snap.mid_price  << "\n";
    std::cout << "Spread (bps)     : " << snap.spread_bps << "\n";
    std::cout << "Shock events     : " << stats.shock_events << "\n";

    std::cout << "\nTop 5 bid levels:\n";
    for (auto& lvl : snap.bids)
        std::cout << "  " << lvl.price << " x " << lvl.total_size << "\n";
    std::cout << "Top 5 ask levels:\n";
    for (auto& lvl : snap.asks)
        std::cout << "  " << lvl.price << " x " << lvl.total_size << "\n";
}

// ---------------------------------------------------------------
// Demo 2: Monte Carlo simulation
// ---------------------------------------------------------------
void demo_monte_carlo() {
    banner("Monte Carlo GBM Simulation (1M paths)");

    sim::Simulator simulator(42);
    sim::GBMParams gbm;
    gbm.mu    = 0.10;
    gbm.sigma = 0.20;
    gbm.steps = 252;

    sim::StrategyParams strat;
    strat.vwap_bid_pct   = 0.98;
    strat.profit_ask_pct = 0.05;

    std::cout << "Running 1,000,000 paths on "
              << std::thread::hardware_concurrency() << " threads...\n";

    auto t0 = high_resolution_clock::now();
    auto mc = simulator.run_monte_carlo(1'000'000, gbm, strat,
                                         std::thread::hardware_concurrency());
    auto t1 = high_resolution_clock::now();
    double sec = duration_cast<milliseconds>(t1 - t0).count() / 1000.0;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Completed in     : " << sec           << " s\n";
    std::cout << "Mean P&L         : " << mc.mean_pnl   << "\n";
    std::cout << "Std P&L          : " << mc.std_pnl    << "\n";
    std::cout << "5% VaR           : " << mc.var_5pct   << "\n";
    std::cout << "5% CVaR          : " << mc.cvar_5pct  << "\n";
    std::cout << "Win rate         : " << mc.win_rate * 100 << "%\n";
    std::cout << "Annualised Sharpe: " << mc.sharpe     << "\n";
    std::cout << "Avg max drawdown : " << mc.avg_max_dd * 100 << "%\n";

    // Quantile slice
    auto qs = risk::quantile_slice(mc.sorted_pnls);
    std::cout << "\nQuantile-sliced P&L:\n";
    for (auto& q : qs)
        std::cout << "  " << std::setw(6) << (q.quantile * 100)
                  << "% -> " << q.pnl << "\n";
}

// ---------------------------------------------------------------
// Demo 3: Bayesian MCMC
// ---------------------------------------------------------------
void demo_bayesian() {
    banner("Bayesian MCMC — Drift & Volatility Estimation");

    // Generate synthetic price series with known parameters
    double true_mu    = 0.10;
    double true_sigma = 0.20;

    sim::Simulator sim_gen(99);
    sim::GBMParams gbm;
    gbm.mu    = true_mu;
    gbm.sigma = true_sigma;
    gbm.steps = 1000;

    auto path = sim_gen.run_path(gbm, {}).prices;

    std::cout << "Price series: " << path.size()
              << " observations (true μ=" << true_mu
              << ", σ=" << true_sigma << ")\n";

    bayes::MCMCConfig cfg;
    cfg.n_iter  = 11000;
    cfg.burn_in = 1000;
    cfg.seed    = 42;

    bayes::Priors priors;
    priors.mu_prior.mean = 0.0;
    priors.mu_prior.std  = 0.3;

    bayes::MCMCSampler sampler(cfg, priors);

    auto t0  = high_resolution_clock::now();
    auto ps  = sampler.fit(path);
    auto t1  = high_resolution_clock::now();
    double ms = duration_cast<milliseconds>(t1 - t0).count();

    auto summary = bayes::MCMCSampler::summarise(ps);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "MCMC time        : " << ms  << " ms\n";
    std::cout << "Iterations       : " << cfg.n_iter
              << " (burn-in=" << cfg.burn_in << ")\n";
    std::cout << "Acceptance rate  : " << summary.acceptance_rate * 100 << "%\n";
    std::cout << "\nMu  posterior    : mean=" << summary.mu_mean
              << "  95% CI=[" << summary.mu_ci_lo
              << ", " << summary.mu_ci_hi << "]\n";
    std::cout << "Sig posterior    : mean=" << summary.sigma_mean
              << "  95% CI=[" << summary.sigma_ci_lo
              << ", " << summary.sigma_ci_hi << "]\n";
    std::cout << "ESS (mu/sigma)   : "
              << static_cast<int>(summary.ess_mu) << " / "
              << static_cast<int>(summary.ess_sigma) << "\n";
}

// ---------------------------------------------------------------
// Demo 4: Multi-regime stress test
// ---------------------------------------------------------------
void demo_risk() {
    banner("Multi-Regime Stress Test");

    auto regimes = risk::default_regimes();
    auto metrics = risk::stress_test(regimes, 10'000, 252,
                                     0.98, 0.05, 42);
    risk::print_risk_report(metrics);
}

// ---------------------------------------------------------------
int main(int argc, char* argv[]) {
    std::cout << "LOB Simulator + Bayesian Monte Carlo\n";
    std::cout << "μ=0.1, σ=0.2 GBM  |  VWAP 98% bids  |  5% profit asks\n";

    bool run_all = (argc == 1);
    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--all")      run_all = true;
    }

    if (run_all || (argc > 1 && std::string(argv[1]) == "--lob"))   demo_lob();
    if (run_all || (argc > 1 && std::string(argv[1]) == "--mc"))    demo_monte_carlo();
    if (run_all || (argc > 1 && std::string(argv[1]) == "--bayes")) demo_bayesian();
    if (run_all || (argc > 1 && std::string(argv[1]) == "--risk"))  demo_risk();

    return 0;
}
