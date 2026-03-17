#include "lob.hpp"
#include "simulator.hpp"
#include "bayesian.hpp"
#include "risk.hpp"

#include <chrono>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <numeric>
#include <cmath>

using namespace std::chrono;

// ------------------------------------------------------------------ //
// Tiny benchmark framework
// ------------------------------------------------------------------ //
struct BenchResult {
    std::string name;
    double      ops_per_sec;
    double      mean_us;
    double      min_us;
    double      max_us;
    int         iterations;
};

template<typename Fn>
BenchResult bench(const std::string& name, int iters, Fn&& fn) {
    // Warm-up
    for (int i = 0; i < std::min(3, iters); ++i) fn();

    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = high_resolution_clock::now();
        fn();
        auto t1 = high_resolution_clock::now();
        times.push_back(duration_cast<nanoseconds>(t1 - t0).count() / 1000.0);
    }

    double sum  = std::accumulate(times.begin(), times.end(), 0.0);
    double mean = sum / iters;
    double mn   = *std::min_element(times.begin(), times.end());
    double mx   = *std::max_element(times.begin(), times.end());

    return {name, 1e6 / mean, mean, mn, mx, iters};
}

void print_result(const BenchResult& r) {
    std::cout << std::left  << std::setw(40) << r.name
              << std::right
              << std::setw(12) << std::fixed << std::setprecision(0)
              << r.ops_per_sec  << " ops/s"
              << std::setw(12) << std::setprecision(2) << r.mean_us << " µs"
              << std::setw(10) << r.min_us  << " min"
              << std::setw(10) << r.max_us  << " max"
              << "\n";
}

// ------------------------------------------------------------------ //
// LOB benchmarks
// ------------------------------------------------------------------ //

void bench_lob() {
    std::cout << "\n--- Limit Order Book ---\n";

    // 1. Single limit order insert (no match)
    {
        lob::LimitOrderBook book;
        int counter = 0;
        auto r = bench("LOB: limit insert (no match)", 10000, [&]{
            book.add_order({0, lob::Side::BID, lob::OrderType::LIMIT,
                             100.0 - (counter++ % 50) * 0.01, 100});
        });
        print_result(r);
    }

    // 2. Insert + immediate match
    {
        auto r = bench("LOB: insert + full match", 10000, [&]{
            lob::LimitOrderBook book;
            book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT, 100.0, 500});
            book.add_order({0, lob::Side::BID, lob::OrderType::LIMIT, 100.0, 500});
        });
        print_result(r);
    }

    // 3. Deep book with 1000 resting levels
    {
        lob::LimitOrderBook book;
        for (int i = 1; i <= 1000; ++i) {
            book.add_order({0, lob::Side::BID, lob::OrderType::LIMIT,
                             100.0 - i * 0.01, 100});
            book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT,
                             100.0 + i * 0.01, 100});
        }
        int ask_p = 0;
        auto r = bench("LOB: insert into 1K-level book", 5000, [&]{
            book.add_order({0, lob::Side::BID, lob::OrderType::LIMIT,
                             99.0 - (ask_p++ % 200) * 0.001, 50});
        });
        print_result(r);
    }

    // 4. Cancel order
    {
        lob::LimitOrderBook book;
        std::vector<uint64_t> ids;
        for (uint64_t i = 1; i <= 10000; ++i) {
            book.add_order({i, lob::Side::BID, lob::OrderType::LIMIT, 99.0, 100});
            ids.push_back(i);
        }
        int idx = 0;
        auto r = bench("LOB: cancel order", 5000, [&]{
            if (idx < (int)ids.size()) book.cancel_order(ids[idx++]);
        });
        print_result(r);
    }

    // 5. Snapshot generation
    {
        lob::LimitOrderBook book;
        for (int i = 1; i <= 500; ++i) {
            book.add_order({0, lob::Side::BID, lob::OrderType::LIMIT,
                             100.0 - i * 0.01, 100});
            book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT,
                             100.0 + i * 0.01, 100});
        }
        auto r = bench("LOB: get_snapshot(10 levels)", 10000, [&]{
            volatile auto snap = book.get_snapshot(10);
        });
        print_result(r);
    }

    // 6. Throughput: 1M order events
    {
        lob::LimitOrderBook book;
        sim::Simulator sim(42);
        sim::PoissonFlowParams p; p.sim_seconds = 100; p.lambda_bid = 50; p.lambda_ask = 50;
        auto events = sim.generate_flow(100.0, p);

        // Seed book
        for (int i = 1; i <= 100; ++i) {
            book.add_order({0, lob::Side::BID, lob::OrderType::LIMIT,
                             100.0 - i * 0.05, 500});
            book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT,
                             100.0 + i * 0.05, 500});
        }

        auto t0 = high_resolution_clock::now();
        for (auto& ev : events) {
            if (ev.side == 'B' || ev.side == 'A') {
                book.add_order({0,
                    ev.side == 'B' ? lob::Side::BID : lob::Side::ASK,
                    lob::OrderType::LIMIT, ev.price, ev.size});
            }
        }
        auto t1 = high_resolution_clock::now();
        double ms = duration_cast<microseconds>(t1 - t0).count() / 1000.0;
        double ops = events.size() / (ms / 1000.0);
        std::cout << std::left  << std::setw(40) << "LOB: throughput (Poisson flow)"
                  << std::right << std::setw(12) << std::fixed << std::setprecision(0)
                  << ops << " ops/s  (" << events.size() << " events in "
                  << ms << " ms)\n";
    }
}

// ------------------------------------------------------------------ //
// Simulator benchmarks
// ------------------------------------------------------------------ //

void bench_simulator() {
    std::cout << "\n--- GBM Simulator ---\n";

    sim::Simulator s(42);
    sim::GBMParams gbm; gbm.steps = 252;
    sim::StrategyParams strat;

    // Single path
    {
        auto r = bench("Sim: single GBM path (252 steps)", 50000, [&]{
            volatile auto res = s.run_path(gbm, strat);
        });
        print_result(r);
    }

    // 10K paths
    for (int np : {10000, 100000, 1000000}) {
        auto t0  = high_resolution_clock::now();
        auto mc  = s.run_monte_carlo(np, gbm, strat,
                   std::thread::hardware_concurrency());
        auto t1  = high_resolution_clock::now();
        double ms = duration_cast<milliseconds>(t1 - t0).count();
        std::cout << std::left << std::setw(40)
                  << ("Sim: " + std::to_string(np/1000) + "K MC paths")
                  << std::right << std::fixed << std::setprecision(0)
                  << std::setw(12) << np / (ms / 1000.0) << " paths/s"
                  << "  (" << ms << " ms)\n";
    }
}

// ------------------------------------------------------------------ //
// MCMC benchmarks
// ------------------------------------------------------------------ //

void bench_mcmc() {
    std::cout << "\n--- MCMC Sampler ---\n";

    sim::Simulator gen(99);
    sim::GBMParams gbm; gbm.steps = 500;
    auto path = gen.run_path(gbm, {}).prices;

    for (int n : {1000, 5000, 11000}) {
        bayes::MCMCConfig cfg; cfg.n_iter = n; cfg.burn_in = n / 10;
        bayes::MCMCSampler sampler(cfg, {});

        auto t0 = high_resolution_clock::now();
        auto ps = sampler.fit(path);
        auto t1 = high_resolution_clock::now();
        double ms = duration_cast<milliseconds>(t1 - t0).count();

        std::cout << std::left << std::setw(40)
                  << ("MCMC: " + std::to_string(n) + " iterations")
                  << std::right << std::fixed << std::setprecision(0)
                  << std::setw(12) << n / (ms / 1000.0) << " iter/s"
                  << "  accept=" << std::setprecision(1)
                  << ps.acceptance_rate * 100 << "%%"
                  << "  (" << ms << " ms)\n";
    }
}

// ------------------------------------------------------------------ //
// Risk benchmarks
// ------------------------------------------------------------------ //

void bench_risk() {
    std::cout << "\n--- Risk / Stress Test ---\n";

    for (int np : {1000, 5000, 10000}) {
        auto t0 = high_resolution_clock::now();
        auto res = risk::stress_test(risk::default_regimes(),
                                     np, 252, 0.98, 0.05);
        auto t1 = high_resolution_clock::now();
        double ms = duration_cast<milliseconds>(t1 - t0).count();
        std::cout << std::left << std::setw(40)
                  << ("Risk: stress test " + std::to_string(np) + " paths × 7 regimes")
                  << std::right << std::fixed << std::setprecision(0)
                  << std::setw(12) << (np * 7) / (ms / 1000.0) << " paths/s"
                  << "  (" << ms << " ms)\n";
    }
}

// ------------------------------------------------------------------ //
// Main
// ------------------------------------------------------------------ //

int main() {
    std::cout << "LOB Bayesian Sim — Benchmark Suite\n";
    std::cout << std::string(80, '=') << "\n";
    std::cout << std::left  << std::setw(40) << "Benchmark"
              << std::right << std::setw(18) << "Throughput"
              << std::setw(12) << "Mean"
              << std::setw(10) << "Min"
              << std::setw(10) << "Max"
              << "\n" << std::string(80, '-') << "\n";

    bench_lob();
    bench_simulator();
    bench_mcmc();
    bench_risk();

    std::cout << "\n" << std::string(80, '=') << "\n";
    return 0;
}
