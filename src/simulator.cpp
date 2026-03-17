#include "simulator.hpp"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace sim {

Simulator::Simulator(uint64_t seed) : rng_(seed) {}

void Simulator::set_seed(uint64_t seed) { rng_.seed(seed); }

double Simulator::randn() const {
    // Box-Muller
    static thread_local std::mt19937_64 tl_rng(std::random_device{}());
    static thread_local std::normal_distribution<double> nd;
    return nd(tl_rng);
}

double Simulator::rand_exp(double lambda) const {
    static thread_local std::mt19937_64 tl_rng(std::random_device{}());
    static thread_local std::uniform_real_distribution<double> ud(0.0, 1.0);
    double u = ud(tl_rng);
    while (u == 0.0) u = ud(tl_rng);
    return -std::log(u) / lambda;
}

// ---------------------------------------------------------------
PathResult Simulator::run_path(const GBMParams& g,
                                const StrategyParams& s) const {
    PathResult res;
    res.prices.reserve(g.steps + 1);

    double sqdt   = std::sqrt(g.dt);
    double drift  = (g.mu - 0.5 * g.sigma * g.sigma) * g.dt;

    double S      = g.S0;
    double peak   = S;
    double min_S  = S;
    double pnl    = 0.0;
    bool   bought = false;
    double entry  = 0.0;

    // VWAP accumulator (rolling window approximation)
    double vwap_sum   = S;
    double vwap_vol   = 1.0;
    double vwap_price = g.S0 * s.vwap_bid_pct;

    res.prices.push_back(S);

    for (int t = 0; t < g.steps; ++t) {
        double z = randn();
        S *= std::exp(drift + g.sigma * sqdt * z);

        // Update VWAP (price * unit volume at each step)
        vwap_sum += S;
        vwap_vol += 1.0;
        vwap_price = (vwap_sum / vwap_vol) * s.vwap_bid_pct;

        res.prices.push_back(S);

        // Drawdown tracking
        if (S > peak) peak = S;
        if (S < min_S) min_S = S;

        // Strategy: buy if price falls to VWAP bid
        if (!bought && S <= vwap_price) {
            pnl  -= S;
            entry = S;
            bought = true;
        }

        // Strategy: sell if price rises profit_ask_pct above entry
        if (bought && S >= entry * (1.0 + s.profit_ask_pct)) {
            pnl += S;
            bought = false;
        }
    }

    // Close any open position at final price
    if (bought) pnl += S;

    res.pnl        = pnl;
    res.max_dd     = (peak > 0) ? (peak - min_S) / peak : 0.0;
    res.profitable = (pnl > 0.0);
    return res;
}

// ---------------------------------------------------------------
MCResult Simulator::run_monte_carlo(int n_paths,
                                     const GBMParams& gbm,
                                     const StrategyParams& strat,
                                     int n_threads) const {
    std::vector<double> pnls(n_paths);
    std::vector<double> dds(n_paths);

    // Thread-based parallel execution
    int threads = std::max(1, std::min(n_threads,
                           (int)std::thread::hardware_concurrency()));
    int chunk   = n_paths / threads;

    auto worker = [&](int from, int to) {
        for (int i = from; i < to; ++i) {
            auto r = run_path(gbm, strat);
            pnls[i] = r.pnl;
            dds[i]  = r.max_dd;
        }
    };

    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        int from = t * chunk;
        int to   = (t == threads - 1) ? n_paths : from + chunk;
        workers.emplace_back(worker, from, to);
    }
    for (auto& w : workers) w.join();

    // Statistics
    MCResult mc;
    mc.n_paths = n_paths;

    mc.mean_pnl = std::accumulate(pnls.begin(), pnls.end(), 0.0) / n_paths;

    double var_acc = 0.0;
    for (double v : pnls) var_acc += (v - mc.mean_pnl) * (v - mc.mean_pnl);
    mc.std_pnl = std::sqrt(var_acc / n_paths);

    mc.sharpe = (mc.std_pnl > 0)
              ? mc.mean_pnl / mc.std_pnl * std::sqrt(252.0) : 0.0;

    mc.win_rate = static_cast<double>(
        std::count_if(pnls.begin(), pnls.end(), [](double v){ return v > 0; }))
        / n_paths;

    mc.avg_max_dd = std::accumulate(dds.begin(), dds.end(), 0.0) / n_paths;

    // Quantile-sliced P&L sorting (O(n log n))
    mc.sorted_pnls = pnls;
    std::sort(mc.sorted_pnls.begin(), mc.sorted_pnls.end());

    int var_idx   = static_cast<int>(0.05 * n_paths);
    mc.var_5pct   = mc.sorted_pnls[var_idx];
    mc.cvar_5pct  = std::accumulate(mc.sorted_pnls.begin(),
                                     mc.sorted_pnls.begin() + var_idx, 0.0)
                  / var_idx;

    return mc;
}

// ---------------------------------------------------------------
std::vector<Simulator::FlowEvent>
Simulator::generate_flow(double mid_price,
                          const PoissonFlowParams& p) const {
    std::vector<FlowEvent> events;
    static thread_local std::mt19937_64 tl_rng(std::random_device{}());
    static thread_local std::uniform_real_distribution<double> ud(0.0, 1.0);
    static thread_local std::normal_distribution<double>       nd;
    static thread_local std::exponential_distribution<double>  ed_bid(p.lambda_bid);
    static thread_local std::exponential_distribution<double>  ed_ask(p.lambda_ask);
    static thread_local std::exponential_distribution<double>  ed_cancel(p.lambda_cancel);

    double tick = 0.01;
    double t = 0.0;
    double total = static_cast<double>(p.sim_seconds);

    while (t < total) {
        double dt_bid    = -std::log(ud(tl_rng)) / p.lambda_bid;
        double dt_ask    = -std::log(ud(tl_rng)) / p.lambda_ask;
        double dt_cancel = -std::log(ud(tl_rng)) / p.lambda_cancel;
        double dt_next   = std::min({dt_bid, dt_ask, dt_cancel});

        t += dt_next;
        if (t >= total) break;

        // Liquidity shock
        if (ud(tl_rng) < p.shock_prob * dt_next) {
            bool shock_side = ud(tl_rng) < 0.5;
            double sz = p.shock_size * (1.0 + 0.5 * std::abs(nd(tl_rng)));
            events.push_back({t, 'S',
                mid_price + (shock_side ? -1 : 1) * tick * 3,
                static_cast<int64_t>(sz)});
        }

        char side = (dt_next == dt_bid) ? 'B' :
                    (dt_next == dt_ask) ? 'A' : 'C';
        double offset = (side == 'B') ? -tick * (1 + ud(tl_rng) * 5)
                      : (side == 'A') ?  tick * (1 + ud(tl_rng) * 5)
                      : 0.0;
        int64_t sz = static_cast<int64_t>(10 + ud(tl_rng) * 990);
        events.push_back({t, side, mid_price + offset, sz});
    }

    std::sort(events.begin(), events.end(),
              [](const FlowEvent& a, const FlowEvent& b){ return a.time < b.time; });

    return events;
}

} // namespace sim
