#include "bayesian.hpp"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

namespace bayes {

// ---------------------------------------------------------------
double log_likelihood(const std::vector<double>& log_returns,
                      double mu, double sigma, double dt) {
    if (sigma <= 0.0) return -std::numeric_limits<double>::infinity();
    double mean_r = (mu - 0.5 * sigma * sigma) * dt;
    double var_r  = sigma * sigma * dt;
    double ll     = 0.0;
    double inv2v  = 1.0 / (2.0 * var_r);
    double log_denom = 0.5 * std::log(2.0 * M_PI * var_r);
    for (double r : log_returns) {
        double d = r - mean_r;
        ll += -log_denom - d * d * inv2v;
    }
    return ll;
}

double log_prior(double mu, double sigma, const Priors& p) {
    if (sigma <= 0.0) return -std::numeric_limits<double>::infinity();
    // Normal prior on mu
    double d_mu  = mu - p.mu_prior.mean;
    double lp_mu = -0.5 * d_mu * d_mu / (p.mu_prior.std * p.mu_prior.std)
                   - std::log(p.mu_prior.std);
    // Log-normal prior on sigma
    double log_sig = std::log(sigma);
    double d_sig   = log_sig - p.sigma_prior.log_mean;
    double lp_sig  = -0.5 * d_sig * d_sig /
                     (p.sigma_prior.log_std * p.sigma_prior.log_std)
                     - std::log(p.sigma_prior.log_std) - log_sig;
    return lp_mu + lp_sig;
}

double log_posterior(const std::vector<double>& log_returns,
                     double mu, double sigma,
                     const Priors& priors, double dt) {
    return log_likelihood(log_returns, mu, sigma, dt)
         + log_prior(mu, sigma, priors);
}

// ---------------------------------------------------------------
MCMCSampler::MCMCSampler(MCMCConfig cfg, Priors priors)
    : cfg_(cfg), priors_(priors) {}

PosteriorSamples MCMCSampler::fit(const std::vector<double>& prices,
                                   double dt) {
    if (prices.size() < 2)
        throw std::invalid_argument("Need at least 2 prices.");

    // Compute log-returns
    std::vector<double> log_returns;
    log_returns.reserve(prices.size() - 1);
    for (size_t i = 1; i < prices.size(); ++i)
        log_returns.push_back(std::log(prices[i] / prices[i-1]));

    // Initialise chain at method-of-moments estimates
    double mean_r = std::accumulate(log_returns.begin(),
                                     log_returns.end(), 0.0) / log_returns.size();
    double var_r  = 0.0;
    for (double r : log_returns) var_r += (r - mean_r) * (r - mean_r);
    var_r /= log_returns.size();

    double cur_mu  = mean_r / dt + 0.5 * var_r / dt;
    double cur_sig = std::sqrt(var_r / dt);
    if (cur_sig <= 0) cur_sig = 0.2;

    std::mt19937_64 rng(cfg_.seed);
    std::normal_distribution<double>  nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);

    double cur_lp = log_posterior(log_returns, cur_mu, cur_sig, priors_, dt);

    PosteriorSamples result;
    int n_post = cfg_.n_iter - cfg_.burn_in;
    result.mu_chain.reserve(n_post);
    result.sigma_chain.reserve(n_post);
    result.n_accepted = 0;

    for (int i = 0; i < cfg_.n_iter; ++i) {
        // Random-walk proposals
        double prop_mu  = cur_mu  + cfg_.step_mu  * nd(rng);
        double prop_sig = cur_sig * std::exp(cfg_.step_sig * nd(rng));

        double prop_lp = log_posterior(log_returns, prop_mu, prop_sig,
                                        priors_, dt);

        double log_alpha = prop_lp - cur_lp;
        if (std::log(ud(rng)) < log_alpha) {
            cur_mu  = prop_mu;
            cur_sig = prop_sig;
            cur_lp  = prop_lp;
            ++result.n_accepted;
        }

        if (i >= cfg_.burn_in) {
            result.mu_chain.push_back(cur_mu);
            result.sigma_chain.push_back(cur_sig);
        }
    }

    result.acceptance_rate    = static_cast<double>(result.n_accepted) / cfg_.n_iter;
    result.eff_sample_size_mu    = compute_ess(result.mu_chain);
    result.eff_sample_size_sigma = compute_ess(result.sigma_chain);
    return result;
}

// ---------------------------------------------------------------
PosteriorSummary MCMCSampler::summarise(const PosteriorSamples& s,
                                         double ci) {
    auto stats = [&](const std::vector<double>& v, double& mean, double& median,
                     double& std_dev, double& lo, double& hi) {
        mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
        double var = 0.0;
        for (double x : v) var += (x - mean) * (x - mean);
        std_dev = std::sqrt(var / v.size());

        std::vector<double> sorted = v;
        std::sort(sorted.begin(), sorted.end());
        median = sorted[sorted.size() / 2];
        lo     = sorted[static_cast<size_t>((1.0 - ci) / 2.0 * sorted.size())];
        hi     = sorted[static_cast<size_t>((0.5 + ci / 2.0) * sorted.size())];
    };

    PosteriorSummary ps;
    stats(s.mu_chain,    ps.mu_mean,    ps.mu_median,    ps.mu_std,
          ps.mu_ci_lo,    ps.mu_ci_hi);
    stats(s.sigma_chain, ps.sigma_mean, ps.sigma_median, ps.sigma_std,
          ps.sigma_ci_lo, ps.sigma_ci_hi);
    ps.acceptance_rate = s.acceptance_rate;
    ps.ess_mu          = s.eff_sample_size_mu;
    ps.ess_sigma       = s.eff_sample_size_sigma;
    ps.n_samples       = static_cast<int>(s.mu_chain.size());
    return ps;
}

// ---------------------------------------------------------------
double MCMCSampler::compute_ess(const std::vector<double>& chain,
                                  int max_lag) {
    if (chain.empty()) return 0.0;
    int    n    = static_cast<int>(chain.size());
    double mean = std::accumulate(chain.begin(), chain.end(), 0.0) / n;
    double var  = 0.0;
    for (double v : chain) var += (v - mean) * (v - mean);
    var /= n;
    if (var == 0.0) return 1.0;

    double rho_sum = 0.0;
    for (int lag = 1; lag <= std::min(max_lag, n - 1); ++lag) {
        double cov = 0.0;
        for (int i = 0; i < n - lag; ++i)
            cov += (chain[i] - mean) * (chain[i + lag] - mean);
        cov /= (n - lag);
        double rho = cov / var;
        if (rho < 0.05) break;   // Geyer's initial positive sequence
        rho_sum += rho;
    }

    return static_cast<double>(n) / (1.0 + 2.0 * rho_sum);
}

} // namespace bayes
