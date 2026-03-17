#pragma once
#include <vector>
#include <functional>
#include <cstdint>
#include <optional>

namespace bayes {

// ---------------------------------------------------------------
// Prior specifications (conjugate / semi-conjugate)
// ---------------------------------------------------------------
struct NormalPrior {
    double mean  = 0.0;
    double std   = 0.3;   // diffuse prior on drift
};

struct LogNormalPrior {
    double log_mean = std::log(0.2);
    double log_std  = 0.5;
};

struct Priors {
    NormalPrior    mu_prior;
    LogNormalPrior sigma_prior;
};

// ---------------------------------------------------------------
// MCMC configuration
// ---------------------------------------------------------------
struct MCMCConfig {
    int    n_iter    = 11000;  // total iterations (incl. burn-in)
    int    burn_in   = 1000;
    double step_mu   = 0.015;  // random-walk proposal std for mu
    double step_sig  = 0.05;   // log-scale proposal std for sigma
    uint64_t seed    = 123;
};

// ---------------------------------------------------------------
// Posterior samples and diagnostics
// ---------------------------------------------------------------
struct PosteriorSamples {
    std::vector<double> mu_chain;
    std::vector<double> sigma_chain;
    int    n_accepted;
    double acceptance_rate;
    double eff_sample_size_mu;    // Gelman-Rubin ESS approximation
    double eff_sample_size_sigma;
};

struct PosteriorSummary {
    // Mu
    double mu_mean, mu_median, mu_std;
    double mu_ci_lo, mu_ci_hi;   // 95% credible interval
    // Sigma
    double sigma_mean, sigma_median, sigma_std;
    double sigma_ci_lo, sigma_ci_hi;
    // Diagnostics
    double acceptance_rate;
    double ess_mu, ess_sigma;
    int    n_samples;
};

// ---------------------------------------------------------------
// GBM log-likelihood  (per log-return observation)
// p(r_t | mu, sigma) = N(r_t; (mu - 0.5*sigma^2)*dt, sigma^2*dt)
// ---------------------------------------------------------------
double log_likelihood(const std::vector<double>& log_returns,
                      double mu, double sigma, double dt = 1.0/252.0);

double log_prior(double mu, double sigma, const Priors& priors);

double log_posterior(const std::vector<double>& log_returns,
                     double mu, double sigma,
                     const Priors& priors,
                     double dt = 1.0/252.0);

// ---------------------------------------------------------------
// Metropolis-Hastings sampler
// ---------------------------------------------------------------
class MCMCSampler {
public:
    explicit MCMCSampler(MCMCConfig cfg = {}, Priors priors = {});

    // Run the chain on a price series (converted to log-returns internally)
    PosteriorSamples fit(const std::vector<double>& prices,
                         double dt = 1.0/252.0);

    // Summarise the post-burn-in samples
    static PosteriorSummary summarise(const PosteriorSamples& s,
                                      double ci = 0.95);

    // Effective sample size (autocorrelation-adjusted)
    static double compute_ess(const std::vector<double>& chain,
                               int max_lag = 50);

private:
    MCMCConfig cfg_;
    Priors     priors_;
};

} // namespace bayes
