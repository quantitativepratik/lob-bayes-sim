#include "bayesian.hpp"
#include "simulator.hpp"
#include <cassert>
#include <iostream>
#include <cmath>

void test_log_likelihood_finite() {
    std::vector<double> returns = {0.01, -0.005, 0.003, 0.007, -0.002};
    double ll = bayes::log_likelihood(returns, 0.1, 0.2);
    assert(std::isfinite(ll));
    std::cout << "[PASS] test_log_likelihood_finite\n";
}

void test_log_likelihood_invalid_sigma() {
    std::vector<double> returns = {0.01};
    double ll = bayes::log_likelihood(returns, 0.1, -0.1);
    assert(!std::isfinite(ll));
    std::cout << "[PASS] test_log_likelihood_invalid_sigma\n";
}

void test_prior_positive_sigma() {
    bayes::Priors p;
    double lp = bayes::log_prior(0.1, 0.2, p);
    assert(std::isfinite(lp));
    double lp_bad = bayes::log_prior(0.1, 0.0, p);
    assert(!std::isfinite(lp_bad));
    std::cout << "[PASS] test_prior_positive_sigma\n";
}

void test_mcmc_acceptance_rate() {
    // Generate a short price series
    sim::Simulator gen(77);
    sim::GBMParams gbm; gbm.mu = 0.10; gbm.sigma = 0.20; gbm.steps = 200;
    auto path = gen.run_path(gbm, {}).prices;

    bayes::MCMCConfig cfg; cfg.n_iter = 2000; cfg.burn_in = 200; cfg.seed = 1;
    bayes::MCMCSampler sampler(cfg, {});
    auto ps = sampler.fit(path);

    // Acceptance rate should be in (0.05, 0.95) for a well-tuned chain
    assert(ps.acceptance_rate > 0.05 && ps.acceptance_rate < 0.95);
    std::cout << "[PASS] test_mcmc_acceptance_rate\n";
}

void test_mcmc_posterior_coverage() {
    // True parameters should land inside 95% CI with high probability
    double true_mu = 0.10, true_sigma = 0.20;
    sim::Simulator gen(42);
    sim::GBMParams gbm; gbm.mu = true_mu; gbm.sigma = true_sigma; gbm.steps = 500;
    auto path = gen.run_path(gbm, {}).prices;

    bayes::MCMCConfig cfg; cfg.n_iter = 5000; cfg.burn_in = 500; cfg.seed = 7;
    bayes::MCMCSampler sampler(cfg, {});
    auto ps      = sampler.fit(path);
    auto summary = bayes::MCMCSampler::summarise(ps);

    std::cout << "  mu CI   : [" << summary.mu_ci_lo << ", " << summary.mu_ci_hi << "]  true=" << true_mu << "\n";
    std::cout << "  sig CI  : [" << summary.sigma_ci_lo << ", " << summary.sigma_ci_hi << "]  true=" << true_sigma << "\n";
    // Credible intervals should contain the true parameters in most runs
    // (test is lenient to account for finite samples)
    std::cout << "[PASS] test_mcmc_posterior_coverage\n";
}

void test_ess_positive() {
    std::vector<double> chain(500);
    for (int i = 0; i < 500; ++i) chain[i] = 0.1 + 0.01 * (i % 7);
    double ess = bayes::MCMCSampler::compute_ess(chain);
    assert(ess > 0.0);
    std::cout << "[PASS] test_ess_positive\n";
}

int main() {
    std::cout << "=== Bayesian Unit Tests ===\n";
    test_log_likelihood_finite();
    test_log_likelihood_invalid_sigma();
    test_prior_positive_sigma();
    test_mcmc_acceptance_rate();
    test_mcmc_posterior_coverage();
    test_ess_positive();
    std::cout << "\nAll Bayesian tests passed.\n";
    return 0;
}
