#pragma once
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace mc {

// A Monte Carlo result: the price estimate and its standard error
// (how uncertain that estimate is). The standard error is what lets
// us build a confidence interval and check it contains the true price.
struct Result {
    double price;
    double std_error;
};

// Exact terminal value of geometric Brownian motion at time T:
//   S_T = S0 * exp( (r - 0.5*sigma^2)*T + sigma*sqrt(T)*Z ),  Z ~ N(0,1).
// European payoffs depend only on S_T, so we sample it directly (no time-stepping).
inline double gbm_terminal(double S0, double r, double sigma, double T, double Z) {
    return S0 * std::exp((r - 0.5 * sigma * sigma) * T + sigma * std::sqrt(T) * Z);
}

// One Euler-Maruyama path of GBM. Not needed for European options, but
// we'll reuse it later for path-dependent options and convergence studies.
inline std::vector<double> gbm_path_euler(double S0, double r, double sigma,
                                          double T, int steps,
                                          std::mt19937_64& rng) {
    std::normal_distribution<double> Z(0.0, 1.0);
    double dt = T / steps;
    double sqrt_dt = std::sqrt(dt);
    std::vector<double> path(steps + 1);
    path[0] = S0;
    for (int i = 0; i < steps; ++i) {
        double dW = sqrt_dt * Z(rng);
        path[i + 1] = path[i] + r * path[i] * dt + sigma * path[i] * dW;
    }
    return path;
}

// Monte Carlo price of a European call (type=+1) or put (type=-1).
inline Result european_price(double S0, double K, double r, double sigma, double T,
                             int type, long n_paths, std::mt19937_64& rng) {
    std::normal_distribution<double> Z(0.0, 1.0);
    double disc = std::exp(-r * T);

    double sum = 0.0, sum_sq = 0.0;
    for (long i = 0; i < n_paths; ++i) {
        double ST = gbm_terminal(S0, r, sigma, T, Z(rng));
        double payoff = (type == +1) ? std::max(ST - K, 0.0)
                                     : std::max(K - ST, 0.0);
        double discounted = disc * payoff;
        sum    += discounted;
        sum_sq += discounted * discounted;
    }
    double mean = sum / n_paths;
    double variance = sum_sq / n_paths - mean * mean;   // variance of one sample
    double std_error = std::sqrt(variance / n_paths);   // error of the mean
    return { mean, std_error };
}

} // namespace mc