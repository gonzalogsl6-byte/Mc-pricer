#pragma once
#include <algorithm>
#include <cmath>
#include <random>
#include "black_scholes.hpp"
#include "monte_carlo.hpp"

namespace greeks {

// Densidad normal estandar (1/sqrt(2*pi) precalculado para no depender de M_PI).
inline double norm_pdf(double x) {
    static const double inv_sqrt_2pi = 0.3989422804014327;
    return inv_sqrt_2pi * std::exp(-0.5 * x * x);
}

inline double d1(double S0, double K, double r, double sigma, double T) {
    return (std::log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * std::sqrt(T));
}

// ---- Greeks analiticos (la referencia) ----
inline double bs_delta(double S0, double K, double r, double sigma, double T, int type) {
    double D = bs::norm_cdf(d1(S0, K, r, sigma, T));
    return (type == +1) ? D : D - 1.0;          // call: N(d1);  put: N(d1)-1
}
inline double bs_vega(double S0, double K, double r, double sigma, double T) {
    return S0 * norm_pdf(d1(S0, K, r, sigma, T)) * std::sqrt(T);
}

// ---- Estimadores de Monte Carlo (estimacion + error estandar) ----
struct GreekResult { double estimate; double std_error; };

inline GreekResult mean_se(double sum, double sum_sq, long n) {
    double mean = sum / n;
    double var  = sum_sq / n - mean * mean;
    return { mean, std::sqrt(var / n) };
}

// Pathwise Delta: derivamos el payoff.  d(payoff)/dS0 = indicador * S_T / S0
inline GreekResult pathwise_delta(double S0, double K, double r, double sigma, double T,
                                  int type, long n, std::mt19937_64& rng) {
    std::normal_distribution<double> Z(0.0, 1.0);
    double disc = std::exp(-r * T), sum = 0.0, sum_sq = 0.0;
    for (long i = 0; i < n; ++i) {
        double z = Z(rng);
        double ST = mc::gbm_terminal(S0, r, sigma, T, z);
        double ind = (type == +1) ? (ST > K ? 1.0 : 0.0) : (ST < K ? -1.0 : 0.0);
        double est = disc * ind * ST / S0;
        sum += est; sum_sq += est * est;
    }
    return mean_se(sum, sum_sq, n);
}

// Likelihood-ratio Delta: peso = Z / (S0 * sigma * sqrt(T))
inline GreekResult lr_delta(double S0, double K, double r, double sigma, double T,
                            int type, long n, std::mt19937_64& rng) {
    std::normal_distribution<double> Z(0.0, 1.0);
    double disc = std::exp(-r * T), sqrtT = std::sqrt(T), sum = 0.0, sum_sq = 0.0;
    for (long i = 0; i < n; ++i) {
        double z = Z(rng);
        double ST = mc::gbm_terminal(S0, r, sigma, T, z);
        double payoff = (type == +1) ? std::max(ST - K, 0.0) : std::max(K - ST, 0.0);
        double est = disc * payoff * (z / (S0 * sigma * sqrtT));
        sum += est; sum_sq += est * est;
    }
    return mean_se(sum, sum_sq, n);
}

// Pathwise Vega:  dS_T/dsigma = S_T * (sqrt(T)*Z - sigma*T)
inline GreekResult pathwise_vega(double S0, double K, double r, double sigma, double T,
                                 int type, long n, std::mt19937_64& rng) {
    std::normal_distribution<double> Z(0.0, 1.0);
    double disc = std::exp(-r * T), sqrtT = std::sqrt(T), sum = 0.0, sum_sq = 0.0;
    for (long i = 0; i < n; ++i) {
        double z = Z(rng);
        double ST = mc::gbm_terminal(S0, r, sigma, T, z);
        double dST = ST * (sqrtT * z - sigma * T);
        double dpayoff = (type == +1) ? (ST > K ? 1.0 : 0.0) * dST
                                       : (ST < K ? -1.0 : 0.0) * dST;
        double est = disc * dpayoff;
        sum += est; sum_sq += est * est;
    }
    return mean_se(sum, sum_sq, n);
}

// Likelihood-ratio Vega:  peso = (Z^2 - 1)/sigma - sqrt(T)*Z
inline GreekResult lr_vega(double S0, double K, double r, double sigma, double T,
                           int type, long n, std::mt19937_64& rng) {
    std::normal_distribution<double> Z(0.0, 1.0);
    double disc = std::exp(-r * T), sqrtT = std::sqrt(T), sum = 0.0, sum_sq = 0.0;
    for (long i = 0; i < n; ++i) {
        double z = Z(rng);
        double ST = mc::gbm_terminal(S0, r, sigma, T, z);
        double payoff = (type == +1) ? std::max(ST - K, 0.0) : std::max(K - ST, 0.0);
        double est = disc * payoff * ((z * z - 1.0) / sigma - sqrtT * z);
        sum += est; sum_sq += est * est;
    }
    return mean_se(sum, sum_sq, n);
}

// ---- Diferencias finitas (usando los MISMOS numeros aleatorios: common random numbers) ----
inline double price_with_seed(double S0, double K, double r, double sigma, double T,
                              int type, long n, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> Z(0.0, 1.0);
    double disc = std::exp(-r * T), sum = 0.0;
    for (long i = 0; i < n; ++i) {
        double ST = mc::gbm_terminal(S0, r, sigma, T, Z(rng));
        sum += disc * ((type == +1) ? std::max(ST - K, 0.0) : std::max(K - ST, 0.0));
    }
    return sum / n;
}
inline double fd_delta(double S0, double K, double r, double sigma, double T,
                       int type, long n, unsigned seed, double h = 0.01) {
    double up = price_with_seed(S0 + h, K, r, sigma, T, type, n, seed);
    double dn = price_with_seed(S0 - h, K, r, sigma, T, type, n, seed);
    return (up - dn) / (2.0 * h);
}
inline double fd_vega(double S0, double K, double r, double sigma, double T,
                      int type, long n, unsigned seed, double h = 0.001) {
    double up = price_with_seed(S0, K, r, sigma + h, T, type, n, seed);
    double dn = price_with_seed(S0, K, r, sigma - h, T, type, n, seed);
    return (up - dn) / (2.0 * h);
}

} // namespace greeks
