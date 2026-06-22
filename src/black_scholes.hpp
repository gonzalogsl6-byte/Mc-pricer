#pragma once
#include <cmath>

// Closed-form Black-Scholes prices. This is the "ground truth"
// we validate the Monte Carlo simulation against.
namespace bs {

// Standard normal cumulative distribution function N(x).
inline double norm_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

// European option price. type = +1 for a call, -1 for a put.
inline double price(double S0, double K, double r,
                    double sigma, double T, int type) {
    double sqrtT = std::sqrt(T);
    double d1 = (std::log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrtT);
    double d2 = d1 - sigma * sqrtT;
    double disc = std::exp(-r * T);
    if (type == +1)  // call
        return S0 * norm_cdf(d1) - K * disc * norm_cdf(d2);
    else             // put
        return K * disc * norm_cdf(-d2) - S0 * norm_cdf(-d1);
}

inline double call_price(double S0, double K, double r, double sigma, double T) {
    return price(S0, K, r, sigma, T, +1);
}
inline double put_price(double S0, double K, double r, double sigma, double T) {
    return price(S0, K, r, sigma, T, -1);
}

} // namespace bs