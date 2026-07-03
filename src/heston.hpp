#pragma once
#include <algorithm>
#include <cmath>
#include <random>

namespace heston {

struct Params {
    double S0;     // precio inicial
    double v0;     // varianza inicial
    double r;      // tipo de interes
    double kappa;  // velocidad de reversion a la media
    double theta;  // varianza a largo plazo
    double xi;     // vol de la vol
    double rho;    // correlacion entre los dos brownianos
    double T;      // vencimiento
};

struct Result {
    double price;
    double std_error;
    long   neg_variance_count;   // cuantas veces la varianza se volvio negativa
};

// type: +1 call, -1 put.  scheme: 0 = Euler ingenuo, 1 = full truncation.
inline Result european_price(const Params& p, double K, int type,
                             long n_paths, int steps, int scheme,
                             std::mt19937_64& rng) {
    std::normal_distribution<double> N(0.0, 1.0);
    double dt = p.T / steps;
    double sqrt_dt = std::sqrt(dt);
    double disc = std::exp(-p.r * p.T);
    double rho_c = std::sqrt(1.0 - p.rho * p.rho);

    double sum = 0.0, sum_sq = 0.0;
    long neg_count = 0;

    for (long i = 0; i < n_paths; ++i) {
        double S = p.S0, v = p.v0;
        for (int s = 0; s < steps; ++s) {
            // dos normales correladas (rho)
            double z1 = N(rng);
            double z2 = p.rho * z1 + rho_c * N(rng);

            // full truncation usa max(v,0); el ingenuo usa v tal cual
            double v_use = (scheme == 1) ? std::max(v, 0.0) : v;
            double sqrt_v = std::sqrt(v_use);   // si v_use<0 (ingenuo) -> NaN

            // precio: log-Euler, mantiene S>0
            S *= std::exp((p.r - 0.5 * v_use) * dt + sqrt_v * sqrt_dt * z1);
            // varianza: proceso CIR
            v += p.kappa * (p.theta - v_use) * dt + p.xi * sqrt_v * sqrt_dt * z2;

            if (v < 0.0) neg_count++;
        }
        double payoff = (type == +1) ? std::max(S - K, 0.0) : std::max(K - S, 0.0);
        double d = disc * payoff;
        sum += d; sum_sq += d * d;
    }
    double mean = sum / n_paths;
    double var = sum_sq / n_paths - mean * mean;
    return { mean, std::sqrt(var / n_paths), neg_count };
}

} // namespace heston 