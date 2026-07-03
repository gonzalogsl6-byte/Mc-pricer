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
// --- Reduccion de varianza (Fase 4) ---

// Variables antiteticas: por cada Z usamos +Z y -Z. n_pairs pares = 2*n_pairs evaluaciones.
inline Result european_price_antithetic(double S0, double K, double r, double sigma, double T,
                                        int type, long n_pairs, std::mt19937_64& rng) {
    std::normal_distribution<double> Z(0.0, 1.0);
    double disc = std::exp(-r * T), sum = 0.0, sum_sq = 0.0;
    for (long i = 0; i < n_pairs; ++i) {
        double z = Z(rng);
        double st1 = gbm_terminal(S0, r, sigma, T,  z);
        double st2 = gbm_terminal(S0, r, sigma, T, -z);
        double p1 = (type == +1) ? std::max(st1 - K, 0.0) : std::max(K - st1, 0.0);
        double p2 = (type == +1) ? std::max(st2 - K, 0.0) : std::max(K - st2, 0.0);
        double s = disc * 0.5 * (p1 + p2);   // una muestra antitetica
        sum += s; sum_sq += s * s;
    }
    double mean = sum / n_pairs;
    double var = sum_sq / n_pairs - mean * mean;
    return { mean, std::sqrt(var / n_pairs) };
}

// Variable de control: usamos disc*S_T, cuya media exacta es S0.
// Estimamos el coeficiente beta con un pilotaje y lo aplicamos en la corrida principal.
inline Result european_price_control(double S0, double K, double r, double sigma, double T,
                                     int type, long n, std::mt19937_64& rng) {
    std::normal_distribution<double> Z(0.0, 1.0);
    double disc = std::exp(-r * T);
    double EX = S0;  // E[disc * S_T] = S0

    long n_pilot = std::min<long>(n / 10, 50000);
    double sY = 0, sX = 0, sXY = 0, sXX = 0;
    for (long i = 0; i < n_pilot; ++i) {
        double ST = gbm_terminal(S0, r, sigma, T, Z(rng));
        double Y = disc * ((type == +1) ? std::max(ST - K, 0.0) : std::max(K - ST, 0.0));
        double X = disc * ST;
        sY += Y; sX += X; sXY += X * Y; sXX += X * X;
    }
    double covXY = sXY / n_pilot - (sX / n_pilot) * (sY / n_pilot);
    double varX  = sXX / n_pilot - (sX / n_pilot) * (sX / n_pilot);
    double beta = covXY / varX;

    double sum = 0.0, sum_sq = 0.0;
    for (long i = 0; i < n; ++i) {
        double ST = gbm_terminal(S0, r, sigma, T, Z(rng));
        double Y = disc * ((type == +1) ? std::max(ST - K, 0.0) : std::max(K - ST, 0.0));
        double X = disc * ST;
        double est = Y - beta * (X - EX);
        sum += est; sum_sq += est * est;
    }
    double mean = sum / n;
    double var = sum_sq / n - mean * mean;
    return { mean, std::sqrt(var / n) };
}
} // namespace mc