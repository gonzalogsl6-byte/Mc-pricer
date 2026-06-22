#include <cmath>
#include <cstdio>
#include <random>
#include "black_scholes.hpp"
#include "monte_carlo.hpp"
#include "greeks.hpp"

int main() {
    double S0 = 100.0, K = 100.0, r = 0.05, sigma = 0.20, T = 1.0;
    long n = 1'000'000;
    int CALL = +1;

    std::printf("Parameters: S0=%.1f K=%.1f r=%.2f sigma=%.2f T=%.1f paths=%ld\n\n",
                S0, K, r, sigma, T, n);

    // Precio (repaso Fase 1)
    {
        double bs_c = bs::call_price(S0, K, r, sigma, T);
        std::mt19937_64 rng(42);
        mc::Result mc_c = mc::european_price(S0, K, r, sigma, T, CALL, n, rng);
        double half = 1.96 * mc_c.std_error;
        std::printf("PRICE  Call:  BS = %8.4f   MC = %8.4f +/- %.4f   %s\n\n",
                    bs_c, mc_c.price, half,
                    std::fabs(bs_c - mc_c.price) <= half ? "PASS" : "FAIL");
    }

    // Delta (call)
    {
        double a = greeks::bs_delta(S0, K, r, sigma, T, CALL);
        std::mt19937_64 r1(7), r2(7);
        auto pw = greeks::pathwise_delta(S0, K, r, sigma, T, CALL, n, r1);
        auto lr = greeks::lr_delta      (S0, K, r, sigma, T, CALL, n, r2);
        double fd = greeks::fd_delta    (S0, K, r, sigma, T, CALL, n, 7);
        std::printf("DELTA (call)  analytic = %.4f\n", a);
        std::printf("   pathwise          = %.4f +/- %.4f\n", pw.estimate, 1.96*pw.std_error);
        std::printf("   likelihood-ratio  = %.4f +/- %.4f\n", lr.estimate, 1.96*lr.std_error);
        std::printf("   finite-difference = %.4f\n\n", fd);
    }

    // Vega (call)
    {
        double a = greeks::bs_vega(S0, K, r, sigma, T);
        std::mt19937_64 r1(7), r2(7);
        auto pw = greeks::pathwise_vega(S0, K, r, sigma, T, CALL, n, r1);
        auto lr = greeks::lr_vega      (S0, K, r, sigma, T, CALL, n, r2);
        double fd = greeks::fd_vega    (S0, K, r, sigma, T, CALL, n, 7);
        std::printf("VEGA (call)   analytic = %.4f\n", a);
        std::printf("   pathwise          = %.4f +/- %.4f\n", pw.estimate, 1.96*pw.std_error);
        std::printf("   likelihood-ratio  = %.4f +/- %.4f\n", lr.estimate, 1.96*lr.std_error);
        std::printf("   finite-difference = %.4f\n", fd);
    }
    return 0;
}
