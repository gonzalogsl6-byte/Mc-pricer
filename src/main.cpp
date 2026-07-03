#include <cmath>
#include <cstdio>
#include <random>
#include "black_scholes.hpp"
#include "monte_carlo.hpp"
#include "greeks.hpp"
#include "heston.hpp"

int main() {
    double S0 = 100.0, K = 100.0, r = 0.05, sigma = 0.20, T = 1.0;
    long n = 1'000'000;
    int CALL = +1;

    std::printf("=== FASE 1: PRECIO ===\n");
    {
        double bs_c = bs::call_price(S0, K, r, sigma, T);
        std::mt19937_64 rng(42);
        mc::Result mc_c = mc::european_price(S0, K, r, sigma, T, CALL, n, rng);
        double half = 1.96 * mc_c.std_error;
        std::printf("Call  BS=%.4f  MC=%.4f +/- %.4f  %s\n\n",
                    bs_c, mc_c.price, half,
                    std::fabs(bs_c - mc_c.price) <= half ? "PASS" : "FAIL");
    }

    std::printf("=== FASE 2: GREEKS (call) ===\n");
    {
        std::mt19937_64 a(7), b(7);
        std::printf("Delta  analytic=%.4f  pathwise=%.4f  LR=%.4f  FD=%.4f\n",
            greeks::bs_delta(S0,K,r,sigma,T,CALL),
            greeks::pathwise_delta(S0,K,r,sigma,T,CALL,n,a).estimate,
            greeks::lr_delta(S0,K,r,sigma,T,CALL,n,b).estimate,
            greeks::fd_delta(S0,K,r,sigma,T,CALL,n,7));
        std::mt19937_64 c(7), d(7);
        std::printf("Vega   analytic=%.4f  pathwise=%.4f  LR=%.4f  FD=%.4f\n\n",
            greeks::bs_vega(S0,K,r,sigma,T),
            greeks::pathwise_vega(S0,K,r,sigma,T,CALL,n,c).estimate,
            greeks::lr_vega(S0,K,r,sigma,T,CALL,n,d).estimate,
            greeks::fd_vega(S0,K,r,sigma,T,CALL,n,7));
    }

    std::printf("=== FASE 3: HESTON ===\n");
    long n_h = 100000;   // menos caminos porque cada uno tiene 'steps' pasos
    int steps = 100;

    // (a) Validacion: xi=0 y v0=theta=sigma^2 => Heston se reduce a Black-Scholes.
    {
        heston::Params p{S0, sigma*sigma, r, 1.0, sigma*sigma, 0.0, -0.7, T};
        std::mt19937_64 rng(123);
        heston::Result res = heston::european_price(p, K, CALL, n_h, steps, 1, rng);
        double bs_c = bs::call_price(S0, K, r, sigma, T);
        double half = 1.96 * res.std_error;
        std::printf("Validacion (xi=0 -> debe igualar BS):\n  BS=%.4f  Heston=%.4f +/- %.4f  %s\n\n",
                    bs_c, res.price, half,
                    std::fabs(bs_c - res.price) <= half ? "PASS" : "FAIL");
    }

    // (b) Parametros realistas que violan la condicion de Feller (2*kappa*theta < xi^2):
    //     la varianza toca cero. Comparamos Euler ingenuo vs full truncation.
    {
        heston::Params p{S0, 0.04, r, 1.0, 0.04, 0.5, -0.7, T}; // 0.08 < 0.25
        std::mt19937_64 rngA(123), rngB(123);
        heston::Result naive = heston::european_price(p, K, CALL, n_h, steps, 0, rngA);
        heston::Result ft    = heston::european_price(p, K, CALL, n_h, steps, 1, rngB);
        std::printf("Parametros realistas (la varianza toca cero):\n");
        std::printf("  Euler ingenuo:    precio=%8.4f   (varianzas negativas: %ld)\n",
                    naive.price, naive.neg_variance_count);
        std::printf("  Full truncation:  precio=%8.4f   (varianzas negativas: %ld, gestionadas)\n",
                    ft.price, ft.neg_variance_count);
    }
    return 0;
} 