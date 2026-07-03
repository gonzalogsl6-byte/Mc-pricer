#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <random>
#include <utility>
#include "black_scholes.hpp"
#include "monte_carlo.hpp"

namespace py = pybind11;

static std::pair<double,double> price_plain(double S0,double K,double r,double sigma,double T,
                                            int type,long n,unsigned seed){
    std::mt19937_64 rng(seed);
    auto res = mc::european_price(S0,K,r,sigma,T,type,n,rng);
    return {res.price, res.std_error};
}
static std::pair<double,double> price_antithetic(double S0,double K,double r,double sigma,double T,
                                                 int type,long n_pairs,unsigned seed){
    std::mt19937_64 rng(seed);
    auto res = mc::european_price_antithetic(S0,K,r,sigma,T,type,n_pairs,rng);
    return {res.price, res.std_error};
}
static std::pair<double,double> price_control(double S0,double K,double r,double sigma,double T,
                                              int type,long n,unsigned seed){
    std::mt19937_64 rng(seed);
    auto res = mc::european_price_control(S0,K,r,sigma,T,type,n,rng);
    return {res.price, res.std_error};
}

PYBIND11_MODULE(mc_cpp, m) {
    m.doc() = "Nucleo de valoracion Monte Carlo (C++)";
    m.def("bs_call", &bs::call_price);
    m.def("bs_put",  &bs::put_price);
    m.def("price_plain", &price_plain,
          py::arg("S0"),py::arg("K"),py::arg("r"),py::arg("sigma"),py::arg("T"),
          py::arg("type"),py::arg("n"),py::arg("seed"));
    m.def("price_antithetic", &price_antithetic,
          py::arg("S0"),py::arg("K"),py::arg("r"),py::arg("sigma"),py::arg("T"),
          py::arg("type"),py::arg("n_pairs"),py::arg("seed"));
    m.def("price_control", &price_control,
          py::arg("S0"),py::arg("K"),py::arg("r"),py::arg("sigma"),py::arg("T"),
          py::arg("type"),py::arg("n"),py::arg("seed"));
}