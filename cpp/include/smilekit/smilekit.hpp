#pragma once
#include <complex>
#include <cstdint>
#include <vector>

#include "cdual.hpp"

namespace smilekit {

// ---------------------------------------------------------------- Black-76
double norm_cdf(double x);
double norm_pdf(double x);
// DF * E[(F_T - K)^+] (call) or DF * E[(K - F_T)^+] (put) under lognormal F.
double b76_price(double F, double K, double T, double sigma, double DF, bool call);
double b76_vega(double F, double K, double T, double sigma, double DF);
double b76_delta(double F, double K, double T, double sigma, bool call);  // dV/dF / DF
// Implied vol by safeguarded Newton (on the OTM option) with a Brent fallback.
// Returns NaN if the price is outside the no-arbitrage bounds.
double implied_vol(double price, double F, double K, double T, double DF, bool call);

// ---------------------------------------------------------------- Heston
// Parameters in the order (kappa, theta, sigma, rho, v0). Dynamics of the forward:
//   dF = sqrt(v) F dW1,  dv = kappa (theta - v) dt + sigma sqrt(v) dW2,  d<W1,W2> = rho dt.
struct HestonParams {
  double kappa, theta, sigma, rho, v0;
};

// Characteristic function of X = ln(F_T / F_0) (Albrecher et al. "little trap" form).
// Templated so that Z = CD5 propagates exact parameter gradients.
template <class Z>
Z heston_cf_t(cd u, double tau, const Z& kappa, const Z& theta, const Z& sigma, const Z& rho,
              const Z& v0) {
  using std::exp;
  using std::log;
  using std::sqrt;
  const cd I(0.0, 1.0);
  const Z iu(I * u);
  const Z one(1.0);
  const Z beta = kappa - rho * sigma * iu;
  const Z s2 = sigma * sigma;
  const Z d = sqrt(beta * beta + s2 * (iu + Z(u * u)));
  const Z bm = beta - d;
  const Z g = bm / (beta + d);
  const Z e = exp(Z(-tau) * d);
  const Z C = kappa * theta / s2 * (bm * Z(tau) - Z(2.0) * log((one - g * e) / (one - g)));
  const Z D = bm / s2 * (one - e) / (one - g * e);
  return exp(C + D * v0);
}

cd heston_cf(cd u, double tau, const HestonParams& p);
// First two cumulants of X (numerically from the CF), used for the COS range.
void heston_cumulants(double tau, const HestonParams& p, double& c1, double& c2);

// COS method (Fang & Oosterlee 2008). Prices a strike chain for one maturity.
std::vector<double> heston_cos(double F, const std::vector<double>& K, double T, double DF,
                               const HestonParams& p, const std::vector<bool>& call, int N = 256,
                               double L = 12.0);
// Same, plus d price / d (kappa, theta, sigma, rho, v0) as an n x 5 row-major array.
void heston_cos_grad(double F, const std::vector<double>& K, double T, double DF,
                     const HestonParams& p, const std::vector<bool>& call, int N, double L,
                     std::vector<double>& price, std::vector<double>& grad);

// Carr & Madan (1999) FFT with Simpson weights; strikes are interpolated off the FFT grid.
std::vector<double> heston_fft(double F, const std::vector<double>& K, double T, double DF,
                               const HestonParams& p, const std::vector<bool>& call,
                               int N = 4096, double eta = 0.25, double alpha = 1.5);

// Andersen (2008) QE scheme with martingale correction. Antithetic pairs and a control
// variate on F_T (whose mean is known exactly) are optional.
struct MCResult {
  std::vector<double> price, stderr_, stderr_plain;
};
MCResult heston_mc(double F, const std::vector<double>& K, double T, double DF,
                   const HestonParams& p, const std::vector<bool>& call, int n_paths, int n_steps,
                   uint64_t seed, bool antithetic, bool control);

// Path-dependent payoffs with Brownian-bridge continuous-monitoring correction:
// down-and-out call (strike K, barrier H_down) and an up one-touch paying 1 at T if
// H_up is touched. call_ref > 0 enables a vanilla-call control variate.
struct ExoticResult {
  double doc, doc_se, ot, ot_se, call, call_se;
};
ExoticResult heston_exotics(double F, double T, double DF, const HestonParams& p, double K,
                            double H_down, double H_up, int n_paths, int n_steps, uint64_t seed,
                            double call_ref);
// Same payoffs under local volatility sigma_loc^2(t, k), k = ln(S/F), given on a grid
// (row-major nt x nk, bilinear interpolation, flat extrapolation).
ExoticResult lv_exotics(double F, double T, double DF, const std::vector<double>& t_grid,
                        const std::vector<double>& k_grid, const std::vector<double>& lvar,
                        double K, double H_down, double H_up, int n_paths, int n_steps,
                        uint64_t seed, double call_ref);
std::vector<double> lv_mc_vanilla(double F, double T, double DF, const std::vector<double>& t_grid,
                                  const std::vector<double>& k_grid,
                                  const std::vector<double>& lvar, const std::vector<double>& K,
                                  int n_paths, int n_steps, uint64_t seed);

// Levenberg-Marquardt calibration on residuals w_i (model_i - market_i) with analytic
// COS gradients. Parameters are mapped to an unconstrained space internally.
struct Quote {
  double T, K, F, DF;
  bool call;
  double price, w;
};
struct CalibResult {
  HestonParams p;
  double rmse;
  int iters, nfev;
  bool converged;
};
CalibResult heston_calibrate(const std::vector<Quote>& q, const HestonParams& x0, int max_iter = 200,
                             int N = 192, double L = 12.0);

}  // namespace smilekit
