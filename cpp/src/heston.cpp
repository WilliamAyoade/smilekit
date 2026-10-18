#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "smilekit/smilekit.hpp"

namespace smilekit {

cd heston_cf(cd u, double tau, const HestonParams& p) {
  return heston_cf_t<cd>(u, tau, p.kappa, p.theta, p.sigma, p.rho, p.v0);
}

void heston_cumulants(double tau, const HestonParams& p, double& c1, double& c2) {
  // ln phi(h) = i c1 h - c2 h^2 / 2 + O(h^3); symmetric differences cancel the odd/even terms.
  const double h = 1e-3;
  const cd lp = std::log(heston_cf(cd(h, 0.0), tau, p));
  const cd lm = std::log(heston_cf(cd(-h, 0.0), tau, p));
  c1 = (lp - lm).imag() / (2.0 * h);
  c2 = -(lp + lm).real() / (h * h);
  if (!(c2 > 0.0) || !std::isfinite(c2)) c2 = std::max(p.v0, p.theta) * tau;
}

namespace {

// COS coefficient of the put payoff K (1 - e^y)^+ on [a, b] for frequency index k,
// with y = ln(F_T / K) and the truncation range shifted by x = ln(F / K).
inline double put_coeff(int k, double a, double b) {
  const double d = std::min(0.0, b);
  if (a >= d) return 0.0;
  const double w = b - a;
  const double u = k * M_PI / w;
  const double ed = std::exp(d), ea = std::exp(a);
  const double c = std::cos(u * (d - a)), s = std::sin(u * (d - a));
  const double chi = (c * ed - ea + u * s * ed) / (1.0 + u * u);
  const double psi = (k == 0) ? (d - a) : s / u;
  return 2.0 / w * (psi - chi);
}

struct CosRange {
  double a, b;
};

// Fang-Oosterlee range c1 +- L sqrt(c2 + sqrt(c4)); c4 from the even part of
// ln phi: E(h) = -(ln phi(h) + ln phi(-h)) = c2 h^2 - c4 h^4 / 12 + O(h^6).
CosRange cos_range(double T, const HestonParams& p, double L) {
  double c1, c2;
  heston_cumulants(T, p, c1, c2);
  auto E = [&](double h) {
    return -(std::log(heston_cf(cd(h, 0.0), T, p)) + std::log(heston_cf(cd(-h, 0.0), T, p))).real();
  };
  const double h1 = 0.05, h2 = 0.1;
  double c4 = 12.0 * (E(h1) / (h1 * h1) - E(h2) / (h2 * h2)) / (h2 * h2 - h1 * h1);
  if (!std::isfinite(c4)) c4 = 0.0;
  const double half = L * std::sqrt(c2 + std::sqrt(std::fabs(c4)));
  return {c1 - half, c1 + half};
}

}  // namespace

std::vector<double> heston_cos(double F, const std::vector<double>& K, double T, double DF,
                               const HestonParams& p, const std::vector<bool>& call, int N,
                               double L) {
  const auto r = cos_range(T, p, L);
  const double w = r.b - r.a;
  std::vector<double> R(N);
  for (int k = 0; k < N; ++k) {
    const double u = k * M_PI / w;
    R[k] = (heston_cf(cd(u, 0.0), T, p) * std::exp(cd(0.0, -u * r.a))).real();
  }
  R[0] *= 0.5;
  std::vector<double> out(K.size());
  for (size_t j = 0; j < K.size(); ++j) {
    const double x = std::log(F / K[j]);
    double s = 0.0;
    for (int k = 0; k < N; ++k) s += R[k] * put_coeff(k, x + r.a, x + r.b);
    const double put = DF * K[j] * s;
    out[j] = call[j] ? put + DF * (F - K[j]) : put;
  }
  return out;
}

void heston_cos_grad(double F, const std::vector<double>& K, double T, double DF,
                     const HestonParams& p, const std::vector<bool>& call, int N, double L,
                     std::vector<double>& price, std::vector<double>& grad) {
  const auto r = cos_range(T, p, L);
  const double w = r.b - r.a;
  const CD5 kap = CD5::seed(p.kappa, 0), th = CD5::seed(p.theta, 1), sg = CD5::seed(p.sigma, 2),
            rh = CD5::seed(p.rho, 3), v0 = CD5::seed(p.v0, 4);
  std::vector<double> R(N), dR(N * 5);
  for (int k = 0; k < N; ++k) {
    const double u = k * M_PI / w;
    const CD5 phi = heston_cf_t<CD5>(cd(u, 0.0), T, kap, th, sg, rh, v0);
    const cd sh = std::exp(cd(0.0, -u * r.a));
    const double half = (k == 0) ? 0.5 : 1.0;
    R[k] = half * (phi.v * sh).real();
    for (int i = 0; i < 5; ++i) dR[k * 5 + i] = half * (phi.d[i] * sh).real();
  }
  price.assign(K.size(), 0.0);
  grad.assign(K.size() * 5, 0.0);
  for (size_t j = 0; j < K.size(); ++j) {
    const double x = std::log(F / K[j]);
    double s = 0.0, g[5] = {0, 0, 0, 0, 0};
    for (int k = 0; k < N; ++k) {
      const double c = put_coeff(k, x + r.a, x + r.b);
      s += R[k] * c;
      for (int i = 0; i < 5; ++i) g[i] += dR[k * 5 + i] * c;
    }
    const double scale = DF * K[j];
    price[j] = scale * s + (call[j] ? DF * (F - K[j]) : 0.0);
    for (int i = 0; i < 5; ++i) grad[j * 5 + i] = scale * g[i];
  }
}

namespace {

void fft_inplace(std::vector<cd>& a) {
  const size_t n = a.size();
  if (n & (n - 1)) throw std::invalid_argument("FFT size must be a power of two");
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (size_t len = 2; len <= n; len <<= 1) {
    const double ang = -2.0 * M_PI / static_cast<double>(len);
    const cd wl(std::cos(ang), std::sin(ang));
    for (size_t i = 0; i < n; i += len) {
      cd w(1.0, 0.0);
      for (size_t j = 0; j < len / 2; ++j) {
        const cd u = a[i + j], v = a[i + j + len / 2] * w;
        a[i + j] = u + v;
        a[i + j + len / 2] = u - v;
        w *= wl;
      }
    }
  }
}

}  // namespace

std::vector<double> heston_fft(double F, const std::vector<double>& K, double T, double DF,
                               const HestonParams& p, const std::vector<bool>& call, int N,
                               double eta, double alpha) {
  // Normalised forward F = 1: call value c(k) at log-strike k = ln(K/F).
  const double lambda = 2.0 * M_PI / (N * eta);
  const double b = 0.5 * N * lambda;
  const cd I(0.0, 1.0);
  std::vector<cd> x(N);
  for (int j = 0; j < N; ++j) {
    const double v = j * eta;
    const cd u = cd(v, -(alpha + 1.0));
    const cd psi = heston_cf(u, T, p) / (alpha * alpha + alpha - v * v + I * (2.0 * alpha + 1.0) * v);
    const double simpson = (3.0 + ((j % 2) ? 1.0 : -1.0) - (j == 0 ? 1.0 : 0.0)) / 3.0;
    x[j] = std::exp(I * b * v) * psi * eta * simpson;
  }
  fft_inplace(x);
  std::vector<double> out(K.size());
  for (size_t i = 0; i < K.size(); ++i) {
    const double k = std::log(K[i] / F);
    const double pos = (k + b) / lambda;
    const int m = static_cast<int>(std::floor(pos));
    if (m < 1 || m + 2 >= N) throw std::out_of_range("strike outside FFT grid");
    const double t = pos - m;
    auto cval = [&](int mm) {
      const double km = -b + lambda * mm;
      return std::exp(-alpha * km) / M_PI * x[mm].real();
    };
    // 4-point Lagrange interpolation on the log-strike grid.
    const double c = -t * (t - 1) * (t - 2) / 6.0 * cval(m - 1) + (t + 1) * (t - 1) * (t - 2) / 2.0 * cval(m) -
                     (t + 1) * t * (t - 2) / 2.0 * cval(m + 1) + (t + 1) * t * (t - 1) / 6.0 * cval(m + 2);
    const double callv = DF * F * c;
    out[i] = call[i] ? callv : callv - DF * (F - K[i]);
  }
  return out;
}

}  // namespace smilekit
