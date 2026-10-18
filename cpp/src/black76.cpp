#include <cmath>
#include <limits>

#include "smilekit/smilekit.hpp"

namespace smilekit {

static constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

double norm_cdf(double x) { return 0.5 * std::erfc(-x * M_SQRT1_2); }
double norm_pdf(double x) { return 0.3989422804014327 * std::exp(-0.5 * x * x); }

double b76_price(double F, double K, double T, double sigma, double DF, bool call) {
  if (T <= 0.0 || sigma <= 0.0) return DF * std::max(call ? F - K : K - F, 0.0);
  const double sd = sigma * std::sqrt(T);
  const double d1 = std::log(F / K) / sd + 0.5 * sd;
  const double d2 = d1 - sd;
  return call ? DF * (F * norm_cdf(d1) - K * norm_cdf(d2))
              : DF * (K * norm_cdf(-d2) - F * norm_cdf(-d1));
}

double b76_vega(double F, double K, double T, double sigma, double DF) {
  if (T <= 0.0 || sigma <= 0.0) return 0.0;
  const double sd = sigma * std::sqrt(T);
  const double d1 = std::log(F / K) / sd + 0.5 * sd;
  return DF * F * norm_pdf(d1) * std::sqrt(T);
}

double b76_delta(double F, double K, double T, double sigma, bool call) {
  if (T <= 0.0 || sigma <= 0.0) return call ? (F > K ? 1.0 : 0.0) : (F < K ? -1.0 : 0.0);
  const double sd = sigma * std::sqrt(T);
  const double d1 = std::log(F / K) / sd + 0.5 * sd;
  return call ? norm_cdf(d1) : norm_cdf(d1) - 1.0;
}

// Brent root finder on [a, b] for f(a) f(b) < 0.
template <class Fn>
static double brent(Fn f, double a, double b, double tol, int max_iter = 200) {
  double fa = f(a), fb = f(b);
  if (fa * fb > 0.0) return NaN;
  if (std::fabs(fa) < std::fabs(fb)) {
    std::swap(a, b);
    std::swap(fa, fb);
  }
  double c = a, fc = fa, d = b - a, e = d;
  for (int it = 0; it < max_iter; ++it) {
    if (fb == 0.0) return b;
    if (fa * fb > 0.0) {
      a = c;
      fa = fc;
      d = e = b - c;
    }
    if (std::fabs(fa) < std::fabs(fb)) {
      c = b; b = a; a = c;
      fc = fb; fb = fa; fa = fc;
    }
    const double m = 0.5 * (a - b);
    const double t = 2.0 * std::numeric_limits<double>::epsilon() * std::fabs(b) + tol;
    if (std::fabs(m) <= t) return b;
    if (std::fabs(e) < t || std::fabs(fc) <= std::fabs(fb)) {
      d = e = m;
    } else {
      double s = fb / fc, p, q;
      if (c == a) {
        p = 2.0 * m * s;
        q = 1.0 - s;
      } else {
        const double r = fb / fa;
        q = fc / fa;
        p = s * (2.0 * m * q * (q - r) - (b - c) * (r - 1.0));
        q = (q - 1.0) * (r - 1.0) * (s - 1.0);
      }
      if (p > 0.0) q = -q; else p = -p;
      if (2.0 * p < std::min(3.0 * m * q - std::fabs(t * q), std::fabs(e * q))) {
        e = d;
        d = p / q;
      } else {
        d = e = m;
      }
    }
    c = b;
    fc = fb;
    b += std::fabs(d) > t ? d : (m > 0 ? t : -t);
    fb = f(b);
  }
  return b;
}

double implied_vol(double price, double F, double K, double T, double DF, bool call) {
  if (!(price >= 0.0) || T <= 0.0 || F <= 0.0 || K <= 0.0 || DF <= 0.0) return NaN;
  double p = price / DF;
  // Work with the out-of-the-money option; parity moves ITM prices across exactly.
  const bool otm_call = K >= F;
  if (call != otm_call) p += call ? -(F - K) : (F - K);
  const double upper = otm_call ? F : K;
  if (!(p > 0.0) || p >= upper) return NaN;

  const double x = std::log(F / K);
  auto f = [&](double s) { return b76_price(F, K, T, s, 1.0, otm_call) - p; };
  // Manaster-Koehler start: Newton is monotone from the vega maximum.
  double s = std::sqrt(2.0 * std::fabs(x) / T);
  if (s < 1e-3) s = std::sqrt(2.0 * M_PI / T) * p / F;
  s = std::min(std::max(s, 1e-4), 10.0);
  double lo = 1e-9, hi = 20.0;
  for (int it = 0; it < 100; ++it) {
    const double fs = f(s);
    if (fs == 0.0) return s;
    if (fs > 0.0) hi = std::min(hi, s); else lo = std::max(lo, s);
    const double vega = b76_vega(F, K, T, s, 1.0);
    double next = (vega > 0.0) ? s - fs / vega : 0.5 * (lo + hi);
    if (!(next >= lo && next <= hi)) next = 0.5 * (lo + hi);
    if (std::fabs(next - s) <= 4e-16 * s) return next;
    s = next;
  }
  return brent(f, 1e-9, 20.0, 1e-16);
}

}  // namespace smilekit
