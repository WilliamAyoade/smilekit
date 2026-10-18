// Native unit tests (run by ctest). Python-level tests live in tests/.
#include <cmath>
#include <cstdio>

#include "smilekit/smilekit.hpp"

using namespace smilekit;

static int failures = 0;
#define CHECK(cond, ...)                         \
  do {                                           \
    if (!(cond)) {                               \
      ++failures;                                \
      std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                  \
      std::printf("\n");                         \
    }                                            \
  } while (0)

int main() {
  // Fang & Oosterlee (2008), Table 4: reference 5.785155450.
  const HestonParams fo{1.5768, 0.0398, 0.5751, -0.5711, 0.0175};
  const double ref = 5.785155450;
  auto cos = heston_cos(100.0, {100.0}, 1.0, 1.0, fo, {true}, 256, 12.0);
  CHECK(std::fabs(cos[0] - ref) < 1e-7, "COS %.10f vs %.10f", cos[0], ref);
  auto fft = heston_fft(100.0, {100.0}, 1.0, 1.0, fo, {true});
  CHECK(std::fabs(fft[0] - ref) < 1e-3, "FFT %.10f vs %.10f", fft[0], ref);

  // Implied-vol round trip.
  double worst = 0.0;
  for (double K : {50.0, 80.0, 95.0, 100.0, 105.0, 130.0, 200.0})
    for (double T : {0.01, 0.1, 1.0, 3.0})
      for (double s : {0.05, 0.3, 0.8, 1.5})
        for (bool c : {true, false}) {
          const double p = b76_price(100.0, K, T, s, 0.98, c);
          const double intrinsic = 0.98 * std::max(c ? 100.0 - K : K - 100.0, 0.0);
          if (p - intrinsic < 1e-12) continue;  // no time value left: IV undefined
          const double iv = implied_vol(p, 100.0, K, T, 0.98, c);
          worst = std::max(worst, std::fabs(b76_price(100.0, K, T, iv, 0.98, c) - p));
        }
  CHECK(worst < 1e-10, "IV round trip worst price error %.3e", worst);

  // Put-call parity of the COS engine.
  auto c = heston_cos(100.0, {90.0}, 0.5, 0.97, fo, {true});
  auto p = heston_cos(100.0, {90.0}, 0.5, 0.97, fo, {false});
  CHECK(std::fabs(c[0] - p[0] - 0.97 * 10.0) < 1e-12, "parity");

  // Analytic gradient vs central finite difference.
  std::vector<double> pr, gr;
  heston_cos_grad(100.0, {110.0}, 0.7, 1.0, fo, {true}, 256, 12.0, pr, gr);
  double* fp[5];
  HestonParams q = fo;
  fp[0] = &q.kappa; fp[1] = &q.theta; fp[2] = &q.sigma; fp[3] = &q.rho; fp[4] = &q.v0;
  for (int i = 0; i < 5; ++i) {
    const double h = 1e-6, x = *fp[i];
    *fp[i] = x + h;
    const double up = heston_cos(100.0, {110.0}, 0.7, 1.0, q, {true}, 256, 12.0)[0];
    *fp[i] = x - h;
    const double dn = heston_cos(100.0, {110.0}, 0.7, 1.0, q, {true}, 256, 12.0)[0];
    *fp[i] = x;
    const double fd = (up - dn) / (2 * h);
    CHECK(std::fabs(fd - gr[i]) < 1e-4 * std::max(1.0, std::fabs(fd)), "grad %d: %g vs %g", i,
          gr[i], fd);
  }

  // Monte Carlo agrees with COS within 3 standard errors.
  auto mc = heston_mc(100.0, {100.0}, 1.0, 1.0, fo, {true}, 200000, 50, 1, true, true);
  CHECK(std::fabs(mc.price[0] - ref) < 3 * mc.stderr_[0], "MC %.5f +- %.5f", mc.price[0],
        mc.stderr_[0]);

  std::printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
  return failures ? 1 : 0;
}
