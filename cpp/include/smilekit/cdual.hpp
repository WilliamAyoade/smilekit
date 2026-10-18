#pragma once
// Complex forward-mode dual number with a fixed 5-dimensional tangent.
// Evaluating the Heston characteristic function on CD5 inputs yields phi and its
// exact gradient with respect to the five model parameters in a single pass.
#include <array>
#include <complex>

namespace smilekit {

using cd = std::complex<double>;

struct CD5 {
  static constexpr int N = 5;
  cd v;
  std::array<cd, N> d;

  CD5() : v(0.0) { d.fill(cd(0.0)); }
  CD5(cd x) : v(x) { d.fill(cd(0.0)); }
  CD5(double x) : v(x) { d.fill(cd(0.0)); }
  static CD5 seed(double x, int i, double dx = 1.0) {
    CD5 r(x);
    r.d[i] = dx;
    return r;
  }

  friend CD5 operator+(const CD5& a, const CD5& b) {
    CD5 r(a.v + b.v);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i];
    return r;
  }
  friend CD5 operator-(const CD5& a, const CD5& b) {
    CD5 r(a.v - b.v);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] - b.d[i];
    return r;
  }
  friend CD5 operator-(const CD5& a) {
    CD5 r(-a.v);
    for (int i = 0; i < N; ++i) r.d[i] = -a.d[i];
    return r;
  }
  friend CD5 operator*(const CD5& a, const CD5& b) {
    CD5 r(a.v * b.v);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
    return r;
  }
  friend CD5 operator/(const CD5& a, const CD5& b) {
    CD5 r(a.v / b.v);
    const cd inv = 1.0 / b.v;
    for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) * inv;
    return r;
  }
  friend CD5 exp(const CD5& a) {
    CD5 r(std::exp(a.v));
    for (int i = 0; i < N; ++i) r.d[i] = r.v * a.d[i];
    return r;
  }
  friend CD5 log(const CD5& a) {
    CD5 r(std::log(a.v));
    const cd inv = 1.0 / a.v;
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * inv;
    return r;
  }
  friend CD5 sqrt(const CD5& a) {
    CD5 r(std::sqrt(a.v));
    const cd inv = 0.5 / r.v;
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * inv;
    return r;
  }
};

}  // namespace smilekit
