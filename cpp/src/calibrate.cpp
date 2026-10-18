#include <algorithm>
#include <cmath>
#include <map>
#include <thread>

#include "smilekit/smilekit.hpp"

namespace smilekit {

namespace {

// Unconstrained q -> model parameters: exp for positives, tanh for rho.
constexpr double kLo[5] = {-6.9, -9.2, -6.9, -3.8, -9.2};
constexpr double kHi[5] = {3.9, 2.3, 3.0, 3.8, 2.3};

HestonParams to_params(const double q[5]) {
  return {std::exp(q[0]), std::exp(q[1]), std::exp(q[2]), std::tanh(q[3]), std::exp(q[4])};
}

void from_params(const HestonParams& p, double q[5]) {
  q[0] = std::log(p.kappa);
  q[1] = std::log(p.theta);
  q[2] = std::log(p.sigma);
  q[3] = std::atanh(std::clamp(p.rho, -0.998, 0.998));
  q[4] = std::log(p.v0);
  for (int i = 0; i < 5; ++i) q[i] = std::clamp(q[i], kLo[i], kHi[i]);
}

// Solve the 5x5 system A x = b by Gaussian elimination with partial pivoting.
bool solve5(double A[5][5], double b[5], double x[5]) {
  for (int c = 0; c < 5; ++c) {
    int piv = c;
    for (int r = c + 1; r < 5; ++r)
      if (std::fabs(A[r][c]) > std::fabs(A[piv][c])) piv = r;
    if (std::fabs(A[piv][c]) < 1e-300) return false;
    std::swap(A[c], A[piv]);
    std::swap(b[c], b[piv]);
    for (int r = c + 1; r < 5; ++r) {
      const double f = A[r][c] / A[c][c];
      for (int k = c; k < 5; ++k) A[r][k] -= f * A[c][k];
      b[r] -= f * b[c];
    }
  }
  for (int r = 4; r >= 0; --r) {
    double s = b[r];
    for (int k = r + 1; k < 5; ++k) s -= A[r][k] * x[k];
    x[r] = s / A[r][r];
  }
  return true;
}

struct Group {
  double T, F, DF;
  std::vector<size_t> idx;
  std::vector<double> K;
  std::vector<bool> call;
};

}  // namespace

CalibResult heston_calibrate(const std::vector<Quote>& q, const HestonParams& x0, int max_iter, int N,
                             double L) {
  std::map<std::pair<double, double>, Group> gmap;
  for (size_t i = 0; i < q.size(); ++i) {
    auto& g = gmap[{q[i].T, q[i].F}];
    g.T = q[i].T; g.F = q[i].F; g.DF = q[i].DF;
    g.idx.push_back(i);
    g.K.push_back(q[i].K);
    g.call.push_back(q[i].call);
  }
  const size_t n = q.size();
  std::vector<double> r(n), J(n * 5), rn(n), Jn(n * 5);
  std::vector<const Group*> groups;
  for (auto& kv : gmap) groups.push_back(&kv.second);
  const int nthreads = static_cast<int>(
      std::min<size_t>(groups.size(), std::max(1u, std::thread::hardware_concurrency())));
  int nfev = 0;

  auto eval = [&](const double qq[5], std::vector<double>& res, std::vector<double>& jac) {
    const HestonParams p = to_params(qq);
    const double dpdq[5] = {p.kappa, p.theta, p.sigma, 1.0 - p.rho * p.rho, p.v0};
    // Expiry groups write disjoint residual rows, so they are evaluated in parallel.
    auto work = [&](int t) {
      std::vector<double> pr, gr;
      for (size_t gi = t; gi < groups.size(); gi += nthreads) {
        const Group& g = *groups[gi];
        heston_cos_grad(g.F, g.K, g.T, g.DF, p, g.call, N, L, pr, gr);
        for (size_t j = 0; j < g.idx.size(); ++j) {
          const size_t i = g.idx[j];
          res[i] = q[i].w * (pr[j] - q[i].price);
          for (int k = 0; k < 5; ++k) jac[i * 5 + k] = q[i].w * gr[j * 5 + k] * dpdq[k];
        }
      }
    };
    if (nthreads > 1) {
      std::vector<std::thread> th;
      for (int t = 1; t < nthreads; ++t) th.emplace_back(work, t);
      work(0);
      for (auto& x : th) x.join();
    } else {
      work(0);
    }
    ++nfev;
    double c = 0;
    for (double v : res) c += v * v;
    return std::isfinite(c) ? 0.5 * c : INFINITY;
  };

  double qq[5], qn[5];
  from_params(x0, qq);
  double cost = eval(qq, r, J);
  double lambda = -1.0;
  int it = 0;
  bool converged = false;
  for (; it < max_iter; ++it) {
    double A[5][5] = {}, g[5] = {};
    for (size_t i = 0; i < n; ++i)
      for (int a = 0; a < 5; ++a) {
        g[a] += J[i * 5 + a] * r[i];
        for (int b = 0; b < 5; ++b) A[a][b] += J[i * 5 + a] * J[i * 5 + b];
      }
    if (lambda < 0) {
      double mx = 0;
      for (int a = 0; a < 5; ++a) mx = std::max(mx, A[a][a]);
      lambda = 1e-3 * mx;
    }
    double gmax = 0;
    for (int a = 0; a < 5; ++a) gmax = std::max(gmax, std::fabs(g[a]));
    if (gmax < 1e-12 * std::max(1.0, cost)) { converged = true; break; }
    bool accepted = false;
    while (!accepted) {
      double M[5][5], rhs[5], d[5];
      for (int a = 0; a < 5; ++a) {
        for (int b = 0; b < 5; ++b) M[a][b] = A[a][b];
        M[a][a] += lambda * std::max(A[a][a], 1e-12);
        rhs[a] = -g[a];
      }
      if (!solve5(M, rhs, d)) { lambda *= 10; if (lambda > 1e16) break; continue; }
      double step = 0;
      for (int a = 0; a < 5; ++a) {
        qn[a] = std::clamp(qq[a] + d[a], kLo[a], kHi[a]);
        step = std::max(step, std::fabs(qn[a] - qq[a]));
      }
      const double cn = eval(qn, rn, Jn);
      if (cn < cost) {
        const double rel = (cost - cn) / std::max(cost, 1e-300);
        std::copy(qn, qn + 5, qq);
        r.swap(rn);
        J.swap(Jn);
        cost = cn;
        lambda = std::max(lambda / 3.0, 1e-15);
        accepted = true;
        if (rel < 1e-10 || step < 1e-10) converged = true;
      } else {
        lambda *= 4.0;
        if (lambda > 1e16 || step < 1e-12) break;
      }
    }
    if (!accepted || converged) { if (!accepted) converged = true; break; }
  }
  CalibResult res;
  res.p = to_params(qq);
  res.rmse = std::sqrt(2.0 * cost / std::max<size_t>(n, 1));
  res.iters = it;
  res.nfev = nfev;
  res.converged = converged;
  return res;
}

}  // namespace smilekit
