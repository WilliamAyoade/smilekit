#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <random>
#include <thread>

#include "smilekit/smilekit.hpp"

namespace smilekit {

namespace {

constexpr int kBlocks = 32;  // fixed block count -> results independent of thread count

// Run fn(block, n_units_in_block, rng) over kBlocks blocks on all cores.
template <class Acc, class Fn>
std::vector<Acc> run_blocks(int n_units, uint64_t seed, Fn fn) {
  std::vector<Acc> acc(kBlocks);
  std::atomic<int> next{0};
  auto worker = [&]() {
    for (int b = next++; b < kBlocks; b = next++) {
      const int lo = static_cast<int>(static_cast<long long>(n_units) * b / kBlocks);
      const int hi = static_cast<int>(static_cast<long long>(n_units) * (b + 1) / kBlocks);
      std::seed_seq ss{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32),
                       static_cast<uint32_t>(b)};
      std::mt19937_64 rng(ss);
      fn(acc[b], hi - lo, rng);
    }
  };
  const int nt = std::max(1, std::min<int>(kBlocks, std::thread::hardware_concurrency()));
  std::vector<std::thread> th;
  for (int i = 0; i < nt; ++i) th.emplace_back(worker);
  for (auto& t : th) t.join();
  return acc;
}

// Running sums for a vector of payoffs Y_j and one control X.
struct Sums {
  int m = 0;
  double n = 0, sx = 0, sxx = 0;
  std::vector<double> sy, syy, sxy, sp, spp;  // sp/spp: per-path (non-paired) sums
  double npath = 0;
  void init(int m_) {
    m = m_;
    sy.assign(m, 0); syy.assign(m, 0); sxy.assign(m, 0); sp.assign(m, 0); spp.assign(m, 0);
  }
  void merge(const Sums& o) {
    n += o.n; sx += o.sx; sxx += o.sxx; npath += o.npath;
    for (int j = 0; j < m; ++j) {
      sy[j] += o.sy[j]; syy[j] += o.syy[j]; sxy[j] += o.sxy[j]; sp[j] += o.sp[j]; spp[j] += o.spp[j];
    }
  }
};

// Mean, standard error, and control-variate adjusted mean / s.e. given E[X] = ex.
void cv_estimate(const Sums& s, int j, double ex, bool control, double& mean, double& se) {
  const double n = s.n;
  const double my = s.sy[j] / n, mx = s.sx / n;
  const double vy = std::max(s.syy[j] / n - my * my, 0.0);
  if (!control) {
    mean = my;
    se = std::sqrt(vy / (n - 1));
    return;
  }
  const double vx = s.sxx / n - mx * mx, cxy = s.sxy[j] / n - mx * my;
  const double beta = vx > 0 ? cxy / vx : 0.0;
  mean = my - beta * (mx - ex);
  se = std::sqrt(std::max(vy - beta * cxy, 0.0) / (n - 1));
}

// Andersen QE constants for a fixed step.
struct QE {
  double kappa, theta, sigma, ekd, k0_plain, k1, k2, k3, k4, A, c_s2a, c_s2b;
  QE(const HestonParams& p, double dt) : kappa(p.kappa), theta(p.theta), sigma(p.sigma) {
    ekd = std::exp(-p.kappa * dt);
    const double g1 = 0.5, g2 = 0.5;
    k0_plain = -p.rho * p.kappa * p.theta * dt / p.sigma;
    k1 = g1 * dt * (p.kappa * p.rho / p.sigma - 0.5) - p.rho / p.sigma;
    k2 = g2 * dt * (p.kappa * p.rho / p.sigma - 0.5) + p.rho / p.sigma;
    k3 = g1 * dt * (1.0 - p.rho * p.rho);
    k4 = g2 * dt * (1.0 - p.rho * p.rho);
    A = k2 + 0.5 * k4;
    c_s2a = p.sigma * p.sigma * ekd * (1.0 - ekd) / p.kappa;
    c_s2b = p.theta * p.sigma * p.sigma * (1.0 - ekd) * (1.0 - ekd) / (2.0 * p.kappa);
  }
  // One step: advances v and returns the log-forward increment; bvar receives the
  // conditional variance of the diffusive log-forward move (for the Brownian bridge).
  inline double step(double& v, double zv, double z, double& bvar) const {
    const double m = theta + (v - theta) * ekd;
    const double s2 = v * c_s2a + c_s2b;
    const double psi = s2 / (m * m);
    double vn, M;
    if (psi <= 1.5) {
      const double ip = 2.0 / psi;
      const double b2 = ip - 1.0 + std::sqrt(ip) * std::sqrt(ip - 1.0);
      const double a = m / (1.0 + b2);
      const double t = std::sqrt(b2) + zv;
      vn = a * t * t;
      const double den = 1.0 - 2.0 * A * a;
      M = den > 0 ? std::exp(A * b2 * a / den) / std::sqrt(den) : NAN;
    } else {
      const double p = (psi - 1.0) / (psi + 1.0);
      const double beta = (1.0 - p) / m;
      const double one_minus_u = norm_cdf(-zv);
      vn = (1.0 - one_minus_u <= p) ? 0.0 : std::log((1.0 - p) / one_minus_u) / beta;
      M = beta > A ? p + beta * (1.0 - p) / (beta - A) : NAN;
    }
    const double k0 = std::isfinite(M) && M > 0 ? -std::log(M) - (k1 + 0.5 * k3) * v : k0_plain;
    bvar = std::max(k3 * v + k4 * vn, 1e-300);
    const double dx = k0 + k1 * v + k2 * vn + std::sqrt(bvar) * z;
    v = vn;
    return dx;
  }
};

inline double bridge_hit(double x0, double x1, double var) {
  // P(min of a Brownian bridge from x0 > 0 to x1 > 0 with variance var hits 0)
  return std::exp(-2.0 * x0 * x1 / var);
}

}  // namespace

MCResult heston_mc(double F, const std::vector<double>& K, double T, double DF,
                   const HestonParams& p, const std::vector<bool>& call, int n_paths, int n_steps,
                   uint64_t seed, bool antithetic, bool control) {
  const int m = static_cast<int>(K.size());
  const double dt = T / n_steps;
  const QE qe(p, dt);
  const int per = antithetic ? 2 : 1;
  const int n_units = n_paths / per;
  auto blocks = run_blocks<Sums>(n_units, seed, [&](Sums& s, int n, std::mt19937_64& rng) {
    s.init(m);
    std::normal_distribution<double> N01;
    std::vector<double> z(2 * n_steps), pay(m);
    for (int u = 0; u < n; ++u) {
      for (auto& zi : z) zi = N01(rng);
      std::fill(pay.begin(), pay.end(), 0.0);
      double xbar = 0.0;
      for (int a = 0; a < per; ++a) {
        const double sg = a == 0 ? 1.0 : -1.0;
        double v = p.v0, x = 0.0, bv;
        for (int i = 0; i < n_steps; ++i) x += qe.step(v, sg * z[2 * i], sg * z[2 * i + 1], bv);
        const double FT = F * std::exp(x);
        xbar += FT / per;
        for (int j = 0; j < m; ++j) {
          const double py = DF * std::max(call[j] ? FT - K[j] : K[j] - FT, 0.0);
          pay[j] += py / per;
          s.sp[j] += py;
          s.spp[j] += py * py;
        }
        s.npath += 1;
      }
      s.n += 1;
      s.sx += xbar;
      s.sxx += xbar * xbar;
      for (int j = 0; j < m; ++j) {
        s.sy[j] += pay[j];
        s.syy[j] += pay[j] * pay[j];
        s.sxy[j] += pay[j] * xbar;
      }
    }
  });
  Sums tot;
  tot.init(m);
  for (auto& b : blocks) tot.merge(b);
  MCResult r;
  r.price.resize(m); r.stderr_.resize(m); r.stderr_plain.resize(m);
  for (int j = 0; j < m; ++j) {
    cv_estimate(tot, j, F, control, r.price[j], r.stderr_[j]);
    const double mp = tot.sp[j] / tot.npath;
    r.stderr_plain[j] = std::sqrt(std::max(tot.spp[j] / tot.npath - mp * mp, 0.0) / (tot.npath - 1));
  }
  return r;
}

namespace {

ExoticResult finish_exotics(const std::vector<Sums>& blocks, double call_ref) {
  Sums tot;
  tot.init(3);
  for (auto& b : blocks) tot.merge(b);
  // Columns: 0 = doc, 1 = one-touch, 2 = call. Use column 2 as control (X).
  auto est = [&](int j, double& mean, double& se) {
    const double n = tot.n;
    const double my = tot.sy[j] / n, mx = tot.sy[2] / n;
    const double vy = std::max(tot.syy[j] / n - my * my, 0.0);
    if (call_ref <= 0.0 || j == 2) {
      mean = my;
      se = std::sqrt(vy / (n - 1));
      return;
    }
    const double vx = tot.syy[2] / n - mx * mx, cxy = tot.sxy[j] / n - mx * my;
    const double beta = vx > 0 ? cxy / vx : 0.0;
    mean = my - beta * (mx - call_ref);
    se = std::sqrt(std::max(vy - beta * cxy, 0.0) / (n - 1));
  };
  ExoticResult r{};
  est(0, r.doc, r.doc_se);
  est(1, r.ot, r.ot_se);
  est(2, r.call, r.call_se);
  return r;
}

inline void record(Sums& s, double doc, double ot, double c) {
  s.n += 1;
  const double y[3] = {doc, ot, c};
  for (int j = 0; j < 3; ++j) {
    s.sy[j] += y[j];
    s.syy[j] += y[j] * y[j];
    s.sxy[j] += y[j] * c;
  }
}

}  // namespace

ExoticResult heston_exotics(double F, double T, double DF, const HestonParams& p, double K,
                            double H_down, double H_up, int n_paths, int n_steps, uint64_t seed,
                            double call_ref) {
  const double dt = T / n_steps;
  const QE qe(p, dt);
  const double lhd = std::log(H_down / F), lhu = std::log(H_up / F);
  auto blocks = run_blocks<Sums>(n_paths / 2, seed, [&](Sums& s, int n, std::mt19937_64& rng) {
    s.init(3);
    std::normal_distribution<double> N01;
    std::vector<double> z(2 * n_steps);
    for (int u = 0; u < n; ++u) {
      for (auto& zi : z) zi = N01(rng);
      double doc = 0, ot = 0, c = 0;
      for (int a = 0; a < 2; ++a) {
        const double sg = a == 0 ? 1.0 : -1.0;
        double v = p.v0, x = 0.0, bv, surv = 1.0, nohit = 1.0;
        for (int i = 0; i < n_steps; ++i) {
          const double x0 = x;
          x += qe.step(v, sg * z[2 * i], sg * z[2 * i + 1], bv);
          if (surv > 0) surv = (x <= lhd) ? 0.0 : surv * (1.0 - bridge_hit(x0 - lhd, x - lhd, bv));
          if (nohit > 0) nohit = (x >= lhu) ? 0.0 : nohit * (1.0 - bridge_hit(lhu - x0, lhu - x, bv));
        }
        const double FT = F * std::exp(x);
        const double cv = DF * std::max(FT - K, 0.0);
        doc += 0.5 * surv * cv;
        ot += 0.5 * DF * (1.0 - nohit);
        c += 0.5 * cv;
      }
      record(s, doc, ot, c);
    }
  });
  return finish_exotics(blocks, call_ref);
}

namespace {

struct LVGrid {
  const std::vector<double>&t, &k, &v;
  inline double operator()(double tt, double kk) const {
    const int nt = static_cast<int>(t.size()), nk = static_cast<int>(k.size());
    auto locate = [](const std::vector<double>& g, int n, double x, int& i, double& w) {
      if (x <= g[0]) { i = 0; w = 0.0; return; }
      if (x >= g[n - 1]) { i = n - 2; w = 1.0; return; }
      i = static_cast<int>(std::upper_bound(g.begin(), g.end(), x) - g.begin()) - 1;
      w = (x - g[i]) / (g[i + 1] - g[i]);
    };
    int it, ik;
    double wt, wk;
    locate(t, nt, tt, it, wt);
    locate(k, nk, kk, ik, wk);
    const double a = v[it * nk + ik], b = v[it * nk + ik + 1];
    const double c = v[(it + 1) * nk + ik], d = v[(it + 1) * nk + ik + 1];
    return (1 - wt) * ((1 - wk) * a + wk * b) + wt * ((1 - wk) * c + wk * d);
  }
};

}  // namespace

ExoticResult lv_exotics(double F, double T, double DF, const std::vector<double>& t_grid,
                        const std::vector<double>& k_grid, const std::vector<double>& lvar,
                        double K, double H_down, double H_up, int n_paths, int n_steps,
                        uint64_t seed, double call_ref) {
  const LVGrid lv{t_grid, k_grid, lvar};
  const double dt = T / n_steps, sdt = std::sqrt(dt);
  const double lhd = std::log(H_down / F), lhu = std::log(H_up / F);
  auto blocks = run_blocks<Sums>(n_paths / 2, seed, [&](Sums& s, int n, std::mt19937_64& rng) {
    s.init(3);
    std::normal_distribution<double> N01;
    std::vector<double> z(n_steps);
    for (int u = 0; u < n; ++u) {
      for (auto& zi : z) zi = N01(rng);
      double doc = 0, ot = 0, c = 0;
      for (int a = 0; a < 2; ++a) {
        const double sg = a == 0 ? 1.0 : -1.0;
        double x = 0.0, surv = 1.0, nohit = 1.0;
        for (int i = 0; i < n_steps; ++i) {
          const double x0 = x;
          const double var = std::max(lv(i * dt, x), 1e-8);
          x += -0.5 * var * dt + std::sqrt(var) * sdt * sg * z[i];
          const double bv = var * dt;
          if (surv > 0) surv = (x <= lhd) ? 0.0 : surv * (1.0 - bridge_hit(x0 - lhd, x - lhd, bv));
          if (nohit > 0) nohit = (x >= lhu) ? 0.0 : nohit * (1.0 - bridge_hit(lhu - x0, lhu - x, bv));
        }
        const double FT = F * std::exp(x);
        const double cv = DF * std::max(FT - K, 0.0);
        doc += 0.5 * surv * cv;
        ot += 0.5 * DF * (1.0 - nohit);
        c += 0.5 * cv;
      }
      record(s, doc, ot, c);
    }
  });
  return finish_exotics(blocks, call_ref);
}

std::vector<double> lv_mc_vanilla(double F, double T, double DF, const std::vector<double>& t_grid,
                                  const std::vector<double>& k_grid,
                                  const std::vector<double>& lvar, const std::vector<double>& K,
                                  int n_paths, int n_steps, uint64_t seed) {
  const LVGrid lv{t_grid, k_grid, lvar};
  const int m = static_cast<int>(K.size());
  const double dt = T / n_steps, sdt = std::sqrt(dt);
  auto blocks = run_blocks<Sums>(n_paths / 2, seed, [&](Sums& s, int n, std::mt19937_64& rng) {
    s.init(m);
    std::normal_distribution<double> N01;
    std::vector<double> z(n_steps);
    for (int u = 0; u < n; ++u) {
      for (auto& zi : z) zi = N01(rng);
      for (int a = 0; a < 2; ++a) {
        const double sg = a == 0 ? 1.0 : -1.0;
        double x = 0.0;
        for (int i = 0; i < n_steps; ++i) {
          const double var = std::max(lv(i * dt, x), 1e-8);
          x += -0.5 * var * dt + std::sqrt(var) * sdt * sg * z[i];
        }
        const double FT = F * std::exp(x);
        s.n += 0.5;
        for (int j = 0; j < m; ++j) s.sy[j] += 0.5 * DF * std::max(FT - K[j], 0.0);
      }
    }
  });
  Sums tot;
  tot.init(m);
  for (auto& b : blocks) tot.merge(b);
  std::vector<double> out(m);
  for (int j = 0; j < m; ++j) out[j] = tot.sy[j] / tot.n;
  return out;
}

}  // namespace smilekit
