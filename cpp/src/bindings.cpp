#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "smilekit/smilekit.hpp"

namespace py = pybind11;
using namespace smilekit;

using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using BArr = py::array_t<bool, py::array::c_style | py::array::forcecast>;

namespace {

std::vector<double> vec(const Arr& a) { return {a.data(), a.data() + a.size()}; }
std::vector<bool> bvec(const BArr& a, size_t n) {
  std::vector<bool> out(n);
  if (a.size() == 1) std::fill(out.begin(), out.end(), *a.data());
  else for (size_t i = 0; i < n; ++i) out[i] = a.data()[i];
  return out;
}
Arr arr(const std::vector<double>& v) {
  Arr out(v.size());
  std::copy(v.begin(), v.end(), out.mutable_data());
  return out;
}
HestonParams hp(const std::vector<double>& p) {
  if (p.size() != 5) throw std::invalid_argument("params = (kappa, theta, sigma, rho, v0)");
  return {p[0], p[1], p[2], p[3], p[4]};
}

// Broadcast scalar-or-array arguments of a pointwise function.
template <class Fn>
Arr vectorize(Fn fn, std::vector<Arr> args, const BArr& flag) {
  size_t n = 1;
  for (auto& a : args) n = std::max<size_t>(n, a.size());
  Arr out(n);
  auto* o = out.mutable_data();
  auto at = [&](const Arr& a, size_t i) { return a.size() == 1 ? a.data()[0] : a.data()[i]; };
  const auto f = bvec(flag, n);
  for (size_t i = 0; i < n; ++i) o[i] = fn(args, i, at, f[i]);
  return out;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "smilekit native pricing core (C++17)";

  m.def("b76_price", [](Arr F, Arr K, Arr T, Arr s, Arr DF, BArr call) {
    return vectorize([](auto& a, size_t i, auto at, bool c) {
      return b76_price(at(a[0], i), at(a[1], i), at(a[2], i), at(a[3], i), at(a[4], i), c);
    }, {F, K, T, s, DF}, call);
  }, py::arg("F"), py::arg("K"), py::arg("T"), py::arg("sigma"), py::arg("DF"), py::arg("call"));

  m.def("b76_vega", [](Arr F, Arr K, Arr T, Arr s, Arr DF) {
    BArr dummy(1); *dummy.mutable_data() = true;
    return vectorize([](auto& a, size_t i, auto at, bool) {
      return b76_vega(at(a[0], i), at(a[1], i), at(a[2], i), at(a[3], i), at(a[4], i));
    }, {F, K, T, s, DF}, dummy);
  });

  m.def("b76_delta", [](Arr F, Arr K, Arr T, Arr s, BArr call) {
    return vectorize([](auto& a, size_t i, auto at, bool c) {
      return b76_delta(at(a[0], i), at(a[1], i), at(a[2], i), at(a[3], i), c);
    }, {F, K, T, s}, call);
  });

  m.def("implied_vol", [](Arr price, Arr F, Arr K, Arr T, Arr DF, BArr call) {
    return vectorize([](auto& a, size_t i, auto at, bool c) {
      return implied_vol(at(a[0], i), at(a[1], i), at(a[2], i), at(a[3], i), at(a[4], i), c);
    }, {price, F, K, T, DF}, call);
  }, py::arg("price"), py::arg("F"), py::arg("K"), py::arg("T"), py::arg("DF"), py::arg("call"));

  m.def("heston_cf", [](py::array_t<std::complex<double>> u, double T, std::vector<double> p) {
    auto P = hp(p);
    py::array_t<std::complex<double>> out(u.size());
    for (py::ssize_t i = 0; i < u.size(); ++i) out.mutable_data()[i] = heston_cf(u.data()[i], T, P);
    return out;
  });

  m.def("heston_cos", [](double F, Arr K, double T, double DF, std::vector<double> p, BArr call,
                         int N, double L) {
    auto k = vec(K);
    return arr(heston_cos(F, k, T, DF, hp(p), bvec(call, k.size()), N, L));
  }, py::arg("F"), py::arg("K"), py::arg("T"), py::arg("DF"), py::arg("params"), py::arg("call"),
     py::arg("N") = 256, py::arg("L") = 12.0);

  m.def("heston_cos_grad", [](double F, Arr K, double T, double DF, std::vector<double> p,
                              BArr call, int N, double L) {
    auto k = vec(K);
    std::vector<double> pr, gr;
    heston_cos_grad(F, k, T, DF, hp(p), bvec(call, k.size()), N, L, pr, gr);
    Arr g({static_cast<py::ssize_t>(k.size()), static_cast<py::ssize_t>(5)});
    std::copy(gr.begin(), gr.end(), g.mutable_data());
    return py::make_tuple(arr(pr), g);
  }, py::arg("F"), py::arg("K"), py::arg("T"), py::arg("DF"), py::arg("params"), py::arg("call"),
     py::arg("N") = 256, py::arg("L") = 12.0);

  m.def("heston_fft", [](double F, Arr K, double T, double DF, std::vector<double> p, BArr call,
                         int N, double eta, double alpha) {
    auto k = vec(K);
    return arr(heston_fft(F, k, T, DF, hp(p), bvec(call, k.size()), N, eta, alpha));
  }, py::arg("F"), py::arg("K"), py::arg("T"), py::arg("DF"), py::arg("params"), py::arg("call"),
     py::arg("N") = 4096, py::arg("eta") = 0.25, py::arg("alpha") = 1.5);

  m.def("heston_mc", [](double F, Arr K, double T, double DF, std::vector<double> p, BArr call,
                        int n_paths, int n_steps, uint64_t seed, bool antithetic, bool control) {
    auto k = vec(K);
    MCResult r;
    {
      py::gil_scoped_release nogil;
      r = heston_mc(F, k, T, DF, hp(p), bvec(call, k.size()), n_paths, n_steps, seed, antithetic,
                    control);
    }
    return py::dict(py::arg("price") = arr(r.price), py::arg("stderr") = arr(r.stderr_),
                    py::arg("stderr_plain") = arr(r.stderr_plain));
  }, py::arg("F"), py::arg("K"), py::arg("T"), py::arg("DF"), py::arg("params"), py::arg("call"),
     py::arg("n_paths") = 200000, py::arg("n_steps") = 100, py::arg("seed") = 42,
     py::arg("antithetic") = true, py::arg("control") = true);

  auto exo = [](const ExoticResult& r) {
    return py::dict(py::arg("doc") = r.doc, py::arg("doc_se") = r.doc_se, py::arg("ot") = r.ot,
                    py::arg("ot_se") = r.ot_se, py::arg("call") = r.call,
                    py::arg("call_se") = r.call_se);
  };

  m.def("heston_exotics", [exo](double F, double T, double DF, std::vector<double> p, double K,
                                double Hd, double Hu, int n_paths, int n_steps, uint64_t seed,
                                double call_ref) {
    ExoticResult r;
    {
      py::gil_scoped_release nogil;
      r = heston_exotics(F, T, DF, hp(p), K, Hd, Hu, n_paths, n_steps, seed, call_ref);
    }
    return exo(r);
  }, py::arg("F"), py::arg("T"), py::arg("DF"), py::arg("params"), py::arg("K"),
     py::arg("H_down"), py::arg("H_up"), py::arg("n_paths") = 200000, py::arg("n_steps") = 200,
     py::arg("seed") = 7, py::arg("call_ref") = 0.0);

  m.def("lv_exotics", [exo](double F, double T, double DF, Arr t, Arr k, Arr lvar, double K,
                            double Hd, double Hu, int n_paths, int n_steps, uint64_t seed,
                            double call_ref) {
    auto tg = vec(t), kg = vec(k), lv = vec(lvar);
    if (lv.size() != tg.size() * kg.size()) throw std::invalid_argument("lvar must be nt x nk");
    ExoticResult r;
    {
      py::gil_scoped_release nogil;
      r = lv_exotics(F, T, DF, tg, kg, lv, K, Hd, Hu, n_paths, n_steps, seed, call_ref);
    }
    return exo(r);
  }, py::arg("F"), py::arg("T"), py::arg("DF"), py::arg("t_grid"), py::arg("k_grid"),
     py::arg("lvar"), py::arg("K"), py::arg("H_down"), py::arg("H_up"),
     py::arg("n_paths") = 200000, py::arg("n_steps") = 200, py::arg("seed") = 7,
     py::arg("call_ref") = 0.0);

  m.def("lv_mc_vanilla", [](double F, double T, double DF, Arr t, Arr k, Arr lvar, Arr K,
                            int n_paths, int n_steps, uint64_t seed) {
    auto tg = vec(t), kg = vec(k), lv = vec(lvar), kk = vec(K);
    std::vector<double> r;
    {
      py::gil_scoped_release nogil;
      r = lv_mc_vanilla(F, T, DF, tg, kg, lv, kk, n_paths, n_steps, seed);
    }
    return arr(r);
  });

  m.def("heston_calibrate", [](Arr T, Arr K, Arr F, Arr DF, BArr call, Arr price, Arr w,
                               std::vector<double> x0, int max_iter, int N, double L) {
    const size_t n = T.size();
    auto c = bvec(call, n);
    std::vector<Quote> q(n);
    for (size_t i = 0; i < n; ++i)
      q[i] = {T.data()[i], K.data()[i], F.data()[i], DF.data()[i], static_cast<bool>(c[i]),
              price.data()[i], w.data()[i]};
    CalibResult r;
    {
      py::gil_scoped_release nogil;
      r = heston_calibrate(q, hp(x0), max_iter, N, L);
    }
    return py::dict(py::arg("params") = std::vector<double>{r.p.kappa, r.p.theta, r.p.sigma,
                                                            r.p.rho, r.p.v0},
                    py::arg("rmse") = r.rmse, py::arg("iters") = r.iters,
                    py::arg("nfev") = r.nfev, py::arg("converged") = r.converged);
  }, py::arg("T"), py::arg("K"), py::arg("F"), py::arg("DF"), py::arg("call"), py::arg("price"),
     py::arg("w"), py::arg("x0"), py::arg("max_iter") = 200, py::arg("N") = 192,
     py::arg("L") = 12.0);
}
