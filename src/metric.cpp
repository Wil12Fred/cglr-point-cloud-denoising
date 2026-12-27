#include "metric.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

EdgeTerms edge_terms(const std::vector<Edge>& edges, const Patches& patches, const Features& features, const Cloud& cloud,
                     const Cloud& centers) {
  const int width = static_cast<int>(patches.members.cols());
  const int* point = patches.members.data();
  const Eigen::Index n = static_cast<Eigen::Index>(edges.size());
  EdgeTerms t{Features(n, features.cols()), Eigen::VectorXd(n)};
#pragma omp parallel for schedule(static)
  for (Eigen::Index e = 0; e < n; ++e) {
    const int i = point[edges[e].a], j = point[edges[e].b];
    t.g.row(e) = features.row(i) - features.row(j);
    Eigen::RowVector3d z = cloud.row(i) - cloud.row(j);
    z -= centers.row(patches.members(edges[e].a / width, 0)) - centers.row(patches.members(edges[e].b / width, 0));
    t.d(e) = z.squaredNorm();
  }
  return t;
}

double metric_objective(const EdgeTerms& t, const Eigen::MatrixXd& M) {
  double sum = 0;
#pragma omp parallel for reduction(+ : sum) schedule(static)
  for (Eigen::Index e = 0; e < t.g.rows(); ++e) {
    const Eigen::VectorXd g = t.g.row(e).transpose();
    sum += std::exp(-g.dot(M * g)) * t.d(e);
  }
  return sum;
}

Eigen::VectorXd project_diagonal(const Eigen::VectorXd& v, const Eigen::VectorXd& lower, double trace_bound) {
  if (lower.sum() > trace_bound) throw std::runtime_error("metric: the trace bound trace_bound is below the Gershgorin radii");
  const Eigen::VectorXd m = v.cwiseMax(lower);
  if (m.sum() <= trace_bound) return m;
  // Otherwise the answer is max(v - alpha, lower), with alpha > 0 such that the sum is trace_bound.
  // The sum is piecewise linear in alpha and entry k stops moving at alpha = v_k - lower_k.
  std::vector<double> knots;
  for (Eigen::Index k = 0; k < v.size(); ++k)
    if (v(k) > lower(k)) knots.push_back(v(k) - lower(k));
  std::sort(knots.begin(), knots.end());
  double alpha = 0, sum = m.sum();
  for (std::size_t s = 0; s < knots.size(); ++s) {
    const double moving = double(knots.size() - s), next = sum - moving * (knots[s] - alpha);
    if (next <= trace_bound) {
      alpha += (sum - trace_bound) / moving;
      break;
    }
    sum = next;
    alpha = knots[s];
  }
  return (v.array() - alpha).matrix().cwiseMax(lower);
}

namespace {

// Proximal gradient for: minimize sum over edges of c_e exp(-q_e' x), with x in a convex set.
// Both halves of M have this form. fill(e, q) writes q_e and project(x) returns to the set.
template <class Fill, class Project>
int proximal_gradient(const Eigen::VectorXd& c, Fill fill, Project project, Eigen::VectorXd& x, double tolerance, int limit) {
  const Eigen::Index n = c.size(), F = x.size();
  auto evaluate = [&](const Eigen::VectorXd& at, Eigen::VectorXd& gradient, Eigen::MatrixXd& hessian) {
    double value = 0;
    gradient = Eigen::VectorXd::Zero(F);
    hessian = Eigen::MatrixXd::Zero(F, F);
#pragma omp parallel
    {
      double v = 0;
      Eigen::VectorXd gr = Eigen::VectorXd::Zero(F), q(F);
      Eigen::MatrixXd h = Eigen::MatrixXd::Zero(F, F);
#pragma omp for schedule(static) nowait
      for (Eigen::Index e = 0; e < n; ++e) {
        fill(e, q);
        const double w = std::exp(-q.dot(at)) * c(e);
        v += w;
        gr.noalias() -= w * q;
        h.noalias() += (w * q) * q.transpose();
      }
#pragma omp critical
      {
        value += v;
        gradient += gr;
        hessian += h;
      }
    }
    return value;
  };

  x = project(x);
  Eigen::VectorXd gradient;
  Eigen::MatrixXd hessian;
  double value = evaluate(x, gradient, hessian);
  int it = 0;
  while (it < limit && value > 0) {
    // The step has to be in (0, 2/L], L being the largest curvature: here 1/L, measured at the
    // current point. If the curvature grows along the way and the step overshoots, it is halved.
    const double curvature = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(hessian).eigenvalues()(F - 1);
    if (curvature <= 0) break;
    double step = 1 / curvature, next_value = value;
    Eigen::VectorXd next, next_gradient;
    Eigen::MatrixXd next_hessian;
    bool better = false;
    for (int half = 0; half < 30 && !better; ++half, step /= 2) {
      next = project(x - step * gradient);
      next_value = evaluate(next, next_gradient, next_hessian);
      better = next_value <= value;
    }
    if (!better) break;
    ++it;
    const double gain = value - next_value;
    x = next;
    value = next_value;
    gradient = next_gradient;
    hessian = next_hessian;
    if (gain <= tolerance * value) break;
  }
  return it;
}

// exp(-g' A g) d for every edge.
Eigen::VectorXd scaled_distances(const EdgeTerms& t, const Eigen::MatrixXd& A) {
  Eigen::VectorXd c(t.g.rows());
#pragma omp parallel for schedule(static)
  for (Eigen::Index e = 0; e < c.size(); ++e) {
    const Eigen::VectorXd g = t.g.row(e).transpose();
    c(e) = std::exp(-g.dot(A * g)) * t.d(e);
  }
  return c;
}

}  // namespace

int optimize_diagonal(const EdgeTerms& t, Eigen::MatrixXd& M, double trace_bound, double margin, double tolerance, int limit) {
  Eigen::MatrixXd rest = M;
  rest.diagonal().setZero();
  const Eigen::VectorXd lower = rest.cwiseAbs().rowwise().sum().array() + margin;
  Eigen::VectorXd m = M.diagonal();
  const int used = proximal_gradient(
      scaled_distances(t, rest), [&](Eigen::Index e, Eigen::VectorXd& q) { q = t.g.row(e).transpose().array().square(); },
      [&](const Eigen::VectorXd& v) { return project_diagonal(v, lower, trace_bound); }, m, tolerance, limit);
  M = rest;
  M.diagonal() = m;
  return used;
}

int optimize_row(const EdgeTerms& t, Eigen::MatrixXd& M, int row, double tolerance, int limit) {
  // Algorithm 1 moves `row` to the front to read m11, M21 and M22. The same blocks are taken
  // here by listing the other rows, so nothing has to be moved back.
  const int F = static_cast<int>(M.rows());
  std::vector<int> others;
  for (int k = 0; k < F; ++k)
    if (k != row) others.push_back(k);
  Eigen::MatrixXd M22(F - 1, F - 1), without = M;
  Eigen::VectorXd M21(F - 1);
  for (int a = 0; a < F - 1; ++a) {
    M21(a) = M(others[a], row);
    without(others[a], row) = without(row, others[a]) = 0;
    for (int b = 0; b < F - 1; ++b) M22(a, b) = M(others[a], others[b]);
  }
  // Every eigenvalue of a matrix this small is cheap, so no iterative method is needed.
  const double theta = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(M22, Eigen::EigenvaluesOnly).eigenvalues()(0);
  // The constraint is strict; staying a little inside keeps M positive definite.
  const double radius = 0.999 * std::sqrt(std::max(0.0, theta) * std::max(0.0, M(row, row)));
  const int used = proximal_gradient(
      scaled_distances(t, without),
      [&](Eigen::Index e, Eigen::VectorXd& q) {
        for (int a = 0; a < F - 1; ++a) q(a) = 2 * t.g(e, row) * t.g(e, others[a]);
      },
      [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
        const double norm = v.norm();
        if (norm <= radius) return v;
        return v * (radius / norm);
      },
      M21, tolerance, limit);
  for (int a = 0; a < F - 1; ++a) M(others[a], row) = M(row, others[a]) = M21(a);
  return used;
}

int learn_metric(const EdgeTerms& t, Eigen::MatrixXd& M, double trace_bound, double margin, int limit) {
  Eigen::MatrixXd current = M;
  double best = 0;
  for (int pass = 1; pass <= limit; ++pass) {
    const Eigen::MatrixXd size = current.cwiseAbs();
    const double radii = size.sum() - size.trace() + margin * double(current.rows());
    // If the Gershgorin bounds alone exceed trace_bound, eq. 2.7 has no solution: the diagonal stays as it is.
    if (radii <= trace_bound) optimize_diagonal(t, current, trace_bound, margin);
    for (int row = 0; row < current.rows(); ++row) optimize_row(t, current, row);
    const double value = metric_objective(t, current);
    // Raising an entry off the diagonal also raises the bound of the diagonal, so a pass can
    // end higher than the one before.
    if (pass > 1 && value >= best) return pass;
    const bool settled = pass > 1 && best - value <= 1e-4 * best;
    M = current;
    best = value;
    if (settled) return pass;
  }
  return limit;
}
