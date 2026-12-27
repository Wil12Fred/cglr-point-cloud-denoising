#include <random>

#include "check.hpp"
#include "metric.hpp"

int main() {
  // Projection: compared with the best of many random feasible points, and with cases by hand.
  Eigen::VectorXd v(3), lower(3);
  v << 3, 1, -1;
  lower << 0, 0, 0.5;
  near("projection by hand: 3-a + 1-a + 0.5 = 2.5", (project_diagonal(v, lower, 2.5) - Eigen::Vector3d(2, 0, 0.5)).norm(), 0, 1e-12);
  near("projection of a feasible point", (project_diagonal(Eigen::Vector3d(1, 1, 1), lower, 5) - Eigen::Vector3d(1, 1, 1)).norm(), 0, 0);
  std::mt19937 rng(4);
  std::uniform_real_distribution<double> u(-1, 3);
  int beaten = 0, infeasible = 0;
  for (int c = 0; c < 200; ++c) {
    const Eigen::Vector3d x(u(rng), u(rng), u(rng));
    const Eigen::VectorXd best = project_diagonal(x, lower, 2);
    infeasible += best.sum() > 2 + 1e-12 || (best - lower).minCoeff() < 0;
    for (int s = 0; s < 200; ++s) {
      const Eigen::Vector3d y = Eigen::Vector3d(u(rng), u(rng), u(rng)).cwiseMax(lower);
      if (y.sum() <= 2) beaten += (y - x).norm() < (best - x).norm() - 1e-12;
    }
  }
  near("projections outside the set", infeasible, 0, 0);
  near("feasible points closer than the projection", beaten, 0, 0);

  // Three features. The first separates the pairs that are far apart, so it must get the weight.
  EdgeTerms t{Features(5000, 3), Eigen::VectorXd(5000)};
  std::normal_distribution<double> gauss;
  for (int e = 0; e < 5000; ++e) {
    t.g.row(e) << gauss(rng), gauss(rng), gauss(rng);
    t.d(e) = t.g(e, 0) * t.g(e, 0);
  }
  Eigen::MatrixXd M = Eigen::MatrixXd::Identity(3, 3);
  const double start = metric_objective(t, M);
  const int its = optimize_diagonal(t, M, 3, 0, 1e-9);
  std::cout << "      " << its << " iterations, diagonal " << M.diagonal().transpose() << '\n';
  near("the useful feature gets most of the trace", M(0, 0) > 2, 1, 0);
  near("trace stays within C", M.trace(), 3, 1e-9);
  near("the objective goes down", metric_objective(t, M) < start, 1, 0);
  double grid = 1e300;
  for (int a = 0; a <= 60; ++a)
    for (int b = 0; a + b <= 60; ++b)
      grid = std::min(grid, metric_objective(t, Eigen::Vector3d(a, b, 60 - a - b).asDiagonal() * Eigen::MatrixXd::Identity(3, 3) / 20));
  near("no worse than the best of a fine grid", metric_objective(t, M) <= grid * (1 + 1e-6), 1, 0);

  // With entries off the diagonal, the Gershgorin bound must hold and M stay positive semidefinite.
  Eigen::MatrixXd full(3, 3);
  full << 1, 0.2, 0, 0.2, 1, -0.3, 0, -0.3, 1;
  optimize_diagonal(t, full, 3, 0, 1e-9);
  near("entries off the diagonal are kept", std::abs(full(0, 1) - 0.2) + std::abs(full(1, 2) + 0.3), 0, 0);
  near("Gershgorin bound holds", full(1, 1) >= 0.5 - 1e-12 && full(2, 2) >= 0.3 - 1e-12 && full(0, 0) >= 0.2, 1, 0);
  near("M has no negative eigenvalue", Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(full).eigenvalues()(0) >= -1e-12, 1, 0);
  // The terms of the edges, on a small graph.
  const Cloud Y = Cloud::Random(300, 3);
  const Patches p = build_patches(Y, 100, 8);
  const auto edges = connect_patches(Y, p, 4);
  const Cloud V = p.selection(300) * Y - p.centers(Y);
  const EdgeTerms patch = edge_terms(edges, p, Features(Y), Y, Y);
  double wrong = 0;
  for (std::size_t e = 0; e < edges.size(); ++e) {
    wrong += std::abs(patch.d(Eigen::Index(e)) - (V.row(edges[e].a) - V.row(edges[e].b)).squaredNorm());
  }
  near("d is measured on V", wrong, 0, 1e-10);
  const Eigen::VectorXd w = edge_weights(edges, p, Features(Y), Eigen::MatrixXd::Identity(3, 3));
  const double glr = (V.transpose() * (laplacian(V.rows(), edges, w) * V)).trace();
  near("with z = V the objective is tr(V'LV)", metric_objective(patch, Eigen::MatrixXd::Identity(3, 3)), glr, 1e-9 * glr);
  return failures != 0;
}
