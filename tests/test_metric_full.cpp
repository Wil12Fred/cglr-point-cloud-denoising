#include <random>

#include "check.hpp"
#include "metric.hpp"

int main() {
  // The distance grows with the difference between features 0 and 1 taken together, so the
  // metric needs a positive entry (0, 1). Feature 2 is noise.
  std::mt19937 rng(8);
  std::normal_distribution<double> gauss;
  EdgeTerms t{Features(5000, 3), Eigen::VectorXd(5000)};
  for (int e = 0; e < 5000; ++e) {
    t.g.row(e) << gauss(rng), gauss(rng), gauss(rng);
    t.d(e) = std::pow(t.g(e, 0) + t.g(e, 1), 2);
  }
  Eigen::MatrixXd M = Eigen::MatrixXd::Identity(3, 3);
  M(1, 2) = M(2, 1) = 0.3;
  const Eigen::MatrixXd before = M;
  const double start = metric_objective(t, M);
  const int its = optimize_row(t, M, 0, 1e-10);
  std::cout << "      " << its << " iterations, row " << M.row(0) << '\n';
  near("finds the positive relation", M(0, 1) > 0.3, 1, 0);
  near("the objective goes down", metric_objective(t, M) < start, 1, 0);
  near("M stays symmetric", (M - M.transpose()).norm(), 0, 0);
  near("only that row and column change", (M - before).bottomRightCorner(2, 2).norm() + std::abs(M(0, 0) - 1), 0, 0);
  const double theta = 0.7;  // smallest eigenvalue of [1 0.3; 0.3 1]
  near("inside the ball of eq. 2.8", M.row(0).tail(2).squaredNorm() < theta, 1, 0);

  // Best value over a fine grid of the ball.
  double grid = 1e300;
  Eigen::MatrixXd G = before;
  for (double a = -0.84; a <= 0.84; a += 0.02)
    for (double b = -0.84; b <= 0.84; b += 0.02) {
      if (a * a + b * b > theta * 0.998) continue;
      G(0, 1) = G(1, 0) = a;
      G(0, 2) = G(2, 0) = b;
      grid = std::min(grid, metric_objective(t, G));
    }
  near("no worse than the best of a fine grid", metric_objective(t, M) <= grid * (1 + 1e-6), 1, 0);

  // M must stay positive definite through any sequence of rows, whatever the data.
  double lowest = 1e300;
  for (int trial = 0; trial < 20; ++trial) {
    EdgeTerms r{Features::Random(500, 6), Eigen::VectorXd::Random(500).cwiseAbs()};
    Eigen::MatrixXd X = Eigen::MatrixXd::Identity(6, 6);
    for (int pass = 0; pass < 3; ++pass)
      for (int k = 0; k < 6; ++k) {
        optimize_row(r, X, k);
        lowest = std::min(lowest, Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(X).eigenvalues()(0));
      }
  }
  std::cout << "      smallest eigenvalue seen: " << lowest << '\n';
  near("M stays positive definite", lowest > 0, 1, 0);
  // The whole loop: better than the diagonal alone, within the trace bound and positive definite.
  Eigen::MatrixXd diagonal = Eigen::MatrixXd::Identity(3, 3), full = diagonal;
  optimize_diagonal(t, diagonal, 3, 0.05);
  learn_metric(t, full, 3, 0.05);
  near("full M is no worse than the diagonal", metric_objective(t, full) <= metric_objective(t, diagonal), 1, 0);
  near("trace within C", full.trace() <= 3 + 1e-9, 1, 0);
  near("full M is positive definite", Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(full).eigenvalues()(0) > 0, 1, 0);
  // Large entries off the diagonal leave no room for eq. 2.7: it must go on, not fail.
  Eigen::MatrixXd tight = Eigen::MatrixXd::Constant(3, 3, 0.9);
  tight.diagonal().setOnes();
  learn_metric(t, tight, 3, 0.1);
  near("no room under C: M stays valid",
       tight.trace() <= 3 + 1e-9 && Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(tight).eigenvalues()(0) > 0, 1, 0);
  return failures != 0;
}
