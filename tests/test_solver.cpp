#include "check.hpp"
#include "metrics.hpp"
#include "solver.hpp"

int main() {
  near("gamma, iteration 1", gamma_schedule(1), 0.2, 1e-15);
  near("gamma, iteration 2", gamma_schedule(2), 0.04 / 1.718281828459045, 1e-15);

  const Cloud truth = Cloud::Random(400, 3), P = add_gaussian_noise(truth, 0.05, 2), Y = add_gaussian_noise(P, 0.02, 5);
  const Patches p = build_patches(Y, 200, 8);
  const auto edges = connect_patches(Y, p, 6);
  const Eigen::VectorXd w = edge_weights(edges, p, Features(Y), Eigen::MatrixXd::Identity(3, 3));

  // The equation written with its matrices and solved directly.
  const double gamma = 0.2;
  const Eigen::MatrixXd T(p.selection(400)), L(laplacian(T.rows(), edges, w));
  const Eigen::MatrixXd A = gamma * T.transpose() * L * T + Eigen::MatrixXd::Identity(400, 400);
  const Eigen::MatrixXd want = A.ldlt().solve(Eigen::MatrixXd(P + gamma * T.transpose() * L * p.centers(Y)));
  const Cloud got = solve_cloud(P, Y, p, edges, w, gamma);
  near("against the direct solution", (got - want).norm() / want.norm(), 0, 1e-6);

  // It is the minimum of eq. 2.12: any small change makes the objective larger.
  auto objective = [&](const Eigen::MatrixXd& X) {
    const Eigen::MatrixXd V = T * X - p.centers(Y);
    return (X - P).squaredNorm() + gamma * (V.transpose() * L * V).trace();
  };
  int lower = 0;
  for (int s = 0; s < 20; ++s) lower += objective(want + 1e-3 * Eigen::MatrixXd::Random(400, 3)) <= objective(want);
  near("changes that lower the objective", lower, 0, 0);

  // Joint centres: the same objective with C = S Y.
  Eigen::MatrixXd R = T;
  for (Eigen::Index r = 0; r < R.rows(); ++r) R(r, p.members(r / p.members.cols(), 0)) -= 1;
  const Eigen::MatrixXd B = gamma * R.transpose() * L * R + Eigen::MatrixXd::Identity(400, 400);
  const Eigen::MatrixXd want_joint = B.ldlt().solve(Eigen::MatrixXd(P));
  near("joint centres against the direct solution",
       (solve_cloud(P, Y, p, edges, w, gamma, Centers::joint) - want_joint).norm() / want_joint.norm(), 0, 1e-6);

  near("gamma = 0 gives back P", (solve_cloud(P, Y, p, edges, w, 0) - P).norm(), 0, 1e-6 * P.norm());

  // A noisy plane must end up closer to the plane.
  Cloud plane = Cloud::Random(5000, 3) * 10;
  plane.col(2).setZero();
  const Cloud noisy = add_gaussian_noise(plane, 0.2, 9);
  Cloud out = noisy;
  for (int it = 1; it <= 3; ++it) {
    const Patches q = build_patches(out, 2500, 10);
    const auto e = connect_patches(out, q, 4);
    out = solve_cloud(out, out, q, e, edge_weights(e, q, Features(out), Eigen::MatrixXd::Identity(3, 3)), gamma_schedule(it));
  }
  std::cout << "      noise left on a plane: " << out.col(2).norm() / noisy.col(2).norm() << '\n';
  near("the filter lowers the noise", out.col(2).norm() < noisy.col(2).norm(), 1, 0);
  near("nearest distance of a cloud to itself", mean_nearest_distance(plane, plane), 0, 0);
  return failures != 0;
}
