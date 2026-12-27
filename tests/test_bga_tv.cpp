#include "bga_tv.hpp"
#include "check.hpp"

using namespace bga;

int main() {
  // Eq. 3 by hand, one node: tr = b/a and ln(a/b), with a and b the precisions.
  const Eigen::MatrixXd L = Eigen::MatrixXd::Constant(1, 1, 3), LB = Eigen::MatrixXd::Constant(1, 1, 1);
  near("divergence by hand", divergence(L, LB, 1), (2.0 / 4 + std::log(4.0 / 2) - 1) / 2, 1e-12);
  near("divergence of a graph with itself", divergence(L, L, 1), 0, 1e-12);

  // A path is already bipartite: no link should be lost.
  std::vector<Link> path;
  for (int i = 0; i + 1 < 50; ++i) path.push_back({i, i + 1, 1.0});
  const auto side = bipartition(50, path);
  int lost = 0;
  for (const Link& l : path) lost += side[l.i] == side[l.j];
  near("links lost on a path", lost, 0, 0);
  // A triangle has to lose one: the weakest.
  const std::vector<Link> triangle{{0, 1, 1.0}, {0, 2, 1.0}, {1, 2, 0.1}};
  const auto t = bipartition(3, triangle);
  near("the triangle keeps its strong links", t[0] != t[1] && t[0] != t[2], 1, 0);

  // Eq. 8 against the cross product of eq. 4, also away from the point it was built at.
  const Cloud red = Cloud::Random(60, 3), blue = Cloud::Random(80, 3);
  const LinearNormals n = linear_normals(red, blue, 6);
  near("normals are unit vectors", (n.at(red).rowwise().norm().array() - 1).abs().maxCoeff(), 0, 1e-9);
  const Cloud moved = red + 0.1 * Cloud::Random(60, 3);
  double wrong = 0;
  for (int i = 0; i < 60; ++i) {
    // The other two points of the plane are in the kernel's line: A u = 0 and n is normal to u.
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(n.A[i], Eigen::ComputeFullV);
    wrong = std::max(wrong, std::abs(n.at(moved).row(i).dot(svd.matrixV().col(2))));
  }
  near("the normal stays perpendicular to the line of the two neighbours", wrong, 0, 1e-9);

  // The solution of eq. 9 is a minimum: random changes raise the objective.
  const auto links = knn_links(red, 6, 1.5);
  const double gamma = 0.3;
  auto objective = [&](const Cloud& p) {
    const Cloud normals = n.at(p);
    double sum = (red - p).squaredNorm();
    for (const Link& l : links) sum += gamma * l.w * (normals.row(l.i) - normals.row(l.j)).cwiseAbs().sum();
    return sum;
  };
  Cloud p = red;
  minimize_total_variation(red, n, links, gamma, 5, p, 1e-8, 3000);
  int lower = 0;
  for (double size : {1e-2, 1e-3})
    for (int s = 0; s < 200; ++s) lower += objective(p + size * Cloud::Random(60, 3)) < objective(p) - 1e-7;
  near("changes that lower the objective", lower, 0, 0);
  near("the objective goes down", objective(p) < 0.99 * objective(red), 1, 0);
  Cloud same = red;
  minimize_total_variation(red, n, links, 0, 5, same, 1e-8, 3000);
  near("gamma = 0 gives back the input", (same - red).norm(), 0, 1e-5);

  // A plane with noise along its normal, small against the spacing of its points: the method flattens it.
  Cloud plane = Cloud::Random(3000, 3) * 10;
  plane.col(2).setZero();
  Cloud noisy = plane;
  noisy.col(2) = add_gaussian_noise(plane, 0.05, 7).col(2);
  Options o;
  o.gamma = 0.02;
  const auto sides = bipartition(3000, knn_links(noisy, o.k, o.sigma_p));
  Cloud out = noisy;
  for (int it = 0; it < 3; ++it) out = iterate(noisy, out, sides, o);
  std::cout << "      noise left on a plane: " << out.col(2).norm() / noisy.col(2).norm() << '\n';
  near("the noise of a plane goes down", out.col(2).norm() < 0.8 * noisy.col(2).norm(), 1, 0);
  return failures != 0;
}
