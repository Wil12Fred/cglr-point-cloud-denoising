#include <algorithm>

#include "awlop.hpp"
#include "check.hpp"
#include "kdtree.hpp"

int main() {
  // Radius search against brute force.
  const Cloud cloud = Cloud::Random(2000, 3);
  const KdTree tree(cloud);
  int differ = 0;
  for (int i = 0; i < 50; ++i) {
    std::vector<int> got, want;
    for (const auto& n : tree.within(cloud.row(i), 0.3)) got.push_back(n.index);
    for (int j = 0; j < 2000; ++j)
      if ((cloud.row(j) - cloud.row(i)).norm() < 0.3) want.push_back(j);
    std::sort(got.begin(), got.end());
    differ += got != want;
  }
  near("radius search against brute force", differ, 0, 0);

  // Eq. 3 by hand: one projected point at the origin with normal z, two noisy points, no repulsion.
  // They are farther apart than sigma_p, so both densities are 1.
  Cloud q(2, 3), p = Cloud::Zero(1, 3), n(1, 3);
  q << 0.6, 0, 0, -0.8, 0, 0.2;
  n << 0, 0, 1;
  const double a = 1 / 0.6, b = std::exp(-0.04) / std::sqrt(0.68);
  const Cloud moved = awlop::project(q, p, n, 1, 0.45);
  near("attraction by hand, x", moved(0, 0), (0.6 * a - 0.8 * b) / (a + b), 1e-12);
  near("attraction by hand, z", moved(0, 2), 0.2 * b / (a + b), 1e-12);

  // Two projected points on the same noisy point: the repulsion moves each one mu times their distance.
  Cloud pair(2, 3), up(2, 3), one = Cloud::Zero(1, 3);
  pair << -0.1, 0, 0, 0.1, 0, 0;
  up << 0, 0, 1, 0, 0, 1;
  near("repulsion by hand", awlop::project(one, pair, up, 1, 0.45)(1, 0), 0.45 * 0.2, 1e-12);

  // Two faces of a right angle: the normals must not mix across the edge, but must inside a face.
  Cloud corner(4000, 3), normals(4000, 3);
  const Cloud r = Cloud::Random(4000, 3);
  for (int i = 0; i < 4000; ++i) {
    const double u = std::abs(r(i, 0)), v = r(i, 1);
    if (i % 2) corner.row(i) << u, v, 0, normals.row(i) << 0, 0, 1;
    else corner.row(i) << 0, v, u, normals.row(i) << 1, 0, 0;
  }
  const Cloud exact = normals;
  normals = add_gaussian_noise(normals, 0.05, 3).rowwise().normalized();
  const Cloud smooth = awlop::smooth_normals(corner, normals, 0.15, 15);
  near("smoothing lowers the error of the normals", (smooth - exact).norm() < 0.5 * (normals - exact).norm(), 1, 0);
  near("no normal is mixed across the edge", (smooth - exact).rowwise().norm().maxCoeff() < 0.1, 1, 0);

  // A noisy plane gets closer to the plane.
  Cloud plane = Cloud::Random(5000, 3), z = Cloud::Zero(5000, 3);
  plane.col(2).setZero();
  z.col(2).setOnes();
  const Cloud noisy = add_gaussian_noise(plane, 0.02, 4);
  Cloud out = noisy;
  for (int it = 0; it < 3; ++it) out = awlop::project(noisy, out, z, 0.1, 0.45);
  near("the noise of a plane is at least halved", out.col(2).norm() < 0.5 * noisy.col(2).norm(), 1, 0);
  return failures != 0;
}
