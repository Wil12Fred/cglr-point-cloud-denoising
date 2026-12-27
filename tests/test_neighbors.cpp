#include <algorithm>
#include <vector>

#include "check.hpp"
#include "kdtree.hpp"
#include "metrics.hpp"
#include "normals.hpp"

static int mismatches(const Cloud& c, const Cloud& queries, int k) {
  const KdTree tree(c);
  int bad = 0;
  for (Eigen::Index q = 0; q < queries.rows(); ++q) {
    std::vector<Neighbor> all;
    for (int i = 0; i < c.rows(); ++i) all.push_back({(c.row(i) - queries.row(q)).squaredNorm(), i});
    std::sort(all.begin(), all.end());
    const auto got = tree.nearest(queries.row(q), k);
    const std::size_t want = std::min<std::size_t>(k, all.size());
    bool same = got.size() == want;
    for (std::size_t i = 0; same && i < want; ++i) same = got[i].index == all[i].index;
    bad += !same;
  }
  return bad;
}

int main() {
  // The tree must agree with checking every point.
  const Cloud random = Cloud::Random(3000, 3), queries = Cloud::Random(300, 3) * 1.5;
  near("kd-tree against brute force", mismatches(random, queries, 10), 0, 0);
  near("queries that are points", mismatches(random, random.topRows(300), 10), 0, 0);
  const Cloud grid = (random * 3).array().round();  // many repeated points and ties
  near("repeated points and ties", mismatches(grid, grid.topRows(300), 10), 0, 0);
  near("k larger than the cloud", mismatches(random.topRows(5), queries, 10), 0, 0);

  // Plane x + 2y + 2z = 0: its normal is (1, 2, 2) / 3.
  Cloud plane = random.topRows(1000), plane_n(1000, 3);
  const Eigen::RowVector3d n(1. / 3, 2. / 3, 2. / 3);
  plane -= (plane * n.transpose()) * n;
  plane_n.rowwise() = n;
  near("plane, degrees", mean_normal_angle(plane_n, estimate_normals(plane, 12)), 0, 1e-6);

  // Two separate spheres: the true normal is the direction from the centre.
  Cloud truth = add_gaussian_noise(Cloud::Zero(20000, 3), 1, 3);
  truth.rowwise().normalize();
  Cloud spheres = truth;
  spheres.bottomRows(10000).rowwise() += Eigen::RowVector3d(5, 0, 1);
  const Cloud got = estimate_normals(spheres, 16);
  near("spheres, degrees", mean_normal_angle(truth, got), 0, 1.5);
  near("spheres, normals pointing inward", ((truth.array() * got.array()).rowwise().sum() < 0).count(), 0, 0);

  // Angle worked out by hand: 0 (opposite sign) and 90 degrees.
  Cloud a(2, 3), b(2, 3);
  a << 1, 0, 0, 1, 0, 0;
  b << -1, 0, 0, 0, 1, 0;
  near("angle by hand", mean_normal_angle(a, b), 45, 1e-12);
  return failures != 0;
}
