#include "patches.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <tuple>

#include "kdtree.hpp"

namespace {

std::vector<int> one_per_cube(const Cloud& cloud, double side) {
  const Eigen::RowVector3d lo = cloud.colwise().minCoeff();
  std::vector<std::tuple<std::int64_t, std::int64_t, std::int64_t, double, int>> cells(cloud.rows());
  for (int i = 0; i < cloud.rows(); ++i) {
    const Eigen::RowVector3d u = (cloud.row(i) - lo) / side, c = u.array().floor();
    cells[i] = {std::int64_t(c(0)), std::int64_t(c(1)), std::int64_t(c(2)), (u - c).array().operator-(0.5).square().sum(), i};
  }
  std::sort(cells.begin(), cells.end());
  std::vector<int> out;
  for (std::size_t i = 0; i < cells.size(); ++i) {
    const auto& [x, y, z, d, index] = cells[i];
    if (i == 0 || std::tie(x, y, z) != std::tie(std::get<0>(cells[i - 1]), std::get<1>(cells[i - 1]), std::get<2>(cells[i - 1])))
      out.push_back(index);
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace

std::vector<int> uniform_sampling(const Cloud& cloud, int target) {
  if (target < 1 || target > cloud.rows()) throw std::runtime_error("sampling: need 1 <= target <= number of points");
  double hi = bounding_box_diagonal(cloud) * 1.01, lo = hi * 1e-5;
  if (hi == 0) return {0};  // every point is the same
  std::vector<int> best;
  for (int step = 0; step < 24; ++step) {
    const double side = std::sqrt(lo * hi);
    auto pick = one_per_cube(cloud, side);
    const int count = static_cast<int>(pick.size());
    if (best.empty() || std::abs(count - target) < std::abs(int(best.size()) - target)) best = std::move(pick);
    if (std::abs(count - target) <= target / 200) break;
    (count > target ? lo : hi) = side;
  }
  return best;
}

Patches build_patches(const Cloud& cloud, int target, int K) {
  if (K < 1 || K >= cloud.rows()) throw std::runtime_error("patches: need 1 <= K < number of points");
  std::vector<int> centers = uniform_sampling(cloud, target);
  const KdTree tree(cloud);
  const int width = K + 1, sampled = static_cast<int>(centers.size());

  auto fill = [&](int center, int* row) {
    const auto near = tree.nearest(cloud.row(center), width);
    row[0] = center;  // explicit: with repeated points another index could come first
    for (int j = 1, i = 0; j < width; ++i)
      if (near[i].index != center) row[j++] = near[i].index;
  };
  std::vector<int> members(std::size_t(sampled) * width);
#pragma omp parallel for schedule(static)
  for (int i = 0; i < sampled; ++i) fill(centers[i], &members[std::size_t(i) * width]);

  std::vector<char> covered(cloud.rows(), 0);
  for (int p : members) covered[p] = 1;
  std::vector<int> row(width);
  for (int p = 0; p < cloud.rows(); ++p) {
    if (covered[p]) continue;
    fill(p, row.data());
    for (int q : row) covered[q] = 1;
    members.insert(members.end(), row.begin(), row.end());
  }
  Patches out;
  out.sampled = sampled;
  out.members = Eigen::Map<const decltype(out.members)>(members.data(), Eigen::Index(members.size() / width), width);
  return out;
}

SparseMatrix Patches::selection(Eigen::Index points) const {
  SparseMatrix T(members.size(), points);
  T.reserve(Eigen::VectorXi::Constant(members.size(), 1));
  for (Eigen::Index r = 0; r < members.size(); ++r) T.insert(r, members.data()[r]) = 1;
  T.makeCompressed();
  return T;
}

Cloud Patches::centers(const Cloud& cloud) const {
  Cloud C(members.size(), 3);
  for (Eigen::Index r = 0; r < C.rows(); ++r) C.row(r) = cloud.row(members(r / members.cols(), 0));
  return C;
}
