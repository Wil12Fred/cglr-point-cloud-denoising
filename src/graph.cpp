#include "graph.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "kdtree.hpp"

// Removes the component along the normal of the plane fitted to the points of a patch.
static Eigen::Matrix3d projection(const Cloud& cloud, const Patches& patches, int patch) {
  const auto members = patches.members.row(patch);
  Eigen::RowVector3d mean = Eigen::RowVector3d::Zero();
  for (int i : members) mean += cloud.row(i);
  mean /= double(members.size());
  Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
  for (int i : members) {
    const Eigen::RowVector3d d = cloud.row(i) - mean;
    cov += d.transpose() * d;
  }
  const Eigen::Vector3d n = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(cov).eigenvectors().col(0);
  return Eigen::Matrix3d::Identity() - n * n.transpose();
}

std::vector<Edge> connect_patches(const Cloud& cloud, const Patches& patches, int eps, Matching matching) {
  const auto& members = patches.members;
  const int count = static_cast<int>(members.rows()), width = static_cast<int>(members.cols());
  if (eps < 1 || eps >= count) throw std::runtime_error("graph: need 1 <= eps < number of patches");
  Cloud centers(count, 3);
  for (int i = 0; i < count; ++i) centers.row(i) = cloud.row(members(i, 0));
  const KdTree tree(centers);

  std::vector<std::uint64_t> found(std::size_t(count) * eps * width);  // a in the high half, b in the low
#pragma omp parallel for schedule(static)
  for (int s = 0; s < count; ++s) {
    std::size_t out = std::size_t(s) * eps * width;
    int used = 0;
    const bool plane = matching == Matching::plane;
    const Eigen::Matrix3d Q = plane ? projection(cloud, patches, s) : Eigen::Matrix3d::Identity();
    auto distance = [&](const Eigen::RowVector3d& d) { return plane ? (d * Q).squaredNorm() : d.squaredNorm(); };
    for (const auto& near : tree.nearest(centers.row(s), eps + 1)) {
      const int t = near.index;
      if (t == s || used == eps) continue;
      ++used;
      for (int i = 0; i < width; ++i) {
        const Eigen::RowVector3d p = cloud.row(members(s, i)) - centers.row(s);
        int best = 0;
        double best_d = distance(p - (cloud.row(members(t, 0)) - centers.row(t)));
        for (int j = 1; j < width; ++j) {
          const double d = distance(p - (cloud.row(members(t, j)) - centers.row(t)));
          if (d < best_d) best = j, best_d = d;
        }
        const std::uint64_t u = std::uint64_t(s) * width + i, v = std::uint64_t(t) * width + best;
        found[out++] = std::min(u, v) << 32 | std::max(u, v);
      }
    }
  }
  std::sort(found.begin(), found.end());
  found.erase(std::unique(found.begin(), found.end()), found.end());
  std::vector<Edge> edges(found.size());
  for (std::size_t e = 0; e < found.size(); ++e) edges[e] = {int(found[e] >> 32), int(found[e] & 0xffffffffu)};
  return edges;
}

Eigen::VectorXd edge_weights(const std::vector<Edge>& edges, const Patches& patches, const Features& features,
                             const Eigen::MatrixXd& M) {
  if (M.rows() != features.cols() || M.cols() != features.cols())
    throw std::runtime_error("graph: M must have one row and column per feature");
  const int* point = patches.members.data();
  const Eigen::Index count = static_cast<Eigen::Index>(edges.size());
  Eigen::VectorXd w(count);
#pragma omp parallel for schedule(static)
  for (Eigen::Index e = 0; e < count; ++e) {
    const Eigen::VectorXd g = (features.row(point[edges[e].a]) - features.row(point[edges[e].b])).transpose();
    w(e) = std::exp(-g.dot(M * g));
  }
  return w;
}

SparseMatrix laplacian(Eigen::Index nodes, const std::vector<Edge>& edges, const Eigen::VectorXd& weights) {
  if (weights.size() != Eigen::Index(edges.size())) throw std::runtime_error("graph: one weight per edge");
  std::vector<Eigen::Triplet<double>> entries;
  entries.reserve(2 * edges.size() + nodes);
  Eigen::VectorXd degree = Eigen::VectorXd::Zero(nodes);
  for (std::size_t e = 0; e < edges.size(); ++e) {
    const auto [a, b] = edges[e];
    const double w = weights(Eigen::Index(e));
    entries.emplace_back(a, b, -w);
    entries.emplace_back(b, a, -w);
    degree(a) += w;
    degree(b) += w;
  }
  for (Eigen::Index i = 0; i < nodes; ++i) entries.emplace_back(i, i, degree(i));
  SparseMatrix L(nodes, nodes);
  L.setFromTriplets(entries.begin(), entries.end());
  return L;
}
