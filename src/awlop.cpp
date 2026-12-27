#include "awlop.hpp"

#include <cmath>

#include "kdtree.hpp"

namespace awlop {

double spacing(const Cloud& cloud) { return bounding_box_diagonal(cloud) / std::sqrt(double(cloud.rows())); }

Cloud smooth_normals(const Cloud& points, const Cloud& normals, double sigma_p, double sigma_n) {
  const KdTree tree(points);
  const double angle = 1 - std::cos(sigma_n * std::acos(-1.0) / 180);
  Cloud out(points.rows(), 3);
#pragma omp parallel for schedule(dynamic, 256)
  for (Eigen::Index i = 0; i < points.rows(); ++i) {
    Eigen::RowVector3d sum = Eigen::RowVector3d::Zero();
    for (const auto& near : tree.within(points.row(i), sigma_p)) {
      const double turn = (1 - normals.row(i).dot(normals.row(near.index))) / angle;
      sum += std::exp(-near.dist2 / (sigma_p * sigma_p) - turn * turn) * normals.row(near.index);
    }
    out.row(i) = sum.normalized();  // the point itself has weight 1, so the sum is not zero
  }
  return out;
}

// 1 + sum of theta over the other points closer than sigma_p.
static Eigen::VectorXd density(const Cloud& points, const KdTree& tree, double sigma_p) {
  Eigen::VectorXd out(points.rows());
#pragma omp parallel for schedule(dynamic, 256)
  for (Eigen::Index i = 0; i < points.rows(); ++i) {
    double sum = 0;  // the point itself adds the 1
    for (const auto& near : tree.within(points.row(i), sigma_p)) sum += std::exp(-near.dist2 / (sigma_p * sigma_p));
    out(i) = sum;
  }
  return out;
}

Cloud project(const Cloud& noisy, const Cloud& points, const Cloud& normals, double sigma_p, double mu) {
  const KdTree noisy_tree(noisy), tree(points);
  const Eigen::VectorXd v = density(noisy, noisy_tree, sigma_p), w = density(points, tree, sigma_p);
  const double s2 = sigma_p * sigma_p;
  // The weights have 1 / distance. A point on top of another one is skipped: at the start every
  // projected point is a noisy point, and would otherwise stay there for ever.
  const double same = 1e-12 * s2;
  Cloud out(points.rows(), 3);
#pragma omp parallel for schedule(dynamic, 256)
  for (Eigen::Index i = 0; i < points.rows(); ++i) {
    const Eigen::RowVector3d p = points.row(i);
    Eigen::RowVector3d attraction = Eigen::RowVector3d::Zero(), repulsion = attraction;
    double total = 0, spread = 0;
    for (const auto& near : noisy_tree.within(p, sigma_p)) {
      if (near.dist2 <= same) continue;
      const Eigen::RowVector3d q = noisy.row(near.index);
      const double height = normals.row(i).dot(p - q);
      const double a = std::exp(-height * height / s2) / (std::sqrt(near.dist2) * v(near.index));
      attraction += a * q;
      total += a;
    }
    for (const auto& near : tree.within(p, sigma_p)) {
      if (near.dist2 <= same) continue;
      const double b = w(near.index) * std::exp(-near.dist2 / s2) / std::sqrt(near.dist2);
      repulsion += b * (p - points.row(near.index));
      spread += b;
    }
    out.row(i) = total > 0 ? Eigen::RowVector3d(attraction / total) : p;
    if (spread > 0) out.row(i) += mu * repulsion / spread;
  }
  return out;
}

}  // namespace awlop
