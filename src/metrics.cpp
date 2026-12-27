#include "metrics.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

#include "kdtree.hpp"
#include "normals.hpp"

static void check(const Cloud& a, const Cloud& b) {
  if (a.rows() != b.rows() || a.rows() == 0) throw std::runtime_error("metrics: clouds must have the same size");
}

double mean_distance(const Cloud& truth, const Cloud& result) {
  check(truth, result);
  return (truth - result).rowwise().norm().mean();
}

double snr(const Cloud& truth, const Cloud& result) {
  check(truth, result);
  return 20.0 * std::log10(truth.squaredNorm() / (truth - result).squaredNorm());
}

double mean_normal_angle(const Cloud& a, const Cloud& b) {
  check(a, b);
  double sum = 0;
  for (Eigen::Index i = 0; i < a.rows(); ++i) {
    const Eigen::Vector3d u = a.row(i), v = b.row(i);
    sum += std::atan2(u.cross(v).norm(), std::abs(u.dot(v)));  // accurate for tiny angles too
  }
  return sum / double(a.rows()) * 180.0 / std::acos(-1.0);
}

static double one_way(const Cloud& from, const Cloud& to) {
  const KdTree tree(to);
  double sum = 0;
#pragma omp parallel for reduction(+ : sum) schedule(static)
  for (Eigen::Index i = 0; i < from.rows(); ++i) sum += std::sqrt(tree.nearest(from.row(i), 1)[0].dist2);
  return sum / double(from.rows());
}

double mean_nearest_distance(const Cloud& a, const Cloud& b) { return (one_way(a, b) + one_way(b, a)) / 2; }

ErrorReport::ErrorReport(Cloud clean, int normal_neighbors)
    : clean_(std::move(clean)), clean_normals_(estimate_normals(clean_, 12)), neighbors_(normal_neighbors) {}

std::string ErrorReport::operator()(const Cloud& result) const { return (*this)(result, estimate_normals(result, neighbors_)); }

std::string ErrorReport::operator()(const Cloud& result, const Cloud& result_normals) const {
  std::ostringstream line;
  line << "D_mean " << mean_distance(clean_, result) << "  nearest " << mean_nearest_distance(clean_, result) << "  delta "
       << mean_normal_angle(clean_normals_, result_normals) << "  SNR " << snr(clean_, result);
  return line.str();
}
