#include "stability.hpp"

#include <stdexcept>

Eigen::VectorXd influence(const Patches& patches, const Cloud& E) {
  const Eigen::VectorXd e = E.rowwise().norm();
  Eigen::VectorXd sum = Eigen::VectorXd::Zero(e.size()), count = sum;
  for (Eigen::Index i = 0; i < patches.members.rows(); ++i) {
    double mean = 0;
    for (int p : patches.members.row(i)) mean += e(p);
    mean /= double(patches.members.cols());
    for (int p : patches.members.row(i)) {
      if (mean > 0) sum(p) += e(p) / mean;
      count(p) += 1;
    }
  }
  if ((count.array() == 0).any()) throw std::runtime_error("stability: a point belongs to no patch");
  return sum.cwiseQuotient(count);
}

Stability::Stability(Eigen::Index points, double initial)
    : ps(Eigen::VectorXd::Constant(points, initial)), s((-ps.array()).exp()) {}

void Stability::update(const Eigen::VectorXd& influence) {
  ps = ps.cwiseProduct(influence);
  s = (-ps.array()).exp();
}

Cloud estimate_next(const Cloud& Y, const Cloud& E, const Eigen::VectorXd& s, double psi) {
  const Cloud next = E.array().colwise() * (psi * s.array());  // E'
  return Y - Cloud(next.array().colwise() * s.array());
}

void align_signs(Cloud& normals, const Cloud& reference) {
  for (Eigen::Index i = 0; i < normals.rows(); ++i)
    if (normals.row(i).dot(reference.row(i)) < 0) normals.row(i) *= -1;
}
