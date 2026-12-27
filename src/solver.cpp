#include "solver.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

double gamma_schedule(int it) { return std::pow(0.2, it) * std::pow(std::exp(1.0) - 1, 1 - it); }

int conjugate_gradient(const SparseMatrix& A, const Cloud& B, Cloud& X, double tolerance, int limit) {
  using Row = Eigen::Array<double, 1, 3>;
  const Eigen::ArrayXd inverse = A.diagonal().array().inverse();
  const Row goal = (tolerance * tolerance) * B.colwise().squaredNorm().array();
  Cloud R = B - A * X, Z = R.array().colwise() * inverse, D = Z, Q(X.rows(), 3);
  Row rz = (R.array() * Z.array()).colwise().sum();
  for (int it = 0; it <= limit; ++it) {
    if ((R.colwise().squaredNorm().array() <= goal).all()) return it;
    Q.noalias() = A * D;
    const Row dq = (D.array() * Q.array()).colwise().sum();
    // A column that is already exact has D = 0: leave it as it is.
    const Row alpha = (dq > 0).select(rz / dq, 0.0);
    X.array() += D.array().rowwise() * alpha;
    R.array() -= Q.array().rowwise() * alpha;
    Z = R.array().colwise() * inverse;
    const Row next = (R.array() * Z.array()).colwise().sum();
    const Row beta = (rz > 0).select(next / rz, 0.0);
    D = Z.array() + D.array().rowwise() * beta;
    rz = next;
  }
  throw std::runtime_error("conjugate gradient did not converge");
}

static Cloud solve_joint(const Cloud& data, const Cloud& current, const Patches& patches,
                          const std::vector<Edge>& edges, const Eigen::VectorXd& weights, double gamma, int* iterations) {
  // Row r of T - S gives the position of one member relative to its own centre.
  const Eigen::Index rows = patches.members.size(), width = patches.members.cols();
  std::vector<Eigen::Triplet<double>> entries;
  for (Eigen::Index r = 0; r < rows; ++r)
    if (r % width != 0) {
      entries.emplace_back(r, patches.members.data()[r], 1.0);
      entries.emplace_back(r, patches.members(r / width, 0), -1.0);
    }
  SparseMatrix R(rows, data.rows()), I(data.rows(), data.rows());
  R.setFromTriplets(entries.begin(), entries.end());
  I.setIdentity();
  const SparseMatrix LR = laplacian(rows, edges, weights) * R, Rt = R.transpose();
  SparseMatrix A = Rt * LR;
  A = gamma * A + I;
  Cloud Y = current;
  const int used = conjugate_gradient(A, data, Y);
  if (iterations) *iterations = used;
  return Y;
}

Cloud solve_cloud(const Cloud& P, const Cloud& current, const Patches& patches, const std::vector<Edge>& edges,
                  const Eigen::VectorXd& weights, double gamma, Centers centers, int* iterations) {
  if (P.rows() != current.rows() || weights.size() != Eigen::Index(edges.size()))
    throw std::runtime_error("solver: sizes do not match");
  if (centers == Centers::joint) return solve_joint(P, current, patches, edges, weights, gamma, iterations);
  // T'LT is again a Laplacian, now between points: the edge (a, b) of V joins the points of a and b.
  // It is cheaper to add up the edges that fall on the same pair of points than to multiply matrices.
  const int* point = patches.members.data();
  const int width = static_cast<int>(patches.members.cols());
  struct Link {
    int i, j;
    double w;
  };
  std::vector<Link> links;
  links.reserve(edges.size());
  Cloud B = P;
  for (std::size_t e = 0; e < edges.size(); ++e) {
    const auto [a, b] = edges[e];
    const int i = point[a], j = point[b];
    if (i == j) continue;  // cancels out in T'LT and in T'LC
    const double w = weights(Eigen::Index(e));
    const Eigen::RowVector3d pull =
        gamma * w * (current.row(patches.members(a / width, 0)) - current.row(patches.members(b / width, 0)));
    B.row(i) += pull;
    B.row(j) -= pull;
    links.push_back({std::min(i, j), std::max(i, j), w});
  }
  std::sort(links.begin(), links.end(), [](const Link& x, const Link& y) { return x.i != y.i ? x.i < y.i : x.j < y.j; });
  std::vector<Edge> pairs;
  std::vector<double> sums;
  for (const Link& l : links) {
    if (pairs.empty() || !(pairs.back() == Edge{l.i, l.j})) {
      pairs.push_back({l.i, l.j});
      sums.push_back(0);
    }
    sums.back() += gamma * l.w;
  }
  SparseMatrix A = laplacian(P.rows(), pairs, Eigen::Map<const Eigen::VectorXd>(sums.data(), Eigen::Index(sums.size())));
  for (Eigen::Index i = 0; i < A.rows(); ++i) A.coeffRef(i, i) += 1;
  Cloud Y = current;
  const int used = conjugate_gradient(A, B, Y);
  if (iterations) *iterations = used;
  return Y;
}
