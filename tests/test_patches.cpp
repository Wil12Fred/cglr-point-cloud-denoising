#include <set>

#include "check.hpp"
#include "patches.hpp"

static void check_patches(const char* name, const Cloud& Y, int target, int K) {
  std::cout << "-- " << name << '\n';
  const Patches p = build_patches(Y, target, K);
  const SparseMatrix T = p.selection(Y.rows());
  const Eigen::Index M = p.members.rows(), N = Y.rows();
  const Cloud V = T * Y - p.centers(Y);
  near("size of T: rows", double(T.rows()), double((K + 1) * M), 0);
  near("one 1 per row of T", (T * Eigen::VectorXd::Ones(N) - Eigen::VectorXd::Ones(T.rows())).norm() + double(T.nonZeros() - T.rows()), 0, 0);
  near("points outside every patch", double((T.transpose() * Eigen::VectorXd::Ones(T.rows())).cwiseEqual(0).count()), 0, 0);
  near("M <= N <= (K+1)M", M <= N && N <= (K + 1) * M, 1, 0);
  double centre = 0;
  int repeated = 0;
  for (Eigen::Index i = 0; i < M; ++i) {
    centre += V.row(i * (K + 1)).norm();
    repeated += std::set<int>(p.members.row(i).begin(), p.members.row(i).end()).size() != std::size_t(K + 1);
  }
  near("centre of every patch is the origin", centre, 0, 0);
  near("patches with a repeated member", repeated, 0, 0);
}

int main() {
  Cloud sphere = add_gaussian_noise(Cloud::Zero(20000, 3), 1, 3);
  sphere.rowwise().normalize();
  near("sampling gets close to the target", double(uniform_sampling(sphere, 5000).size()), 5000, 50);
  check_patches("sphere, many centres", sphere, 10000, 10);
  check_patches("sphere, few centres: coverage must add more", sphere, 200, 10);
  check_patches("grid with repeated points", (Cloud::Random(2000, 3) * 3).array().round(), 300, 12);

  // Moving the whole cloud must not change V: that is what subtracting the centre is for.
  const Patches p = build_patches(sphere, 5000, 10);
  const SparseMatrix T = p.selection(sphere.rows());
  Cloud moved = sphere;
  moved.rowwise() += Eigen::RowVector3d(10, -4, 7);
  near("V does not depend on position", ((T * moved - p.centers(moved)) - (T * sphere - p.centers(sphere))).norm(), 0, 1e-9);
  return failures != 0;
}
