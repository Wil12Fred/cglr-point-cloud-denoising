#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <set>

#include "check.hpp"
#include "graph.hpp"
#include "normals.hpp"

int main() {
  const int K = 8, eps = 5;
  const Cloud Y = Cloud::Random(300, 3);
  const Patches p = build_patches(Y, 60, K);
  const auto edges = connect_patches(Y, p, eps);
  const int M = int(p.members.rows()), width = K + 1;
  const Cloud V = p.selection(Y.rows()) * Y - p.centers(Y);

  // Same edges as a direct reading of the definition.
  std::set<std::pair<int, int>> want;
  for (int s = 0; s < M; ++s) {
    std::vector<std::pair<double, int>> others;
    for (int t = 0; t < M; ++t)
      if (t != s) others.push_back({(Y.row(p.members(s, 0)) - Y.row(p.members(t, 0))).squaredNorm(), t});
    std::sort(others.begin(), others.end());
    for (int n = 0; n < eps; ++n)
      for (int i = 0; i < width; ++i) {
        const int a = s * width + i, first = others[n].second * width;
        int b = first;
        for (int j = first; j < first + width; ++j)
          if ((V.row(a) - V.row(j)).norm() < (V.row(a) - V.row(b)).norm()) b = j;
        want.insert({std::min(a, b), std::max(a, b)});
      }
  }
  int wrong = int(edges.size() != want.size()), centres = 0;
  for (const Edge& e : edges) {
    wrong += !want.count({e.a, e.b});
    centres += e.a % width == 0 && e.b % width == 0;
  }
  near("edges that differ from the definition", wrong, 0, 0);
  near("adjacent patches have their centres joined", centres >= M * eps / 2, 1, 0);

  // The same reading with the positions projected on the plane fitted to the first patch, whose
  // normal is taken here from an SVD.
  std::set<std::pair<int, int>> on_plane;
  for (int s = 0; s < M; ++s) {
    const Eigen::MatrixXd block = V.middleRows(s * width, width);
    const Eigen::MatrixXd centred = block.rowwise() - block.colwise().mean();
    const Eigen::Vector3d n = Eigen::JacobiSVD<Eigen::MatrixXd>(centred, Eigen::ComputeThinV).matrixV().col(2);
    auto apart = [&](int a, int b) {
      const Eigen::Vector3d d = (V.row(a) - V.row(b)).transpose();
      return (d - n * n.dot(d)).norm();
    };
    std::vector<std::pair<double, int>> others;
    for (int t = 0; t < M; ++t)
      if (t != s) others.push_back({(Y.row(p.members(s, 0)) - Y.row(p.members(t, 0))).squaredNorm(), t});
    std::sort(others.begin(), others.end());
    for (int k = 0; k < eps; ++k)
      for (int i = 0; i < width; ++i) {
        const int a = s * width + i, first = others[k].second * width;
        int b = first;
        for (int j = first; j < first + width; ++j)
          if (apart(a, j) < apart(a, b)) b = j;
        on_plane.insert({std::min(a, b), std::max(a, b)});
      }
  }
  const auto projected = connect_patches(Y, p, eps, Matching::plane);
  int wrong_plane = int(projected.size() != on_plane.size());
  for (const Edge& e : projected) wrong_plane += !on_plane.count({e.a, e.b});
  near("edges on the plane that differ from the definition", wrong_plane, 0, 0);
  near("the plane changes some edges", on_plane != want, 1, 0);

  // Weight by hand: g = (1, 2), M = [2 0.5; 0.5 1], g'Mg = 2 + 2 + 4 = 8.
  Patches two;
  two.members.resize(2, 1);
  two.members << 0, 1;
  Features f2(2, 2);
  f2 << 1, 2, 0, 0;
  Eigen::MatrixXd M2(2, 2);
  M2 << 2, 0.5, 0.5, 1;
  near("weight by hand", edge_weights({{0, 1}}, two, f2, M2)(0), std::exp(-8.0), 1e-15);

  // The Laplacian.
  Features f(Y.rows(), 3);
  f = Y;
  const Eigen::VectorXd w = edge_weights(edges, p, f, Eigen::MatrixXd::Identity(3, 3));
  const SparseMatrix L = laplacian(V.rows(), edges, w);
  const Eigen::MatrixXd dense(L);
  near("L is symmetric", (dense - dense.transpose()).norm(), 0, 0);
  near("rows of L add up to 0", dense.rowwise().sum().norm(), 0, 1e-11);
  near("L has no negative eigenvalue", std::min(0.0, Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(dense).eigenvalues()(0)), 0, 1e-10);
  double sum = 0;
  for (std::size_t e = 0; e < edges.size(); ++e) sum += w(Eigen::Index(e)) * (V.row(edges[e].a) - V.row(edges[e].b)).squaredNorm();
  near("tr(V'LV) is the weighted sum over edges", (V.transpose() * (L * V)).trace(), sum, 1e-9 * sum);

  // Two faces of a box meeting at a right angle: the normals must cut the links across the crease.
  Cloud box(4000, 3);
  box = (Cloud::Random(4000, 3).array() + 1) / 2;
  box.topRows(2000).col(2).setZero();
  box.bottomRows(2000).col(0).setZero();
  const Patches bp = build_patches(box, 2000, 10);
  const auto be = connect_patches(box, bp, 8);
  Features bf(4000, 6);
  bf << box, estimate_normals(box, 12);
  const Eigen::VectorXd bw = edge_weights(be, bp, bf, Eigen::MatrixXd::Identity(6, 6));
  double same = 0, across = 0;
  int n_same = 0, n_across = 0;
  for (std::size_t e = 0; e < be.size(); ++e) {
    const int i = bp.members.data()[be[e].a], j = bp.members.data()[be[e].b];
    // Away from the crease, where a normal belongs clearly to one face.
    if (std::abs(bf.row(i).tail(3).cwiseAbs().maxCoeff() - 1) > 1e-6 || std::abs(bf.row(j).tail(3).cwiseAbs().maxCoeff() - 1) > 1e-6) continue;
    if ((i < 2000) == (j < 2000)) same += bw(Eigen::Index(e)), ++n_same;
    else across += bw(Eigen::Index(e)), ++n_across;
  }
  near("there are edges across the crease", n_across > 0, 1, 0);
  near("mean weight inside a face", same / n_same, 1, 0.05);
  near("mean weight across the crease, about exp(-2)", across / n_across, std::exp(-2.0), 0.03);
  return failures != 0;
}
