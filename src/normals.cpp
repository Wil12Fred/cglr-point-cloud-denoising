#include "normals.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "kdtree.hpp"

namespace {

void orient(const Cloud& cloud, const std::vector<std::vector<int>>& graph, Cloud& normals) {
  // The highest point of a closed surface has its outward normal pointing up, so it is a
  // reliable place to start. Each connected component gets its own start.
  std::vector<int> by_height(cloud.rows());
  std::iota(by_height.begin(), by_height.end(), 0);
  std::stable_sort(by_height.begin(), by_height.end(), [&](int a, int b) { return cloud(a, 2) > cloud(b, 2); });

  using Edge = std::tuple<double, int, int>;  // cost, from, to
  std::vector<char> done(cloud.rows(), 0);
  for (int start : by_height) {
    if (done[start]) continue;
    if (normals(start, 2) < 0) normals.row(start) *= -1;
    std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>> queue;
    auto visit = [&](int i) {
      done[i] = 1;
      for (int j : graph[i])
        if (!done[j]) queue.emplace(1 - std::abs(normals.row(i).dot(normals.row(j))), i, j);
    };
    visit(start);
    while (!queue.empty()) {
      const auto [cost, from, to] = queue.top();
      queue.pop();
      if (done[to]) continue;
      if (normals.row(from).dot(normals.row(to)) < 0) normals.row(to) *= -1;
      visit(to);
    }
  }
}

}  // namespace

Cloud estimate_normals(const Cloud& cloud, int k) {
  if (k < 3 || k > cloud.rows()) throw std::runtime_error("normals: need 3 <= k <= number of points");
  const KdTree tree(cloud);
  const int n = static_cast<int>(cloud.rows());
  Cloud normals(n, 3);
  std::vector<std::vector<int>> graph(n);

#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i) {
    const auto near = tree.nearest(cloud.row(i), k);
    Eigen::RowVector3d mean = Eigen::RowVector3d::Zero();
    for (const auto& p : near) mean += cloud.row(p.index);
    mean /= k;
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (const auto& p : near) {
      const Eigen::RowVector3d d = cloud.row(p.index) - mean;
      cov += d.transpose() * d;
      if (p.index != i) graph[i].push_back(p.index);
    }
    // Eigenvalues come in increasing order: column 0 is the direction of least spread.
    normals.row(i) = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(cov / k).eigenvectors().col(0).transpose();
  }

  // Being a neighbour is not mutual; the graph has to be.
  for (int i = 0; i < n; ++i)
    for (std::size_t e = 0, own = std::min<std::size_t>(graph[i].size(), k); e < own; ++e) {
      const int j = graph[i][e];
      if (std::find(graph[j].begin(), graph[j].end(), i) == graph[j].end()) graph[j].push_back(i);
    }
  orient(cloud, graph, normals);
  return normals;
}
