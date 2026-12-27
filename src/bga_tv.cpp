#include "bga_tv.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>

#include "kdtree.hpp"
#include "normals.hpp"

namespace bga {

std::vector<Link> knn_links(const Cloud& cloud, int k, double sigma_p) {
  const KdTree tree(cloud);
  const int n = int(cloud.rows());
  std::vector<std::vector<Link>> found(n);
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i)
    for (const auto& near : tree.nearest(cloud.row(i), k + 1))
      if (near.index != i)
        found[i].push_back({std::min(i, near.index), std::max(i, near.index), std::exp(-near.dist2 / (sigma_p * sigma_p))});
  std::vector<Link> links;
  for (const auto& f : found) links.insert(links.end(), f.begin(), f.end());
  std::sort(links.begin(), links.end(), [](const Link& a, const Link& b) { return a.i != b.i ? a.i < b.i : a.j < b.j; });
  links.erase(std::unique(links.begin(), links.end(), [](const Link& a, const Link& b) { return a.i == b.i && a.j == b.j; }),
              links.end());
  return links;
}

double divergence(const Eigen::MatrixXd& L, const Eigen::MatrixXd& LB, double delta) {
  const Eigen::Index n = L.rows();
  const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(n, n), Q = L + delta * I, QB = LB + delta * I;
  const Eigen::LLT<Eigen::MatrixXd> q(Q), qb(QB);
  const double log_ratio = 2 * (q.matrixLLT().diagonal().array().log().sum() - qb.matrixLLT().diagonal().array().log().sum());
  return (q.solve(QB).trace() + log_ratio - double(n)) / 2;
}

std::vector<char> bipartition(int points, const std::vector<Link>& links, double delta) {
  std::vector<std::vector<std::pair<int, double>>> graph(points);
  for (const Link& l : links) graph[l.i].emplace_back(l.j, l.w), graph[l.j].emplace_back(l.i, l.w);
  constexpr char none = 2;
  std::vector<char> side(points, none), seen(points, 0);
  std::vector<int> place(points, -1);  // row of a point in the local matrices
  char next = 0;                       // side of the next tie
  for (int start = 0; start < points; ++start) {
    if (seen[start]) continue;
    std::queue<int> queue;
    queue.push(start);
    seen[start] = 1;
    while (!queue.empty()) {
      const int p = queue.front();
      queue.pop();
      std::vector<int> local{p};
      for (const auto& [j, w] : graph[p]) {
        if (side[j] != none) local.push_back(j);
        if (!seen[j]) seen[j] = 1, queue.push(j);
      }
      const int n = int(local.size());
      for (int a = 0; a < n; ++a) place[local[a]] = a;
      Eigen::MatrixXd L = Eigen::MatrixXd::Zero(n, n), sides[2] = {L, L};
      auto add = [](Eigen::MatrixXd& M, int a, int b, double w) {
        M(a, a) += w, M(b, b) += w, M(a, b) -= w, M(b, a) -= w;
      };
      for (int a = 0; a < n; ++a)
        for (const auto& [j, w] : graph[local[a]]) {
          const int b = place[j];
          if (b <= a) continue;
          add(L, a, b, w);
          for (char s : {0, 1})
            if ((a == 0 ? s : side[local[a]]) != side[j]) add(sides[int(s)], a, b, w);
        }
      for (int a : local) place[a] = -1;
      const double red = divergence(L, sides[0], delta), blue = divergence(L, sides[1], delta);
      if (std::abs(red - blue) <= 1e-9 * (1 + std::abs(red))) side[p] = next, next = char(1 - next);
      else side[p] = red < blue ? 0 : 1;
    }
  }
  return side;
}

Cloud LinearNormals::at(const Cloud& points) const {
  Cloud n(points.rows(), 3);
  for (Eigen::Index i = 0; i < n.rows(); ++i) n.row(i) = points.row(i) * A[i].transpose() + b.row(i);
  return n;
}

LinearNormals linear_normals(const Cloud& points, const Cloud& other_side, int k) {
  if (points.rows() <= k || other_side.rows() < 2) throw std::runtime_error("bga-tv: too few points on one side");
  const KdTree tree(other_side);
  const int n = int(points.rows());
  LinearNormals out{std::vector<Eigen::Matrix3d>(n), Cloud(n, 3)};
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i) {
    const Eigen::RowVector3d p = points.row(i);
    const auto near = tree.nearest(p, 16);
    // (p - pk) x (pk - pl) = p x u - pk x u, with u = pk - pl. Below a sine of 0.1 the three points
    // count as being on a line; if every candidate does, the widest angle is used.
    Eigen::RowVector3d pk = other_side.row(near[0].index), u = Eigen::RowVector3d::Zero();
    double widest = -1;
    for (std::size_t c = 1; c < near.size() && widest < 0.1; ++c) {
      const Eigen::RowVector3d pl = other_side.row(near[c].index);
      const double lengths = (p - pk).norm() * (p - pl).norm();
      const double sine = lengths > 0 ? (p - pk).cross(p - pl).norm() / lengths : 0;
      if (sine > widest) widest = sine, u = pk - pl;
    }
    const double length = (p - pk).cross(u).norm();
    const double scale = length > 0 ? 1 / length : 0;  // no plane: the normal is zero and does not move
    out.A[i] << 0, u.z(), -u.y(), -u.z(), 0, u.x(), u.y(), -u.x(), 0;
    out.A[i] *= scale;
    out.b.row(i) = -scale * pk.cross(u);
  }
  // alpha of eq. 7: the sign that the orientation leaves in each normal.
  std::vector<std::vector<int>> graph(n);
  for (const Link& l : knn_links(points, k, 1)) graph[l.i].push_back(l.j), graph[l.j].push_back(l.i);
  const Cloud before = out.at(points);
  Cloud after = before;
  orient_normals(points, graph, after);
  for (int i = 0; i < n; ++i)
    if (before.row(i).dot(after.row(i)) < 0) out.A[i] *= -1, out.b.row(i) *= -1;
  return out;
}

int minimize_total_variation(const Cloud& q, const LinearNormals& normals, const std::vector<Link>& links, double gamma,
                             double rho, Cloud& p, double tolerance, int limit) {
  const int n = int(q.rows()), edges = int(links.size());
  // Links of each point, to gather B'x in parallel. The sign says which end of the link it is.
  std::vector<std::vector<std::pair<int, double>>> ends(n);
  for (int e = 0; e < edges; ++e) ends[links[e].i].emplace_back(e, 1.0), ends[links[e].j].emplace_back(e, -1.0);
  auto differences = [&](const Cloud& x, const Cloud* b) {  // B x, plus v when b is given
    Cloud y(n, 3), d(edges, 3);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) y.row(i) = x.row(i) * normals.A[i].transpose();
    if (b) y += *b;
#pragma omp parallel for schedule(static)
    for (int e = 0; e < edges; ++e) d.row(e) = y.row(links[e].i) - y.row(links[e].j);
    return d;
  };
  auto transposed = [&](const Cloud& d) {  // B' d
    Cloud x(n, 3);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
      Eigen::RowVector3d sum = Eigen::RowVector3d::Zero();
      for (const auto& [e, sign] : ends[i]) sum += sign * d.row(e);
      x.row(i) = sum * normals.A[i];
    }
    return x;
  };
  auto system = [&](const Cloud& x) -> Cloud { return 2 * x + rho * transposed(differences(x, nullptr)); };
  std::vector<Eigen::Matrix3d> inverse(n);  // of the diagonal blocks, as preconditioner
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i)
    inverse[i] = (2 * Eigen::Matrix3d::Identity() + rho * double(ends[i].size()) * normals.A[i].transpose() * normals.A[i]).inverse();
  auto precondition = [&](const Cloud& r) {
    Cloud z(n, 3);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) z.row(i) = r.row(i) * inverse[i];
    return z;
  };

  const Cloud v = differences(Cloud::Zero(n, 3), &normals.b);
  Cloud m = differences(p, &normals.b), u = Cloud::Zero(edges, 3);
  for (int it = 1; it <= limit; ++it) {
    // p, eq. 13, by conjugate gradient.
    const Cloud before = p, right = 2 * q + rho * transposed(m - u - v);
    Cloud r = right - system(p), z = precondition(r), d = z;
    double rz = r.cwiseProduct(z).sum();
    const double goal = 1e-6 * right.norm();
    for (int step = 0; r.norm() > goal; ++step) {
      if (step == 2000) throw std::runtime_error("bga-tv: conjugate gradient did not converge");
      const Cloud Ad = system(d);
      const double alpha = rz / d.cwiseProduct(Ad).sum();
      p += alpha * d;
      r -= alpha * Ad;
      z = precondition(r);
      const double next = r.cwiseProduct(z).sum();
      d = z + (next / rz) * d;
      rz = next;
    }
    // m, eq. 14, and u, eq. 19.
    const Cloud target = differences(p, &normals.b) + u;
#pragma omp parallel for schedule(static)
    for (int e = 0; e < edges; ++e) {
      const double threshold = gamma * links[e].w / rho;
      for (int c = 0; c < 3; ++c) {
        const double x = target(e, c);
        m(e, c) = std::copysign(std::max(std::abs(x) - threshold, 0.0), x);
      }
    }
    // Converged when p rests and m = B p + v holds. p alone is not enough: it does not move in the first iteration.
    const double gap = (target - u - m).rowwise().norm().mean();
    u = target - m;
    if (gap < tolerance && (p - before).rowwise().norm().mean() < tolerance) return it;
  }
  return limit;
}

static Cloud rows(const Cloud& cloud, const std::vector<int>& index) {
  Cloud out(index.size(), 3);
  for (std::size_t i = 0; i < index.size(); ++i) out.row(Eigen::Index(i)) = cloud.row(index[i]);
  return out;
}

Cloud iterate(const Cloud& noisy, const Cloud& current, const std::vector<char>& side, const Options& o) {
  Cloud result = current;
  for (char s : {0, 1}) {
    std::vector<int> own, rest;
    for (int i = 0; i < int(side.size()); ++i) (side[i] == s ? own : rest).push_back(i);
    Cloud p = rows(result, own);
    minimize_total_variation(rows(noisy, own), linear_normals(p, rows(result, rest), o.k), knn_links(p, o.k, o.sigma_p), o.gamma,
                             o.rho, p);
    for (std::size_t i = 0; i < own.size(); ++i) result.row(own[i]) = p.row(Eigen::Index(i));
  }
  return result;
}

}  // namespace bga
