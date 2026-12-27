#include "kdtree.hpp"

#include <algorithm>
#include <numeric>

KdTree::KdTree(const Cloud& cloud) : cloud_(cloud), order_(cloud.rows()) {
  std::iota(order_.begin(), order_.end(), 0);
  if (!order_.empty()) build(0, static_cast<int>(order_.size()));
}

int KdTree::build(int begin, int end) {
  const int id = static_cast<int>(nodes_.size());
  nodes_.push_back({begin, end});
  if (end - begin <= 12) return id;

  Eigen::RowVector3d lo = cloud_.row(order_[begin]), hi = lo;
  for (int i = begin; i < end; ++i) {
    lo = lo.cwiseMin(cloud_.row(order_[i]));
    hi = hi.cwiseMax(cloud_.row(order_[i]));
  }
  int axis;
  if ((hi - lo).maxCoeff(&axis) == 0) return id;  // all points are equal

  const int mid = begin + (end - begin) / 2;
  std::nth_element(order_.begin() + begin, order_.begin() + mid, order_.begin() + end,
                   [&](int a, int b) { return cloud_(a, axis) < cloud_(b, axis); });
  const double split = cloud_(order_[mid], axis);
  const int left = build(begin, mid), right = build(mid, end);
  nodes_[id].axis = axis;
  nodes_[id].split = split;
  nodes_[id].left = left;
  nodes_[id].right = right;
  return id;
}

std::vector<Neighbor> KdTree::nearest(const Eigen::RowVector3d& query, int k) const {
  std::vector<Neighbor> heap;
  if (k <= 0 || nodes_.empty()) return heap;
  heap.reserve(k + 1);
  search(0, query, k, heap);
  std::sort_heap(heap.begin(), heap.end());
  return heap;
}

// heap is a max-heap with the best k found so far: its front is the worst of them.
void KdTree::search(int id, const Eigen::RowVector3d& q, std::size_t k, std::vector<Neighbor>& heap) const {
  const Node& node = nodes_[id];
  if (node.axis < 0) {
    for (int i = node.begin; i < node.end; ++i) {
      const Neighbor c{(cloud_.row(order_[i]) - q).squaredNorm(), order_[i]};
      if (heap.size() == k && !(c < heap.front())) continue;
      heap.push_back(c);
      std::push_heap(heap.begin(), heap.end());
      if (heap.size() > k) {
        std::pop_heap(heap.begin(), heap.end());
        heap.pop_back();
      }
    }
    return;
  }
  const double d = q(node.axis) - node.split;
  search(d < 0 ? node.left : node.right, q, k, heap);
  // The other side can only help if the splitting plane is closer than the worst neighbour.
  if (heap.size() < k || d * d <= heap.front().dist2) search(d < 0 ? node.right : node.left, q, k, heap);
}

std::vector<Neighbor> KdTree::within(const Eigen::RowVector3d& q, double radius) const {
  std::vector<Neighbor> found;
  std::vector<int> pending;
  if (!nodes_.empty()) pending.push_back(0);
  while (!pending.empty()) {
    const Node& node = nodes_[pending.back()];
    pending.pop_back();
    if (node.axis < 0) {
      for (int i = node.begin; i < node.end; ++i) {
        const double dist2 = (cloud_.row(order_[i]) - q).squaredNorm();
        if (dist2 < radius * radius) found.push_back({dist2, order_[i]});
      }
      continue;
    }
    if (q(node.axis) - radius <= node.split) pending.push_back(node.left);
    if (q(node.axis) + radius >= node.split) pending.push_back(node.right);
  }
  return found;
}
