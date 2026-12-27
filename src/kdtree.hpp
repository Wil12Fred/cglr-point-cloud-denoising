#pragma once
#include <vector>

#include "cloud.hpp"

struct Neighbor {
  double dist2;  // squared distance
  int index;
  bool operator<(const Neighbor& o) const { return dist2 < o.dist2 || (dist2 == o.dist2 && index < o.index); }
};

// k-d tree: each node splits its points in half at the median of the widest axis.
// Keeps a reference to the cloud, which must outlive the tree.
class KdTree {
 public:
  explicit KdTree(const Cloud& cloud);
  explicit KdTree(Cloud&&) = delete;

  // The k nearest points, closest first (fewer if the cloud is smaller).
  // A query that is itself a point of the cloud finds itself at distance 0.
  std::vector<Neighbor> nearest(const Eigen::RowVector3d& query, int k) const;
  // Every point closer than `radius`, in no particular order.
  std::vector<Neighbor> within(const Eigen::RowVector3d& query, double radius) const;

 private:
  struct Node {
    int begin, end;  // range in order_
    int axis = -1;   // -1 marks a leaf
    double split = 0;
    int left = -1, right = -1;
  };
  int build(int begin, int end);
  void search(int node, const Eigen::RowVector3d& q, std::size_t k, std::vector<Neighbor>& heap) const;

  const Cloud& cloud_;
  std::vector<int> order_;
  std::vector<Node> nodes_;
};
