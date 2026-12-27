#pragma once
#include <vector>

#include "patches.hpp"

// One feature vector per point of the cloud, one per row.
using Features = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// The nodes of the graph are the rows of V, so a point has one node in each of its patches.
struct Edge {
  int a, b;  // a < b
  bool operator==(const Edge& o) const { return a == o.a && b == o.b; }
};

// Joins each patch with the `eps` patches whose centres are closest, and each of its points with
// the point of the other patch that has the closest position relative to the centre (eq. 2.1).
// The graph is undirected: an edge found from both sides appears once.
// Matching::plane is an extension, not in the thesis: it compares the positions projected on the plane fitted
// to the first patch, as Zeng et al. (arXiv 1803.07252, sec. V) do without interpolation.
enum class Matching { euclidean, plane };
std::vector<Edge> connect_patches(const Cloud& cloud, const Patches& patches, int eps, Matching matching = Matching::euclidean);

// w = exp(-g' M g), with g the difference between the features of the two points (eq. 2.5).
Eigen::VectorXd edge_weights(const std::vector<Edge>& edges, const Patches& patches, const Features& features,
                             const Eigen::MatrixXd& M);

// L = D - W.
SparseMatrix laplacian(Eigen::Index nodes, const std::vector<Edge>& edges, const Eigen::VectorXd& weights);
