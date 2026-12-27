#pragma once
#include <vector>

#include "cloud.hpp"

// BGA-TV, Dinesh, Cheung, Bajic and Yang, "Fast 3D Point Cloud Denoising via Bipartite Graph
// Approximation & Total Variation" (arXiv 1804.10831). Equation numbers are those of that paper.
namespace bga {

struct Link {
  int i, j;  // i < j
  double w;  // exp(-|p_i - p_j|^2 / sigma_p^2), eq. 1
};
// Links of the k-nearest-neighbour graph, each one once.
std::vector<Link> knn_links(const Cloud& cloud, int k, double sigma_p);

// Kullback-Leibler divergence of eq. 3 between the Gaussian fields with precisions L + delta I and
// LB + delta I.
double divergence(const Eigen::MatrixXd& L, const Eigen::MatrixXd& LB, double delta);

// Side (0 red, 1 blue) of each point, assigned one by one in breadth-first order. The point goes to
// the side whose graph, without the links inside a side, has the smaller divergence; ties alternate.
// The divergence is computed on the point and its neighbours that already have a side: over the
// whole cloud it would need the inverse of an N x N matrix for every point.
std::vector<char> bipartition(int points, const std::vector<Link>& links, double delta = 0.01);

// Eqs. 4 to 8: n_i = A_i p_i + b_i, the normal of the plane through a point and its two nearest
// points of the other side that are not on a line with it.
struct LinearNormals {
  std::vector<Eigen::Matrix3d> A;
  Cloud b;
  Cloud at(const Cloud& points) const;
};
LinearNormals linear_normals(const Cloud& points, const Cloud& other_side, int k);

// Eq. 9 by ADMM (eqs. 12 to 19): min |q - p|^2 + gamma sum w |n_i - n_j|_1. `p` holds the starting
// point and receives the solution. Eq. 14 is separable, so the limit of the iterations of eq. 18 is
// taken in closed form: soft thresholding with gamma w / rho. Returns the iterations.
int minimize_total_variation(const Cloud& q, const LinearNormals& normals, const std::vector<Link>& links, double gamma,
                             double rho, Cloud& p, double tolerance = 1e-4, int limit = 100);

struct Options {
  int k = 8;
  double sigma_p = 1.5, rho = 5, gamma = 0.05;
};
// One pass over the red points and one over the blue ones. `current` is the estimate so far.
Cloud iterate(const Cloud& noisy, const Cloud& current, const std::vector<char>& side, const Options& options);

}  // namespace bga
