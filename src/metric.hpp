#pragma once
#include "graph.hpp"

// What the learning of M needs from each edge (section 2.2).
struct EdgeTerms {
  Features g;         // g = f_i - f_j, one row per edge
  Eigen::VectorXd d;  // d = |z_i - z_j|^2, z = V = T Y - C being the signal of eq. 2.12
};
EdgeTerms edge_terms(const std::vector<Edge>& edges, const Patches& patches, const Features& features, const Cloud& cloud,
                     const Cloud& centers);  // cloud the patch centres C are read from

// Objective of eq. 2.6: sum of exp(-g' M g) d.
double metric_objective(const EdgeTerms& terms, const Eigen::MatrixXd& M);

// Closest point to v with m_k >= lower_k and sum(m) <= trace_bound.
Eigen::VectorXd project_diagonal(const Eigen::VectorXd& v, const Eigen::VectorXd& lower, double trace_bound);

// Eq. 2.7: optimizes the diagonal of M by proximal gradient, the rest of M fixed. Each entry
// must exceed its Gershgorin radius by at least `margin`, which keeps M positive definite, and
// trace(M) <= trace_bound. Stops when the objective improves by less than `tolerance` (relative).
// Returns the iterations.
int optimize_diagonal(const EdgeTerms& terms, Eigen::MatrixXd& M, double trace_bound, double margin = 0, double tolerance = 1e-5,
                      int limit = 500);

// Eq. 2.8: optimizes the entries of one row and column of M off the diagonal, the rest fixed.
// They stay in the ball |M21|^2 < theta m11, theta being the smallest eigenvalue of M22.
int optimize_row(const EdgeTerms& terms, Eigen::MatrixXd& M, int row, double tolerance = 1e-5, int limit = 500);

// Inner loop of algorithm 3: the diagonal, then every row off the diagonal (algorithm 1), until
// the objective of eq. 2.6 stops going down. The diagonal is left alone when its bounds exceed trace_bound.
// M holds the starting point and receives the best matrix found. Returns the passes.
int learn_metric(const EdgeTerms& terms, Eigen::MatrixXd& M, double trace_bound, double margin, int limit = 20);
