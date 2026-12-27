#pragma once
#include "graph.hpp"

// Weight of the regularizer in iteration `it` = 1, 2, ... (section 3.2): 0.2^it (e - 1)^(1 - it).
double gamma_schedule(int it);

// Solves A X = B by conjugate gradient with diagonal preconditioning, one system per column.
// A must be symmetric positive definite. X holds the starting point and receives the solution.
// Stops when every residual is below `tolerance` times its right-hand side. Returns the
// iterations used; throws if it does not converge.
int conjugate_gradient(const SparseMatrix& A, const Cloud& B, Cloud& X, double tolerance = 1e-7, int limit = 2000);

enum class Centers {
  known,  // C = patch centres read from `current`, known while solving: eq. 3.1
  joint   // extension, not in the thesis: c_i is a point of Y, so C = S Y is part of the unknown and the
          // system becomes (gamma (T-S)'L(T-S) + I) Y = data
};

// Solves (gamma T'LT + I) Y = data + gamma T'L C (eq. 3.1, with the missing LT restored).
// `data` is the cloud to stay close to: Y_i in algorithm 3. C holds the patch centres taken
// from `current`, which is also the starting point.
Cloud solve_cloud(const Cloud& data, const Cloud& current, const Patches& patches, const std::vector<Edge>& edges,
                  const Eigen::VectorXd& weights, double gamma, Centers centers = Centers::known, int* iterations = nullptr);
