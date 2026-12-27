#pragma once
#include <Eigen/Sparse>
#include <vector>

#include "cloud.hpp"

using SparseMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;

// About `target` indices of points spread evenly: the space is cut into equal cubes and each
// occupied cube gives the point closest to its centre. The cube size is searched by bisection.
std::vector<int> uniform_sampling(const Cloud& cloud, int target);

// M patches of K + 1 points (section 2.1).
struct Patches {
  // Row i: the centre of patch i, then its K nearest neighbours. Entries index the cloud.
  Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> members;
  int sampled = 0;  // the first `sampled` patches come from the sampling, the rest from coverage

  // T: row i(K+1) + j has a single 1, in the column of member j of patch i.
  SparseMatrix selection(Eigen::Index points) const;
  // C: the centre of patch i repeated in its K + 1 rows, so that V = T Y - C.
  Cloud centers(const Cloud& cloud) const;
};

// Samples about `target` centres and builds their patches. Points left out of every patch
// become centres too, because the union of the patches must be the whole cloud.
Patches build_patches(const Cloud& cloud, int target, int K);
