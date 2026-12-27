#pragma once
#include "cloud.hpp"

// Unit normal of each point, by PCA: the eigenvector with the smallest eigenvalue of the
// covariance of its k nearest points (the point included). The sign is made consistent along
// a minimum spanning tree of the neighbour graph (Hoppe et al. 1992).
Cloud estimate_normals(const Cloud& cloud, int k);
