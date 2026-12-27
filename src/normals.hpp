#pragma once
#include <vector>

#include "cloud.hpp"

// Unit normal of each point, by PCA: the eigenvector with the smallest eigenvalue of the
// covariance of its k nearest points (the point included). The sign is made consistent along
// a minimum spanning tree of the neighbour graph (Hoppe et al. 1992).
Cloud estimate_normals(const Cloud& cloud, int k);

// Makes the signs consistent along a minimum spanning tree of `graph`, with cost 1 - |n_i . n_j|.
// graph[i] lists the neighbours of point i and must be symmetric.
void orient_normals(const Cloud& cloud, const std::vector<std::vector<int>>& graph, Cloud& normals);
