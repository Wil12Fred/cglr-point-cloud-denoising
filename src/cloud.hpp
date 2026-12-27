#pragma once
#include <Eigen/Dense>
#include <cstdint>
#include <string>

// N points, one per row: the matrices P, Y and E of section 2.1.
using Cloud = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

// Reads .xyz, .obj (vertices only) or binary little-endian .ply. Throws std::runtime_error.
Cloud load_cloud(const std::string& path);
void save_xyz(const std::string& path, const Cloud& cloud);

// n different points chosen at random, in their original order.
Cloud subsample(const Cloud& cloud, Eigen::Index n, std::uint64_t seed);

double bounding_box_diagonal(const Cloud& cloud);

// P = Y + E, with every entry of E drawn from N(0, sigma^2). sigma is in the cloud's own units.
Cloud add_gaussian_noise(const Cloud& Y, double sigma, std::uint64_t seed);
