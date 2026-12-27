// Builds the patches of a cloud and reports how they cover it.
#include <chrono>
#include <iostream>

#include "kdtree.hpp"
#include "patches.hpp"

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: patch_stats CLOUD K CENTERS_FRACTION   (for example 10 0.5)\n";
    return 2;
  }
  try {
    const Cloud Y = load_cloud(argv[1]);
    const auto start = std::chrono::steady_clock::now();
    const Patches p = build_patches(Y, std::max(1, int(std::stod(argv[3]) * double(Y.rows()))), std::stoi(argv[2]));
    const SparseMatrix T = p.selection(Y.rows());
    const Cloud V = T * Y - p.centers(Y);
    const std::chrono::duration<double> time = std::chrono::steady_clock::now() - start;
    const Eigen::VectorXd uses = T.transpose() * Eigen::VectorXd::Ones(T.rows());
    std::cout << "N " << Y.rows() << "  M " << p.members.rows() << "  added for coverage " << p.members.rows() - p.sampled
              << "  patches per point min " << uses.minCoeff() << " mean " << uses.mean() << " max " << uses.maxCoeff()
              << "  mean radius " << V.rowwise().norm().mean() << "  seconds " << time.count() << '\n';
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
