// Builds the graph of a cloud with 6 features (position, normal) and M = I.
#include <algorithm>
#include <chrono>
#include <iostream>

#include "graph.hpp"
#include "normals.hpp"

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: graph_stats CLOUD K EPS\n";
    return 2;
  }
  try {
    const Cloud Y = load_cloud(argv[1]);
    Features f(Y.rows(), 6);
    f << Y, estimate_normals(Y, 32);
    const auto start = std::chrono::steady_clock::now();
    const Patches p = build_patches(Y, int(Y.rows() / 2), std::stoi(argv[2]));
    const auto edges = connect_patches(Y, p, std::stoi(argv[3]));
    Eigen::VectorXd w = edge_weights(edges, p, f, Eigen::MatrixXd::Identity(6, 6));
    const SparseMatrix L = laplacian(p.members.size(), edges, w);
    const std::chrono::duration<double> time = std::chrono::steady_clock::now() - start;
    std::sort(w.begin(), w.end());
    std::cout << "nodes " << L.rows() << "  edges " << edges.size() << "  mean degree "
              << 2.0 * double(edges.size()) / double(L.rows()) << "  weights p10 " << w(w.size() / 10) << " p50 "
              << w(w.size() / 2) << " p90 " << w(w.size() * 9 / 10) << "  seconds " << time.count() << '\n';
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
