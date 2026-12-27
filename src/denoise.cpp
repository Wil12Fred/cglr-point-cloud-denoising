// The iterative filter. --method fgl is the baseline FGL-GLR (sections 2.2 and 2.3); --method
// cglr is the proposal, algorithm 3.
#include <chrono>
#include <iostream>
#include <map>
#include <optional>

#include "metric.hpp"
#include "metrics.hpp"
#include "normals.hpp"
#include "solver.hpp"
#include "stability.hpp"

int main(int argc, char** argv) {
  std::map<std::string, std::string> opt{
      {"--method", "cglr"}, {"--k", "10"},        {"--eps", "4"},       {"--iterations", ""}, {"--normals", "32"},
      {"--diagonal", "100"}, {"--gamma", ""},     {"--clean", ""},      {"--metric", "full"}, {"--margin", "0.1"},
      {"--trace", "6"},     {"--centers", "known"}, {"--matching", "euclidean"},
      {"--data", "previous"}, {"--threshold", "0.35"}, {"--ps", "2"},   {"--psi", "1"}};
  bool bad = argc < 3 || argc % 2 == 0;
  for (int i = 3; i + 1 < argc; i += 2) bad |= !opt.count(argv[i]), opt[argv[i]] = argv[i + 1];
  auto one_of = [&](const char* name, std::initializer_list<const char*> values) {
    for (const char* v : values)
      if (opt[name] == v) return;
    bad = true;
  };
  one_of("--method", {"cglr", "fgl"});
  one_of("--metric", {"full", "diagonal", "fixed"});
  one_of("--data", {"previous", "noisy"});
  one_of("--centers", {"known", "joint"});
  one_of("--matching", {"euclidean", "plane"});
  if (bad) {
    std::cerr << "usage: denoise NOISY OUT.xyz [options]\n"
                 "Equation and table numbers are those of the thesis. An extension is not part of it.\n"
                 "  --method cglr|fgl   the proposal, or the baseline it starts from\n"
                 "  --k 10              neighbours of each patch centre (table 4.1)\n"
                 "  --eps 4             neighbouring patches\n"
                 "  --iterations N      fgl: iterations to run (3); cglr: safety limit (20)\n"
                 "  --threshold 0.35    cglr: stop when the mean stability reaches it\n"
                 "  --ps 2  --psi 1     cglr: initial influence parameter, and the constant of E'\n"
                 "  --trace 6           upper bound of trace(M)\n"
                 "  --margin 0.1        least distance of each diagonal entry of M to its Gershgorin radius\n"
                 "  --metric full|diagonal|fixed   learn M, only its diagonal, or keep it proportional to I\n"
                 "  --data previous|noisy          cloud each iteration stays close to: Y_i or P\n"
                 "  --centers known|joint          centres known while solving (eq. 3.1), or solved with Y (extension)\n"
                 "  --matching euclidean|plane     join points by distance (eq. 2.1), or on a plane (Zeng et al.; extension)\n"
                 "  --gamma G           same gamma in every iteration\n"
                 "  --normals 32        neighbours used for each normal\n"
                 "  --diagonal 100      size the cloud is scaled to while filtering, 0 = leave it\n"
                 "  --clean CLEAN       report the error against this cloud\n";
    return 2;
  }
  try {
    const bool cglr = opt["--method"] == "cglr";
    auto number = [&](const char* name) { return std::stod(opt[name]); };
    const int k = std::stoi(opt["--k"]), eps = std::stoi(opt["--eps"]), kn = std::stoi(opt["--normals"]);
    const int limit = opt["--iterations"].empty() ? (cglr ? 20 : 3) : std::stoi(opt["--iterations"]);
    const double trace_bound = number("--trace"), margin = number("--margin"), threshold = number("--threshold");

    Cloud P = load_cloud(argv[1]);
    const double scale = number("--diagonal") > 0 ? number("--diagonal") / bounding_box_diagonal(P) : 1;
    P *= scale;
    std::optional<ErrorReport> errors;
    if (!opt["--clean"].empty()) errors.emplace(load_cloud(opt["--clean"]) * scale, kn);
    const int F = cglr ? 12 : 6;
    Eigen::MatrixXd M = Eigen::MatrixXd::Identity(F, F) * (trace_bound / F);  // later iterations start from the previous M
    Cloud Y = P, E = Cloud::Zero(P.rows(), 3), normals = estimate_normals(Y, kn), old_normals = normals;
    Stability stability(P.rows(), number("--ps"));

    auto report = [&](int it, double gamma, double seconds) {
      std::cout << "it " << it << "  gamma " << gamma << "  s " << seconds;
      if (cglr) std::cout << "  stability " << stability.s.mean();
      if (errors) std::cout << "  " << (*errors)(Y, normals);
      std::cout << std::endl;
    };
    report(0, 0, 0);
    for (int it = 1; it <= limit && (!cglr || stability.s.mean() < threshold); ++it) {
      const auto start = std::chrono::steady_clock::now();
      // The graph is built on Y', the estimate of the next position (algorithm 2), and the centres
      // are c' = p - e' s, points of Y' too (sec. 3.1). The signal is V = T Y - C.
      const Cloud next = cglr ? estimate_next(Y, E, stability.s, number("--psi")) : Y;
      Features f(Y.rows(), F);
      if (cglr) f << Y, normals, E, normals - old_normals;
      else f << Y, normals;
      const bool joint = opt["--centers"] == "joint";
      const Cloud& centers = joint ? Y : next;  // joint: C = S Y
      const Patches patches = build_patches(next, int(Y.rows() / 2), k);
      const auto edges = connect_patches(next, patches, eps, opt["--matching"] == "plane" ? Matching::plane : Matching::euclidean);
      if (opt["--metric"] == "diagonal") optimize_diagonal(edge_terms(edges, patches, f, Y, centers), M, trace_bound, margin);
      if (opt["--metric"] == "full") learn_metric(edge_terms(edges, patches, f, Y, centers), M, trace_bound, margin);
      if (opt["--metric"] != "fixed") std::cout << "      diagonal of M: " << M.diagonal().transpose() << '\n';
      const Eigen::VectorXd w = edge_weights(edges, patches, f, M);
      const double gamma = opt["--gamma"].empty() ? gamma_schedule(it) : number("--gamma");
      Y = solve_cloud(opt["--data"] == "noisy" ? P : Y, centers, patches, edges, w, gamma,
                      joint ? Centers::joint : Centers::known);
      E = P - Y;
      old_normals = normals;
      normals = estimate_normals(Y, kn);
      align_signs(normals, old_normals);
      if (cglr) stability.update(influence(patches, E));
      report(it, gamma, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    save_xyz(argv[2], Y / scale);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
