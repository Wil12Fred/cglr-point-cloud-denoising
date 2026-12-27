// BGA-TV, one of the methods the thesis compares with (section 4.2).
#include <chrono>
#include <iostream>
#include <map>
#include <optional>

#include "bga_tv.hpp"
#include "metrics.hpp"

int main(int argc, char** argv) {
  std::map<std::string, std::string> opt{{"--k", "8"}, {"--sigma-p", "1.5"}, {"--rho", "5"}, {"--gamma", "0.05"},
                                         {"--iterations", "5"}, {"--diagonal", "100"}, {"--normals", "32"}, {"--clean", ""}};
  bool bad = argc < 3 || argc % 2 == 0;
  for (int i = 3; i + 1 < argc; i += 2) bad |= !opt.count(argv[i]), opt[argv[i]] = argv[i + 1];
  if (bad) {
    std::cerr << "usage: denoise_bga_tv NOISY OUT.xyz [options]\n"
                 "  --k 8            neighbours in the graphs\n"
                 "  --sigma-p 1.5    width of the edge weights\n"
                 "  --rho 5          ADMM penalty\n"
                 "  --gamma 0.05     weight of the total variation\n"
                 "  --iterations 5   passes over both sides of the graph\n"
                 "  --diagonal 100   size the cloud is scaled to while filtering, 0 = leave it\n"
                 "  --clean CLEAN    report the error against this cloud\n"
                 "  --normals 32     neighbours used for the normals of that report\n";
    return 2;
  }
  try {
    auto number = [&](const char* name) { return std::stod(opt[name]); };
    bga::Options o;
    o.k = std::stoi(opt["--k"]), o.sigma_p = number("--sigma-p"), o.rho = number("--rho"), o.gamma = number("--gamma");
    Cloud P = load_cloud(argv[1]);
    const double scale = number("--diagonal") > 0 ? number("--diagonal") / bounding_box_diagonal(P) : 1;
    P *= scale;
    std::optional<ErrorReport> errors;
    if (!opt["--clean"].empty()) errors.emplace(load_cloud(opt["--clean"]) * scale, std::stoi(opt["--normals"]));
    auto report = [&](int it, double seconds, const Cloud& Y) {
      std::cout << "it " << it << "  s " << seconds;
      if (errors) std::cout << "  " << (*errors)(Y);
      std::cout << std::endl;
    };
    report(0, 0, P);
    const auto side = bga::bipartition(int(P.rows()), bga::knn_links(P, o.k, o.sigma_p));
    Cloud Y = P;
    for (int it = 1; it <= std::stoi(opt["--iterations"]); ++it) {
      const auto start = std::chrono::steady_clock::now();
      Y = bga::iterate(P, Y, side, o);
      report(it, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), Y);
    }
    save_xyz(argv[2], Y / scale);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
