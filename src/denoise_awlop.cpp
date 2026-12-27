// AWLOP, one of the methods the thesis compares with (section 4.2).
#include <chrono>
#include <iostream>
#include <map>
#include <optional>

#include "awlop.hpp"
#include "metrics.hpp"
#include "normals.hpp"

int main(int argc, char** argv) {
  std::map<std::string, std::string> opt{{"--sigma-p", "3"}, {"--sigma-n", "15"}, {"--mu", "0.45"}, {"--iterations", "3"},
                                         {"--smooth", "1"}, {"--project", "1"}, {"--diagonal", "100"}, {"--normals", "32"}, {"--clean", ""}};
  bool bad = argc < 3 || argc % 2 == 0;
  for (int i = 3; i + 1 < argc; i += 2) bad |= !opt.count(argv[i]), opt[argv[i]] = argv[i + 1];
  if (bad) {
    std::cerr << "usage: denoise_awlop NOISY OUT.xyz [options]\n"
                 "  --sigma-p 3      size of the neighbourhoods, in units of h = diagonal / sqrt(points)\n"
                 "  --sigma-n 15     angle between normals taken as similar, in degrees\n"
                 "  --mu 0.45        repulsion between points, from 0 to 0.5\n"
                 "  --iterations 3   rounds of smoothing the normals and projecting the points\n"
                 "  --smooth 1       updates of the normals in each round (eq. 2)\n"
                 "  --project 1      fixed-point steps in each round (eq. 3)\n"
                 "  --diagonal 100   size the cloud is scaled to while filtering, 0 = leave it\n"
                 "  --normals 32     neighbours used for the first normals\n"
                 "  --clean CLEAN    report the error against this cloud\n";
    return 2;
  }
  try {
    auto number = [&](const char* name) { return std::stod(opt[name]); };
    const int kn = std::stoi(opt["--normals"]);
    Cloud P = load_cloud(argv[1]);
    const double scale = number("--diagonal") > 0 ? number("--diagonal") / bounding_box_diagonal(P) : 1;
    P *= scale;
    std::optional<ErrorReport> errors;
    if (!opt["--clean"].empty()) errors.emplace(load_cloud(opt["--clean"]) * scale, kn);
    Cloud Y = P, normals = estimate_normals(P, kn);
    auto report = [&](int it, double seconds) {
      std::cout << "it " << it << "  s " << seconds;
      if (errors) std::cout << "  " << (*errors)(Y);
      std::cout << std::endl;
    };
    report(0, 0);
    const double sigma_p = number("--sigma-p") * awlop::spacing(P);
    for (int it = 1; it <= std::stoi(opt["--iterations"]); ++it) {
      const auto start = std::chrono::steady_clock::now();
      for (int s = 0; s < std::stoi(opt["--smooth"]); ++s) normals = awlop::smooth_normals(Y, normals, sigma_p, number("--sigma-n"));
      for (int s = 0; s < std::stoi(opt["--project"]); ++s) Y = awlop::project(P, Y, normals, sigma_p, number("--mu"));
      report(it, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    save_xyz(argv[2], Y / scale);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
