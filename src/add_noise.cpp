// P = Y + E. Writes the clean cloud Y and the noisy cloud P.
#include <cstdlib>
#include <iostream>

#include "metrics.hpp"

int main(int argc, char** argv) {
  if (argc < 5 || argc > 7) {
    std::cerr << "usage: add_noise MODEL SIGMA CLEAN.xyz NOISY.xyz [POINTS=0, all] [SEED=1]\n"
                 "SIGMA is relative: the noise has standard deviation SIGMA * diagonal / 10.\n";
    return 2;
  }
  try {
    const long points = argc > 5 ? std::stol(argv[5]) : 0;
    const unsigned long seed = argc > 6 ? std::stoul(argv[6]) : 1;
    Cloud Y = load_cloud(argv[1]);
    const double sigma = std::stod(argv[2]) * bounding_box_diagonal(Y) / 10.0;
    if (points > 0 && points < Y.rows()) Y = subsample(Y, points, seed);
    const Cloud P = add_gaussian_noise(Y, sigma, seed + 1);
    save_xyz(argv[3], Y);
    save_xyz(argv[4], P);
    std::cout << "points " << Y.rows() << "  sigma " << sigma << "  D_mean " << mean_distance(Y, P) << "  SNR "
              << snr(Y, P) << '\n';
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
