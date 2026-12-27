#include <cmath>
#include <cstdio>
#include <fstream>

#include "check.hpp"
#include "metrics.hpp"

int main() {
  // The noise follows N(0, sigma^2 I).
  const double pi = std::acos(-1.0), sigma = 0.2;
  const Cloud Y = Cloud::Random(200000, 3) * 50.0;
  const Cloud P = add_gaussian_noise(Y, sigma, 7);
  const Cloud E = P - Y;
  const Eigen::RowVector3d mean = E.colwise().mean();
  const Eigen::Matrix3d cov = (E.rowwise() - mean).transpose() * (E.rowwise() - mean) / double(E.rows());
  near("noise mean", mean.norm(), 0, 0.003);
  near("noise covariance is sigma^2 I", (cov - sigma * sigma * Eigen::Matrix3d::Identity()).norm(), 0, 0.001);
  near("fourth moment (Gaussian shape)", E.array().pow(4).mean() / std::pow(sigma, 4), 3, 0.05);
  near("D_mean of Gaussian noise", mean_distance(Y, P), 2 * sigma * std::sqrt(2 / pi), 0.002);
  near("same seed, same noise", (add_gaussian_noise(Y, sigma, 7) - P).norm(), 0, 0);

  // Metrics worked out by hand: distances 1 and 3, sum |p|^2 = 100, sum |p - q|^2 = 10.
  Cloud a(2, 3), b(2, 3);
  a << 6, 0, 0, 0, 8, 0;
  b << 6, 1, 0, 0, 8, 3;
  near("D_mean by hand", mean_distance(a, b), 2, 1e-12);
  near("SNR by hand", snr(a, b), 20, 1e-12);

  // Files.
  save_xyz("t.xyz", a);
  near("xyz round trip", (load_cloud("t.xyz") - a).norm(), 0, 1e-12);
  std::ofstream("t.obj") << "# c\nv 6 0 0\nvn 1 1 1\nv 0 8 0\nf 1 2 1\n";
  near("obj reads only vertices", (load_cloud("t.obj") - a).norm(), 0, 1e-12);
  {
    std::ofstream f("t.ply", std::ios::binary);
    f << "ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty uchar q\nproperty float x\n"
         "property float y\nproperty float z\nend_header\n";
    for (int i = 0; i < 2; ++i) {
      f.put(9);
      for (int k = 0; k < 3; ++k) {
        const float v = float(a(i, k));
        f.write(reinterpret_cast<const char*>(&v), 4);
      }
    }
  }
  near("binary ply", (load_cloud("t.ply") - a).norm(), 0, 1e-12);
  for (const char* t : {"t.xyz", "t.obj", "t.ply"}) std::remove(t);
  near("subsample size", double(subsample(Y, 500, 1).rows()), 500, 0);
  return failures != 0;
}
