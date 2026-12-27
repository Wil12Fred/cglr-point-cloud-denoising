#include "cloud.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

static_assert(sizeof(float) == 4 && sizeof(double) == 8, "unexpected float sizes");

namespace {

Cloud to_cloud(const std::vector<double>& v) {
  return Eigen::Map<const Cloud>(v.data(), static_cast<Eigen::Index>(v.size() / 3), 3);
}

int type_size(const std::string& t) {
  if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
  if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
  if (t == "int" || t == "uint" || t == "float" || t == "int32" || t == "uint32" || t == "float32") return 4;
  if (t == "double" || t == "float64") return 8;
  throw std::runtime_error("ply: unknown type " + t);
}

Cloud load_ply(std::ifstream& in) {
  std::string line, element;
  long n = -1;
  int stride = 0, offset[3] = {-1, -1, -1}, size[3] = {0, 0, 0};
  bool binary = false, ended = false;
  while (!ended && std::getline(in, line)) {
    std::istringstream s(line);
    std::string key;
    s >> key;
    if (key == "format") {
      std::string f;
      s >> f;
      binary = f == "binary_little_endian";
    } else if (key == "element") {
      long count;
      s >> element >> count;
      if (element == "vertex") n = count;
      else if (n < 0) throw std::runtime_error("ply: vertex must be the first element");
    } else if (key == "property" && element == "vertex") {
      std::string type, name;
      s >> type >> name;
      const int bytes = type_size(type);
      for (int a = 0; a < 3; ++a)
        if (name == std::string(1, "xyz"[a])) {
          if (type[0] != 'f' && type[0] != 'd') throw std::runtime_error("ply: x, y, z must be float or double");
          offset[a] = stride;
          size[a] = bytes;
        }
      stride += bytes;
    } else if (key == "end_header") {
      ended = true;
    }
  }
  if (!ended || !binary || n < 0 || offset[0] < 0 || offset[1] < 0 || offset[2] < 0)
    throw std::runtime_error("ply: only binary little-endian files with x, y, z are supported");
  std::vector<char> row(stride);
  Cloud c(n, 3);
  for (long i = 0; i < n; ++i) {
    if (!in.read(row.data(), stride)) throw std::runtime_error("ply: file is truncated");
    for (int a = 0; a < 3; ++a) {
      if (size[a] == 4) {
        float f;
        std::memcpy(&f, row.data() + offset[a], 4);
        c(i, a) = f;
      } else {
        std::memcpy(&c(i, a), row.data() + offset[a], 8);
      }
    }
  }
  return c;
}

}  // namespace

Cloud load_cloud(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  const std::string ext = path.substr(std::min(path.rfind('.'), path.size()));
  Cloud c;
  if (ext == ".ply") {
    c = load_ply(in);
  } else if (ext == ".xyz" || ext == ".obj") {
    std::vector<double> v;
    std::string line, tag;
    while (std::getline(in, line)) {
      std::istringstream s(line);
      if (ext == ".obj" && (!(s >> tag) || tag != "v")) continue;
      double x, y, z;
      if (s >> x >> y >> z) v.insert(v.end(), {x, y, z});
      else if (line.find_first_not_of(" \t\r") != std::string::npos) throw std::runtime_error("bad line in " + path + ": " + line);
    }
    c = to_cloud(v);
  } else {
    throw std::runtime_error("unsupported format: " + path);
  }
  if (c.rows() == 0) throw std::runtime_error("no points in " + path);
  if (!c.allFinite()) throw std::runtime_error("non-finite coordinates in " + path);
  return c;
}

void save_xyz(const std::string& path, const Cloud& cloud) {
  std::ofstream out(path);
  out.precision(9);
  for (Eigen::Index i = 0; i < cloud.rows(); ++i)
    out << cloud(i, 0) << ' ' << cloud(i, 1) << ' ' << cloud(i, 2) << '\n';
  out.close();
  if (!out) throw std::runtime_error("cannot write " + path);
}

Cloud subsample(const Cloud& cloud, Eigen::Index n, std::uint64_t seed) {
  if (n <= 0 || n > cloud.rows()) throw std::runtime_error("subsample: n out of range");
  std::vector<Eigen::Index> all(cloud.rows()), pick;
  std::iota(all.begin(), all.end(), 0);
  std::mt19937_64 rng(seed);
  std::sample(all.begin(), all.end(), std::back_inserter(pick), n, rng);
  Cloud out(n, 3);
  for (Eigen::Index i = 0; i < n; ++i) out.row(i) = cloud.row(pick[i]);
  return out;
}

double bounding_box_diagonal(const Cloud& cloud) {
  return (cloud.colwise().maxCoeff() - cloud.colwise().minCoeff()).norm();
}

Cloud add_gaussian_noise(const Cloud& Y, double sigma, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> gauss(0.0, 1.0);
  Cloud P = Y;
  for (Eigen::Index i = 0; i < P.rows(); ++i)
    for (int a = 0; a < 3; ++a) P(i, a) += sigma * gauss(rng);
  return P;
}
