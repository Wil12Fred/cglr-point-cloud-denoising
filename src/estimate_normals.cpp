// Writes the normal of each point, one per line, in the order of the input.
#include <iostream>

#include "normals.hpp"

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: estimate_normals CLOUD K NORMALS.xyz\n";
    return 2;
  }
  try {
    save_xyz(argv[3], estimate_normals(load_cloud(argv[1]), std::stoi(argv[2])));
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
