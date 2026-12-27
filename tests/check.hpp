#pragma once
#include <cmath>
#include <iostream>

inline int failures = 0;
inline void near(const char* what, double got, double want, double tol) {
  const bool ok = std::abs(got - want) <= tol;
  std::cout << (ok ? "ok    " : "FAIL  ") << what << ": " << got << " (expected " << want << ")\n";
  failures += !ok;
}
