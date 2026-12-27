#pragma once
#include "patches.hpp"

// I(p) of section 3.2: the error of a point divided by the mean error of its patch, averaged
// over the patches that contain it. 1 means "as displaced as its surroundings".
// E = P - Y has one row per point. A patch where nothing moved gives influence 0.
Eigen::VectorXd influence(const Patches& patches, const Cloud& E);

// PS and S of section 3.2. The thesis gives them three columns, but the update multiplies the
// whole row by the same number, so the columns are always equal and one is enough.
struct Stability {
  Eigen::VectorXd ps, s;
  Stability(Eigen::Index points, double initial);  // every ps starts at `initial`
  void update(const Eigen::VectorXd& influence);   // ps <- ps I, s = exp(-ps)
};

// Y' of section 3.1, the estimate of the next position: E' = E (S psi), Y' = Y - E' S.
Cloud estimate_next(const Cloud& Y, const Cloud& E, const Eigen::VectorXd& s, double psi);

// Sign of a normal is a convention. Flips the rows of `normals` that point against `reference`,
// so that n(it) - n(it - 1) measures a real change.
void align_signs(Cloud& normals, const Cloud& reference);
