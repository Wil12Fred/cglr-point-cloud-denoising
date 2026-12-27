#pragma once
#include <string>

#include "cloud.hpp"

// Point i of one cloud corresponds to point i of the other (section 4.1).

// D_mean: mean distance between corresponding points.
double mean_distance(const Cloud& truth, const Cloud& result);

// SNR as written in eq. 4.1: 20 log10( sum |p|^2 / sum |p - q|^2 ).
double snr(const Cloud& truth, const Cloud& result);

// delta: mean angle in degrees between the normals of corresponding points. The sign of a
// normal is a convention, so n and -n count as the same direction: angles go from 0 to 90.
double mean_normal_angle(const Cloud& truth_normals, const Cloud& result_normals);

// Mean distance from each point to the closest point of the other cloud, averaged over both
// directions. Not in the thesis: it ignores noise along the surface, which no
// filter can undo, and it is the measure closest to the values published by Hu et al.
double mean_nearest_distance(const Cloud& a, const Cloud& b);

// The four measures in one line. Every program reports with it, so their results can be compared.
// `clean` and `result` must have the same scale; normals are PCA with 12 and `normal_neighbors` points.
class ErrorReport {
 public:
  ErrorReport(Cloud clean, int normal_neighbors);
  std::string operator()(const Cloud& result) const;
  std::string operator()(const Cloud& result, const Cloud& result_normals) const;

 private:
  Cloud clean_, clean_normals_;
  int neighbors_;
};
