#pragma once
#include "cloud.hpp"

// AWLOP: the resampling step of Huang et al., "Edge-Aware Point Set Resampling" (ACM TOG 32(1), 2013,
// section 4). Equation numbers are those of that paper. Its upsampling step is not included, because
// it adds points and the thesis compares clouds point by point.
namespace awlop {

// h = d / sqrt(m): the rough point spacing that sets sigma_p.
double spacing(const Cloud& cloud);

// Eq. 2, one update: each normal becomes the average of the normals closer than sigma_p, weighted by
// distance and by angle. sigma_n is in degrees. The result is normalized.
Cloud smooth_normals(const Cloud& points, const Cloud& normals, double sigma_p, double sigma_n);

// Eq. 3, one step of the fixed point: attraction to the noisy points Q, which ignores those far from
// the tangent plane, plus repulsion between the projected points. Both carry the density weights of
// WLOP (Huang et al. 2009).
Cloud project(const Cloud& noisy, const Cloud& points, const Cloud& normals, double sigma_p, double mu);

}  // namespace awlop
