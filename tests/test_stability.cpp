#include "check.hpp"
#include "stability.hpp"

int main() {
  // Two patches, {0, 1, 2} and {1, 2, 3}, with errors 1, 2, 3 and 4.
  // Means 2 and 3: I(0) = 1/2, I(1) = (2/2 + 2/3) / 2, I(2) = (3/2 + 3/3) / 2, I(3) = 4/3.
  Patches p;
  p.members.resize(2, 3);
  p.members << 0, 1, 2, 1, 2, 3;
  Cloud E = Cloud::Zero(4, 3);
  E(0, 0) = 1;
  E(1, 1) = -2;
  E(2, 2) = 3;
  E(3, 0) = 4;
  const Eigen::VectorXd I = influence(p, E);
  near("influence by hand", (I - Eigen::Vector4d(0.5, 5. / 6, 1.25, 4. / 3)).norm(), 0, 1e-15);
  near("nothing moved: influence 0", influence(p, Cloud::Zero(4, 3)).norm(), 0, 0);
  near("influence does not depend on scale", (influence(p, 7 * E) - I).norm(), 0, 1e-14);

  Stability st(4, 2);
  near("initial stability", st.s(0), std::exp(-2.0), 1e-15);
  st.update(I);
  near("less displaced than its patch: more stable", st.s(0) > std::exp(-2.0), 1, 0);
  near("more displaced than its patch: less stable", st.s(3) < std::exp(-2.0), 1, 0);
  near("s = exp(-ps)", (st.s - Eigen::VectorXd((-2 * I.array()).exp())).norm(), 0, 1e-15);

  // Y' = Y - psi s^2 E, by hand: s = exp(-1), psi = 2, E = 1.
  const Cloud next = estimate_next(Cloud::Zero(1, 3), Cloud::Ones(1, 3), Eigen::VectorXd::Constant(1, std::exp(-1.0)), 2);
  near("next position by hand", (next - Cloud::Constant(1, 3, -2 * std::exp(-2.0))).norm(), 0, 1e-15);

  Cloud n(2, 3), before(2, 3);
  n << 0, 0, 1, 0, 1, 0;
  before << 0, 0, -1, 0, 1, 0;
  align_signs(n, before);
  near("a flipped normal is not a change", (n - before).norm(), 0, 0);
  return failures != 0;
}
