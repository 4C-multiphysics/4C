// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_fem_general_largerotations.hpp"

#include <cmath>
#include <initializer_list>
#include <numbers>

FOUR_C_NAMESPACE_OPEN

namespace
{
  template <typename T>
  using Quaternion = Core::LinAlg::Matrix<4, 1, T>;

  template <typename T>
  using RotationVector = Core::LinAlg::Matrix<3, 1, T>;

  using FirstOrderFad = Sacado::Fad::SLFad<double, 1>;
  using SecondOrderFad = Core::FADUtils::HigherOrderFadType<2, FirstOrderFad>::type;

  constexpr double tolerance = 1.0e-12;

  template <typename T>
  Quaternion<T> quaternion_about_x(const T& vector_part, const T& scalar_part)
  {
    Quaternion<T> q(Core::LinAlg::Initialization::zero);
    q(0) = vector_part;
    q(3) = scalar_part;
    return q;
  }

  // Compose the initial quaternion with an infinitesimal rotation about x. Seeding the
  // increment at zero lets the initial scalar part be exactly zero or as small as desired.
  // Here the vector part is related to (x,y,z) and the scalar part to (w) in the composed
  // quaternion (x,y,z,w).
  Quaternion<SecondOrderFad> perturb_quaternion_about_x(double vector_part, double scalar_part)
  {
    const SecondOrderFad increment =
        Core::FADUtils::HigherOrderFadValue<SecondOrderFad>::apply(1, 0, 0.0);
    const SecondOrderFad half_increment = 0.5 * increment;
    const SecondOrderFad cos_half = std::cos(half_increment);
    const SecondOrderFad sin_half = std::sin(half_increment);

    return quaternion_about_x<SecondOrderFad>(vector_part * cos_half + scalar_part * sin_half,
        scalar_part * cos_half - vector_part * sin_half);
  }


  // The quaternions (0, 0, 0, 1) and (0, 0, 0, -1) both represent the identity
  // rotation. Verify that each gives an exactly zero rotation vector.
  TEST(QuaternionToAngleTest, ReturnsZeroForEitherIdentityQuaternion)
  {
    for (const double sign : {1.0, -1.0})
    {
      SCOPED_TRACE(sign);
      const auto q = quaternion_about_x(0.0, sign);
      RotationVector<double> theta;
      Core::LargeRotations::quaterniontoangle(q, theta);

      for (int i = 0; i < 3; ++i) EXPECT_DOUBLE_EQ(theta(i), 0.0);
    }
  }


  // A 270-degree rotation has the principal angle -90 degrees about the same axis.
  // Verify that q and -q both produce this principal rotation vector.
  TEST(QuaternionToAngleTest, ReturnsPrincipalRotationForEitherQuaternionSign)
  {
    constexpr std::array<double, 3> axis = {1.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0};
    constexpr double angle = 1.5 * std::numbers::pi;
    constexpr double principal_angle = -0.5 * std::numbers::pi;

    for (const double sign : {1.0, -1.0})
    {
      SCOPED_TRACE(sign);
      Quaternion<double> q;
      for (int i = 0; i < 3; ++i) q(i) = sign * std::sin(0.5 * angle) * axis[i];
      q(3) = sign * std::cos(0.5 * angle);

      RotationVector<double> theta;
      Core::LargeRotations::quaterniontoangle(q, theta);

      for (int i = 0; i < 3; ++i) EXPECT_NEAR(theta(i), principal_angle * axis[i], tolerance);
    }
  }


  // Verify that q and -q both give the same tiny positive rotation about x.
  // The original small-angle branch reversed the sign when q had a negative scalar part.
  TEST(QuaternionToAngleTest, PreservesTheSignOfATinyRotation)
  {
    // Exercise the small-angle branch of the original implementation.
    constexpr double angle = 1.0e-14;
    for (const double sign : {1.0, -1.0})
    {
      SCOPED_TRACE(sign);
      const auto q = quaternion_about_x(sign * std::sin(0.5 * angle), sign * std::cos(0.5 * angle));
      RotationVector<double> theta;
      Core::LargeRotations::quaterniontoangle(q, theta);

      EXPECT_NEAR(theta(0), angle, angle * tolerance);
    }
  }


  // Perturb either identity quaternion by a rotation of angle delta about x.
  // Near delta = 0, the x component of the rotation vector equals delta for
  // both quaternion signs. Its value, slope, and curvature are therefore 0, 1, and 0.
  TEST(QuaternionToAngleTest, PreservesDerivativesAtEitherIdentityQuaternion)
  {
    for (const double sign : {1.0, -1.0})
    {
      SCOPED_TRACE(sign);
      const auto q = perturb_quaternion_about_x(0.0, sign);
      RotationVector<SecondOrderFad> theta;
      Core::LargeRotations::quaterniontoangle(q, theta);

      EXPECT_DOUBLE_EQ(theta(0).val().val(), 0.0);
      EXPECT_NEAR(theta(0).val().dx(0), 1.0, tolerance);
      EXPECT_NEAR(theta(0).dx(0).val(), 1.0, tolerance);
      EXPECT_NEAR(theta(0).dx(0).dx(0), 0.0, tolerance);
    }
  }


  // Verify that converting either quaternion for a half-turn about x to a rotation
  // vector and back preserves the physical rotation and its derivatives.
  TEST(QuaternionToAngleTest, PreservesTheTriadAndItsDerivativesAtAHalfTurn)
  {
    for (const double sign : {1.0, -1.0})
    {
      SCOPED_TRACE(sign);
      const auto q = perturb_quaternion_about_x(sign, 0.0);
      RotationVector<SecondOrderFad> theta;
      Core::LargeRotations::quaterniontoangle(q, theta);
      EXPECT_NEAR(theta(0).val().val(), sign * std::numbers::pi, tolerance);

      // The principal rotation vector has a branch cut at pi. Compare the smooth physical
      // rotation after converting back to a triad.
      Core::LinAlg::Matrix<3, 3, SecondOrderFad> expected;
      Core::LinAlg::Matrix<3, 3, SecondOrderFad> actual;
      Core::LargeRotations::quaterniontotriad(q, expected);
      Core::LargeRotations::angletotriad(theta, actual);

      // This entry is sin(phi) for a rotation phi about x and is sensitive to its slope at pi.
      EXPECT_NEAR(actual(2, 1).val().val(), expected(2, 1).val().val(), tolerance);
      EXPECT_NEAR(actual(2, 1).dx(0).val(), expected(2, 1).dx(0).val(), tolerance);
      // This entry is cos(phi) and is sensitive to the second derivative at pi.
      EXPECT_NEAR(actual(1, 1).dx(0).dx(0), expected(1, 1).dx(0).dx(0), tolerance);
    }
  }


  // Check rotations just below and just above 180 degrees. A small turn about x changes the
  // reported angle by the same amount, as long as we stay on the same side of 180 degrees.
  // The slope is constant at 1, so the second derivative is 0.
  TEST(QuaternionToAngleTest, PreservesDerivativesOnBothSidesOfAHalfTurn)
  {
    // Scalar parts observed in the initial beam-to-solid rotational coupling assembly.
    for (const double w : {6.123233995736766e-17, -4.7888452955504805e-17})
    {
      SCOPED_TRACE(w);
      const double v = std::sqrt(1.0 - w * w);
      const auto q = perturb_quaternion_about_x(v, w);

      Quaternion<FirstOrderFad> q_first_order;
      for (int i = 0; i < 4; ++i) q_first_order(i) = q(i).val();
      RotationVector<FirstOrderFad> theta_first_order;
      Core::LargeRotations::quaterniontoangle(q_first_order, theta_first_order);
      EXPECT_NEAR(theta_first_order(0).dx(0), 1.0, tolerance);

      RotationVector<SecondOrderFad> theta;
      Core::LargeRotations::quaterniontoangle(q, theta);
      const double expected_angle = std::copysign(2.0 * std::atan2(v, std::abs(w)), w);
      EXPECT_NEAR(theta(0).val().val(), expected_angle, tolerance);
      EXPECT_NEAR(theta(0).val().dx(0), 1.0, tolerance);
      EXPECT_NEAR(theta(0).dx(0).val(), 1.0, tolerance);
      EXPECT_NEAR(theta(0).dx(0).dx(0), 0.0, tolerance);
    }
  }
}  // namespace

FOUR_C_NAMESPACE_CLOSE