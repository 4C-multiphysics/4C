// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_fem_general_utils_fem_shapefunctions.hpp"

#include <array>
#include <utility>

namespace
{
  using namespace FourC;

  TEST(ElementShapeFunctionsTest, TestLine5)
  {
    const double r = 0.123456789;
    Core::LinAlg::Matrix<5, 1> N(Core::LinAlg::Initialization::zero);
    Core::FE::shape_function_1d(N, r, Core::FE::CellType::line5);
    std::vector<double> N_ref = {0.016936287942307646, -0.021707073228640142, -0.12207542209790175,
        0.92472132914024041, 0.20212487824399381};
    for (std::size_t i = 0; i < N_ref.size(); ++i) EXPECT_NEAR(N(i), N_ref[i], 1e-10);

    Core::LinAlg::Matrix<1, 5> dN(Core::LinAlg::Initialization::zero);
    Core::FE::shape_function_1d_deriv1(dN, r, Core::FE::CellType::line5);
    std::vector<double> dN_ref = {0.10004904982439003, -0.17231796850818118, -0.63400202496498892,
        -1.2044610680513734, 1.9107320117001536};
    for (std::size_t i = 0; i < dN_ref.size(); ++i) EXPECT_NEAR(dN(i), dN_ref[i], 1e-10);

    Core::LinAlg::Matrix<1, 5> ddN(Core::LinAlg::Initialization::zero);
    Core::FE::shape_function_1d_deriv2(ddN, r, Core::FE::CellType::line5);
    std::vector<double> ddN_ref = {-0.70522785933180909, 0.28242645266819083, 5.8332571253272363,
        -9.2684042199908543, 3.8579485013272361};
    for (std::size_t i = 0; i < ddN_ref.size(); ++i) EXPECT_NEAR(ddN(i), ddN_ref[i], 1e-10);
  }

  TEST(ElementShapeFunctionsTest, TestHermiteLine2)
  {
    const double ele_length = 2.5;
    const std::array<double, 2> r = {-0.6, 0.35};
    const std::array<std::pair<double, std::array<double, 4>>, 2> r_and_N_ref = {{
        {r[0], {0.896000000000, 0.320000000000, 0.104000000000, -0.080000000000}},
        {r[1], {0.248218750000, 0.178242187500, 0.751781250000, -0.370195312500}},
    }};
    for (const auto& [r_i, N_ref] : r_and_N_ref)
    {
      Core::LinAlg::Matrix<4, 1> N(Core::LinAlg::Initialization::zero);
      Core::FE::shape_function_hermite_1d(N, r_i, ele_length, Core::FE::CellType::line2);
      for (std::size_t i = 0; i < N_ref.size(); ++i) EXPECT_NEAR(N(i), N_ref[i], 1e-12);
    }
  }

  TEST(ElementShapeFunctionsTest, TestHermiteLine2Deriv1)
  {
    const double ele_length = 2.5;
    const std::array<double, 2> r = {-0.6, 0.35};
    const std::array<std::pair<double, std::array<double, 4>>, 2> r_and_dN_ref = {{
        {r[0], {-0.480000000000, 0.400000000000, 0.480000000000, -0.350000000000}},
        {r[1], {-0.658125000000, -0.416406250000, 0.658125000000, 0.021093750000}},
    }};
    for (const auto& [r_i, dN_ref] : r_and_dN_ref)
    {
      Core::LinAlg::Matrix<1, 4> dN(Core::LinAlg::Initialization::zero);
      Core::FE::shape_function_hermite_1d_deriv1(dN, r_i, ele_length, Core::FE::CellType::line2);
      for (std::size_t i = 0; i < dN_ref.size(); ++i) EXPECT_NEAR(dN(i), dN_ref[i], 1e-12);
    }
  }

  TEST(ElementShapeFunctionsTest, TestHermiteLine2Deriv2)
  {
    const double ele_length = 2.5;
    const std::array<double, 2> r = {-0.6, 0.35};
    const std::array<std::pair<double, std::array<double, 4>>, 2> r_and_ddN_ref = {{
        {r[0], {-0.900000000000, -1.750000000000, 0.900000000000, -0.500000000000}},
        {r[1], {0.525000000000, 0.031250000000, -0.525000000000, 1.281250000000}},
    }};
    for (const auto& [r_i, ddN_ref] : r_and_ddN_ref)
    {
      Core::LinAlg::Matrix<1, 4> ddN(Core::LinAlg::Initialization::zero);
      Core::FE::shape_function_hermite_1d_deriv2(ddN, r_i, ele_length, Core::FE::CellType::line2);
      for (std::size_t i = 0; i < ddN_ref.size(); ++i) EXPECT_NEAR(ddN(i), ddN_ref[i], 1e-12);
    }
  }

  TEST(ElementShapeFunctionsTest, TestHermiteLine2Deriv3)
  {
    const double ele_length = 2.5;
    const std::array<double, 2> r = {-0.6, 0.35};
    const std::array<std::pair<double, std::array<double, 4>>, 2> r_and_dddN_ref = {{
        {r[0], {1.500000000000, 1.875000000000, -1.500000000000, 1.875000000000}},
        {r[1], {1.500000000000, 1.875000000000, -1.500000000000, 1.875000000000}},
    }};
    for (const auto& [r_i, dddN_ref] : r_and_dddN_ref)
    {
      Core::LinAlg::Matrix<1, 4> dddN(Core::LinAlg::Initialization::zero);
      Core::FE::shape_function_hermite_1d_deriv3(dddN, r_i, ele_length, Core::FE::CellType::line2);
      for (std::size_t i = 0; i < dddN_ref.size(); ++i) EXPECT_NEAR(dddN(i), dddN_ref[i], 1e-12);
    }
  }

  TEST(ElementShapeFunctionsTest, TestHermiteOrder5Line2)
  {
    const double ele_length = 2.5;
    const std::array<double, 2> r = {-0.6, 0.35};
    const std::array<std::pair<double, std::array<double, 6>>, 2> r_and_N_ref = {{
        {r[0], {0.942080000000, 0.409600000000, 0.064000000000, 0.057920000000, -0.054400000000,
                   0.016000000000}},
        {r[1], {0.197687089844, 0.175234350586, 0.048877349854, 0.802312910156, -0.493516625977,
                   0.101514495850}},
    }};
    for (const auto& [r_i, N_ref] : r_and_N_ref)
    {
      Core::LinAlg::Matrix<6, 1> N(Core::LinAlg::Initialization::zero);
      Core::FE::shape_function_hermite_1d_order5(N, r_i, ele_length, Core::FE::CellType::line2);
      for (std::size_t i = 0; i < N_ref.size(); ++i) EXPECT_NEAR(N(i), N_ref[i], 1e-12);
    }
  }

  TEST(ElementShapeFunctionsTest, TestHermiteOrder5Line2Deriv1)
  {
    const double ele_length = 2.5;
    const std::array<double, 2> r = {-0.6, 0.35};
    const std::array<std::pair<double, std::array<double, 6>>, 2> r_and_dN_ref = {{
        {r[0], {-0.384000000000, 0.640000000000, 0.200000000000, 0.384000000000, -0.350000000000,
                   0.100000000000}},
        {r[1], {-0.721880859375, -0.592077636719, -0.153176879883, 0.721880859375, 0.037375488281,
                   -0.086764526367}},
    }};
    for (const auto& [r_i, dN_ref] : r_and_dN_ref)
    {
      Core::LinAlg::Matrix<1, 6> dN(Core::LinAlg::Initialization::zero);
      Core::FE::shape_function_hermite_1d_order5_deriv1(
          dN, r_i, ele_length, Core::FE::CellType::line2);
      for (std::size_t i = 0; i < dN_ref.size(); ++i) EXPECT_NEAR(dN(i), dN_ref[i], 1e-12);
    }
  }

  TEST(ElementShapeFunctionsTest, TestHermiteOrder5Line2Deriv2)
  {
    const double ele_length = 2.5;
    const std::array<double, 2> r = {-0.6, 0.35};
    const std::array<std::pair<double, std::array<double, 6>>, 2> r_and_ddN_ref = {{
        {r[0], {-1.440000000000, -2.400000000000, -0.250000000000, 1.440000000000, -1.200000000000,
                   0.312500000000}},
        {r[1], {1.151718750000, 0.616992187500, 0.079345703125, -1.151718750000, 2.262304687500,
                   -0.573486328125}},
    }};
    for (const auto& [r_i, ddN_ref] : r_and_ddN_ref)
    {
      Core::LinAlg::Matrix<1, 6> ddN(Core::LinAlg::Initialization::zero);
      Core::FE::shape_function_hermite_1d_order5_deriv2(
          ddN, r_i, ele_length, Core::FE::CellType::line2);
      for (std::size_t i = 0; i < ddN_ref.size(); ++i) EXPECT_NEAR(ddN(i), ddN_ref[i], 1e-12);
    }
  }

  TEST(ElementShapeFunctionsTest, TestHermiteOrder5Line2Deriv3)
  {
    const double ele_length = 2.5;
    const std::array<double, 2> r = {-0.6, 0.35};
    const std::array<std::pair<double, std::array<double, 6>>, 2> r_and_dddN_ref = {{
        {r[0], {-0.300000000000, -1.500000000000, -2.343750000000, 0.300000000000, 0.750000000000,
                   -0.468750000000}},
        {r[1], {2.371875000000, 3.621093750000, 1.274414062500, -2.371875000000, 2.308593750000,
                   0.366210937500}},
    }};
    for (const auto& [r_i, dddN_ref] : r_and_dddN_ref)
    {
      Core::LinAlg::Matrix<1, 6> dddN(Core::LinAlg::Initialization::zero);
      Core::FE::shape_function_hermite_1d_order5_deriv3(
          dddN, r_i, ele_length, Core::FE::CellType::line2);
      for (std::size_t i = 0; i < dddN_ref.size(); ++i) EXPECT_NEAR(dddN(i), dddN_ref[i], 1e-12);
    }
  }

}  // namespace
