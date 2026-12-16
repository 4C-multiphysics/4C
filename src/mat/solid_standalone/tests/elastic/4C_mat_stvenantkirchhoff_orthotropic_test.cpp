// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_mat_stvenantkirchhoff_orthotropic.hpp"

#include "4C_io_input_parameter_container.templates.hpp"
#include "4C_linalg_serialdensevector.hpp"
#include "4C_linalg_symmetric_tensor.hpp"
#include "4C_linalg_tensor_generators.hpp"
#include "4C_material_parameter_base.hpp"
#include "4C_unittest_utils_assertions_test.hpp"

#include <Teuchos_ParameterList.hpp>

namespace
{
  using namespace FourC;

  class StVenantKirchhoffOrthotropicTest : public ::testing::Test
  {
   protected:
    void SetUp() override
    {
      const Core::IO::InputField<std::array<double, 3>> young_field(young_);
      const Core::IO::InputField<std::array<double, 3>> shear_field(shear_);
      const Core::IO::InputField<std::array<double, 3>> nu_field(nu_);

      Core::IO::InputParameterContainer container;
      // add material parameters to container
      container.add("YOUNG", young_field);
      container.add("SHEAR", shear_field);
      container.add("NUE", nu_field);
      container.add("DENS", rho_);

      // initialize parameter class for StVenantKirchhoffOrthotropic material with container
      parameters_stvenantkirchhofforthotropic_ =
          std::make_shared<Mat::PAR::StVenantKirchhoffOrthotropic>(
              Core::Mat::PAR::Parameter::Data{.parameters = container});

      // initialize stvenantkirchhofforthotropic material with parameter class
      stvenantkirchhofforthotropic_ = std::make_shared<Mat::StVenantKirchhoffOrthotropic>(
          parameters_stvenantkirchhofforthotropic_.get());
    }

    //! Evaluate the stress for a given strain and check the linearization returned along with it
    Core::LinAlg::SymmetricTensor<double, 3, 3> compute_stress(
        const Core::LinAlg::SymmetricTensor<double, 3, 3>& glstrain)
    {
      Core::LinAlg::SymmetricTensor<double, 3, 3, 3, 3> cmat{};
      Core::LinAlg::SymmetricTensor<double, 3, 3> stress{};

      Teuchos::ParameterList params{};

      const double total_time = 0.0;
      const double time_step_size = 1.0;
      Mat::EvaluationContext<3> context{.total_time = &total_time,
          .time_step_size = &time_step_size,
          .xi = {},
          .ref_coords = nullptr};

      stvenantkirchhofforthotropic_->evaluate(
          nullptr, glstrain, params, context, stress, cmat, 0, 0);

      FOUR_C_EXPECT_NEAR(cmat,
          Mat::StVenantKirchhoffOrthotropic::evaluate_stress_linearization(young_, shear_, nu_),
          1.0e-12);

      return stress;
    }

    //! Fully orthotropic material with different values in all directions
    const std::array<double, 3> young_ = {60.0, 80.0, 150.0};  // E1, E2, E3
    const std::array<double, 3> shear_ = {15.0, 5.0, 10.0};    // G12, G23, G13
    const std::array<double, 3> nu_ = {0.3, 0.2, 0.1};         // nu12, nu23, nu13
    const double rho_ = 1.0;  // dummy value (needed for construction)

    std::shared_ptr<Mat::PAR::StVenantKirchhoffOrthotropic>
        parameters_stvenantkirchhofforthotropic_;

    //! material class
    std::shared_ptr<Mat::StVenantKirchhoffOrthotropic> stvenantkirchhofforthotropic_;
  };

  TEST_F(StVenantKirchhoffOrthotropicTest, TestEvaluateStressLinearization)
  {
    const auto cmat =
        stvenantkirchhofforthotropic_->evaluate_stress_linearization(young_, shear_, nu_);

    // The reference is set with tensor indices and does not rely on the order of the Voigt
    // notation.
    Core::LinAlg::SymmetricTensor<double, 3, 3, 3, 3> cmat_reference{};
    cmat_reference(0, 0, 0, 0) = 74.0;
    cmat_reference(1, 1, 1, 1) = 104.0;
    cmat_reference(2, 2, 2, 2) = 176.0;
    cmat_reference(0, 0, 1, 1) = cmat_reference(1, 1, 0, 0) = 36.0;
    cmat_reference(1, 1, 2, 2) = cmat_reference(2, 2, 1, 1) = 48.0;
    cmat_reference(0, 0, 2, 2) = cmat_reference(2, 2, 0, 0) = 32.0;
    cmat_reference(0, 1, 0, 1) = 15.0;  // G12
    cmat_reference(1, 2, 1, 2) = 5.0;   // G23
    cmat_reference(0, 2, 0, 2) = 10.0;  // G13

    FOUR_C_EXPECT_NEAR(cmat, cmat_reference, 1.0e-12);
  }

  TEST_F(StVenantKirchhoffOrthotropicTest, TestUniaxialStress)
  {
    // A uniaxial stress E_i in direction i leads to the strain 1 in this direction and to the
    // strain -nu_ij in the transverse direction j, with nu_ji = nu_ij * E_j / E_i.
    const auto strain_1 = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{1.0, 0.0, 0.0}, {0.0, -0.3, 0.0}, {0.0, 0.0, -0.1}}});
    const auto stress_1 = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{60.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}});
    FOUR_C_EXPECT_NEAR(compute_stress(strain_1), stress_1, 1.0e-12);

    const auto strain_2 = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{-0.4, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, -0.2}}});
    const auto stress_2 = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{0.0, 0.0, 0.0}, {0.0, 80.0, 0.0}, {0.0, 0.0, 0.0}}});
    FOUR_C_EXPECT_NEAR(compute_stress(strain_2), stress_2, 1.0e-12);

    const auto strain_3 = Core::LinAlg::assume_symmetry(Core::LinAlg::Tensor<double, 3, 3>{
        {{-0.25, 0.0, 0.0}, {0.0, -0.375, 0.0}, {0.0, 0.0, 1.0}}});
    const auto stress_3 = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 150.0}}});
    FOUR_C_EXPECT_NEAR(compute_stress(strain_3), stress_3, 1.0e-12);
  }

  TEST_F(StVenantKirchhoffOrthotropicTest, TestPureShear)
  {
    // The shear strain 0.5 in the plane ij is the engineering shear strain 1, so that the shear
    // stress is equal to the shear modulus G_ij of this plane.
    const auto strain_12 = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{0.0, 0.5, 0.0}, {0.5, 0.0, 0.0}, {0.0, 0.0, 0.0}}});
    const auto stress_12 = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{0.0, 15.0, 0.0}, {15.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}});
    FOUR_C_EXPECT_NEAR(compute_stress(strain_12), stress_12, 1.0e-12);

    const auto strain_23 = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.5}, {0.0, 0.5, 0.0}}});
    const auto stress_23 = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{0.0, 0.0, 0.0}, {0.0, 0.0, 5.0}, {0.0, 5.0, 0.0}}});
    FOUR_C_EXPECT_NEAR(compute_stress(strain_23), stress_23, 1.0e-12);

    const auto strain_13 = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{0.0, 0.0, 0.5}, {0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}}});
    const auto stress_13 = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{0.0, 0.0, 10.0}, {0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}}});
    FOUR_C_EXPECT_NEAR(compute_stress(strain_13), stress_13, 1.0e-12);
  }

  TEST_F(StVenantKirchhoffOrthotropicTest, TestStrainEnergy)
  {
    // 0.5 * stress : strain with the stress {{242, 15, 30}, {15, 388, 10}, {30, 10, 656}}
    const double ref_strain_energy = 1555.5;

    Core::LinAlg::SymmetricTensor<double, 3, 3> input_glstrain = Core::LinAlg::assume_symmetry(
        Core::LinAlg::Tensor<double, 3, 3>{{{1.0, 0.5, 1.5}, {0.5, 2.0, 1.0}, {1.5, 1.0, 3.0}}});

    const int eleGID = 1;
    const double total_time = 0.0;
    const double time_step_size = 1.0;
    Mat::EvaluationContext<3> context{.total_time = &total_time,
        .time_step_size = &time_step_size,
        .xi = {},
        .ref_coords = nullptr};

    double result_psi =
        stvenantkirchhofforthotropic_->strain_energy(input_glstrain, context, 0, eleGID);

    EXPECT_NEAR(result_psi, ref_strain_energy, 1.0e-10);
  }
}  // namespace
