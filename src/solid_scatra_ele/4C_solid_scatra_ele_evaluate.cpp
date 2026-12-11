// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_fem_general_elements_paramsinterface.hpp"
#include "4C_legacy_enum_definitions_element_actions.hpp"
#include "4C_solid_ele_neumann_evaluator.hpp"
#include "4C_solid_scatra_ele.hpp"
#include "4C_solid_scatra_ele_calc_lib_nitsche.hpp"

FOUR_C_NAMESPACE_OPEN


template <unsigned dim>
int Discret::Elements::SolidScatra<dim>::evaluate(Teuchos::ParameterList& params,
    Core::FE::Discretization& discretization, Core::Elements::LocationArray& la,
    Core::LinAlg::SerialDenseMatrix& elemat1, Core::LinAlg::SerialDenseMatrix& elemat2,
    Core::LinAlg::SerialDenseVector& elevec1, Core::LinAlg::SerialDenseVector& elevec2,
    Core::LinAlg::SerialDenseVector& elevec3)
{
  FOUR_C_ASSERT(solid_scatra_calc_variant_.has_value(),
      "The solid-scatra calculation interface is not initialized for element id {}.", id());
  if (!material_post_setup_)
  {
    std::visit([&](auto& interface) { interface->material_post_setup(*this, solid_material()); },
        *solid_scatra_calc_variant_);
    material_post_setup_ = true;
  }

  // get ptr to interface to time integration
  set_params_interface_ptr(params);

  const Core::Elements::ActionType action = std::invoke(
      [&]()
      {
        if (is_params_interface())
          return params_interface().get_action_type();
        else
          return Core::Elements::string_to_action_type(params.get<std::string>("action", "none"));
      });

  switch (action)
  {
    case Core::Elements::ActionType::struct_calc_stifftemp:  // Todo: use stiffscalar also in tsi
                                                             // algorithm
    case Core::Elements::ActionType::calc_struct_stiffscalar:
      // Evaluate off-diagonal block for SSI
      std::visit(
          [&](auto& interface)
          {
            interface->evaluate_d_stress_d_scalar(
                *this, solid_material(), discretization, la, params, elemat1);
          },
          *solid_scatra_calc_variant_);
      return 0;
    case Core::Elements::struct_calc_nlnstiff:
    {
      std::visit(
          [&](auto& interface)
          {
            interface->evaluate_nonlinear_force_stiffness_mass(
                *this, solid_material(), discretization, la, params, &elevec1, &elemat1, nullptr);
          },
          *solid_scatra_calc_variant_);
      return 0;
    }
    case Core::Elements::struct_calc_nlnstiffmass:
    {
      std::visit(
          [&](auto& interface)
          {
            interface->evaluate_nonlinear_force_stiffness_mass(
                *this, solid_material(), discretization, la, params, &elevec1, &elemat1, &elemat2);
          },
          *solid_scatra_calc_variant_);

      return 0;
    }
    case Core::Elements::struct_calc_internalforce:
    {
      std::visit(
          [&](auto& interface)
          {
            interface->evaluate_nonlinear_force_stiffness_mass(
                *this, solid_material(), discretization, la, params, &elevec1, nullptr, nullptr);
          },
          *solid_scatra_calc_variant_);

      return 0;
    }
    case Core::Elements::struct_calc_update_istep:
    {
      std::visit([&](auto& interface)
          { interface->update(*this, solid_material(), discretization, la, params); },
          *solid_scatra_calc_variant_);

      return 0;
    }
    case Core::Elements::struct_calc_recover:
    {
      std::visit([&](auto& interface) { interface->recover(*this, discretization, la, params); },
          *solid_scatra_calc_variant_);

      return 0;
    }
    case Core::Elements::struct_calc_stress:
    {
      std::visit(
          [&](auto& interface)
          {
            interface->calculate_stress(*this, solid_material(),
                StressIO{get_io_stress_type(*this, params), get_stress_data(*this, params)},
                StrainIO{get_io_strain_type(*this, params), get_strain_data(*this, params)},
                discretization, la, params, GaussPointVolumeIO{get_gauss_point_volume_data(*this)});
          },
          *solid_scatra_calc_variant_);

      return 0;
    }
    case Core::Elements::struct_init_gauss_point_data_output:
    {
      std::visit(
          [&](auto& interface)
          {
            interface->initialize_gauss_point_data_output(*this, solid_material(),
                *get_solid_params_interface().gauss_point_data_output_manager_ptr());
          },
          *solid_scatra_calc_variant_);

      return 0;
    }
    case Core::Elements::struct_gauss_point_data_output:
    {
      std::visit(
          [&](auto& interface)
          {
            interface->evaluate_gauss_point_data_output(*this, solid_material(),
                *get_solid_params_interface().gauss_point_data_output_manager_ptr());
          },
          *solid_scatra_calc_variant_);

      return 0;
    }
    case Core::Elements::struct_calc_reset_istep:
    {
      std::visit([&](auto& interface)
          { interface->reset_to_last_converged(*this, solid_material()); },
          *solid_scatra_calc_variant_);

      return 0;
    }
    case Core::Elements::struct_calc_predict:
      // do nothing for now
      return 0;
    default:
      FOUR_C_THROW("The element action {} is not yet implemented for the new solid-scatra elements",
          action_type_to_string(action));
  }

  return 0;
}

template <unsigned dim>
int Discret::Elements::SolidScatra<dim>::evaluate_neumann(Teuchos::ParameterList& params,
    Core::FE::Discretization& discretization, const Core::Conditions::Condition& condition,
    std::vector<int>& lm, Core::LinAlg::SerialDenseVector& elevec1,
    Core::LinAlg::SerialDenseMatrix* elemat1)
{
  set_params_interface_ptr(params);

  const double time = std::invoke(
      [&]()
      {
        if (is_params_interface())
          return params_interface().get_total_time();
        else
          return params.get("total time", -1.0);
      });

  Discret::Elements::evaluate_neumann_by_element<dim>(
      *this, discretization, condition, elevec1, time);
  return 0;
}

template <unsigned dim>
double Discret::Elements::SolidScatra<dim>::get_normal_cauchy_stress_at_xi(
    const std::vector<double>& disp, const std::vector<double>& scalars,
    const Core::LinAlg::Tensor<double, 3>& xi, const Core::LinAlg::Tensor<double, 3>& n,
    const Core::LinAlg::Tensor<double, 3>& dir,
    Discret::Elements::SolidScatraCauchyNDirLinearizations<3>& linearizations)
{
  FOUR_C_ASSERT(solid_scatra_calc_variant_.has_value(),
      "The solid-scatra calculation interface is not initialized for element id {}.", id());

  return Discret::Elements::get_normal_cauchy_stress_at_xi(*solid_scatra_calc_variant_, *this,
      solid_material(), disp, scalars, xi, n, dir, linearizations);
}

template int Discret::Elements::SolidScatra<2>::evaluate(Teuchos::ParameterList& params,
    Core::FE::Discretization& discretization, Core::Elements::LocationArray& la,
    Core::LinAlg::SerialDenseMatrix& elemat1, Core::LinAlg::SerialDenseMatrix& elemat2,
    Core::LinAlg::SerialDenseVector& elevec1, Core::LinAlg::SerialDenseVector& elevec2,
    Core::LinAlg::SerialDenseVector& elevec3);
template int Discret::Elements::SolidScatra<3>::evaluate(Teuchos::ParameterList& params,
    Core::FE::Discretization& discretization, Core::Elements::LocationArray& la,
    Core::LinAlg::SerialDenseMatrix& elemat1, Core::LinAlg::SerialDenseMatrix& elemat2,
    Core::LinAlg::SerialDenseVector& elevec1, Core::LinAlg::SerialDenseVector& elevec2,
    Core::LinAlg::SerialDenseVector& elevec3);

template int Discret::Elements::SolidScatra<2>::evaluate_neumann(Teuchos::ParameterList& params,
    Core::FE::Discretization& discretization, const Core::Conditions::Condition& condition,
    std::vector<int>& lm, Core::LinAlg::SerialDenseVector& elevec1,
    Core::LinAlg::SerialDenseMatrix* elemat1);
template int Discret::Elements::SolidScatra<3>::evaluate_neumann(Teuchos::ParameterList& params,
    Core::FE::Discretization& discretization, const Core::Conditions::Condition& condition,
    std::vector<int>& lm, Core::LinAlg::SerialDenseVector& elevec1,
    Core::LinAlg::SerialDenseMatrix* elemat1);

template double Discret::Elements::SolidScatra<2>::get_normal_cauchy_stress_at_xi(
    const std::vector<double>& disp, const std::vector<double>& scalars,
    const Core::LinAlg::Tensor<double, 3>& xi, const Core::LinAlg::Tensor<double, 3>& n,
    const Core::LinAlg::Tensor<double, 3>& dir,
    Discret::Elements::SolidScatraCauchyNDirLinearizations<3>& linearizations);
template double Discret::Elements::SolidScatra<3>::get_normal_cauchy_stress_at_xi(
    const std::vector<double>& disp, const std::vector<double>& scalars,
    const Core::LinAlg::Tensor<double, 3>& xi, const Core::LinAlg::Tensor<double, 3>& n,
    const Core::LinAlg::Tensor<double, 3>& dir,
    Discret::Elements::SolidScatraCauchyNDirLinearizations<3>& linearizations);

FOUR_C_NAMESPACE_CLOSE