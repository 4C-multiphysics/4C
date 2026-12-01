// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_TERMINAL_UNIT_ELASTICITY_HPP
#define FOUR_C_REDUCED_LUNG_TERMINAL_UNIT_ELASTICITY_HPP

#include "4C_config.hpp"

#include "4C_reduced_lung_input.hpp"
#include "4C_reduced_lung_terminal_unit_common.hpp"
#include "4C_utils_exceptions.hpp"

#include <utility>
#include <variant>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::TerminalUnits
{
  /**
   * @brief Linear elasticity data used by terminal-unit spring response.
   */
  struct LinearElasticity
  {
    std::vector<double> elasticity_E;
    std::vector<double> elastic_pressure_p_el;
    std::vector<double> dp_el_dq;
    std::vector<double> dp_el_dv0;
  };

  /**
   * @brief Ogden hyperelasticity data used by terminal-unit spring response.
   */
  struct OgdenHyperelasticity
  {
    std::vector<double> bulk_modulus_kappa;
    std::vector<double> nonlinear_stiffening_beta;
    std::vector<double> elastic_pressure_p_el;
    std::vector<double> dp_el_dq;
    std::vector<double> dp_el_dv0;
  };

  /**
   * @brief Variant containing all supported terminal-unit elasticity model data structs.
   */
  using ElasticityModel = std::variant<LinearElasticity, OgdenHyperelasticity>;
}  // namespace ReducedLung::TerminalUnits

namespace ReducedLung::TerminalUnits::Elasticity
{
  /**
   * @brief Enum type used in reduced-lung input for elasticity model selection.
   */
  using ElasticityModelType =
      ReducedLungParameters::LungTree::TerminalUnits::ElasticityModel::ElasticityModelType;

  /**
   * @brief Human-readable name for elasticity enum values.
   */
  inline const char* elasticity_model_name(const ElasticityModelType elasticity_model_type)
  {
    switch (elasticity_model_type)
    {
      case ElasticityModelType::Linear:
        return "Linear";
      case ElasticityModelType::Ogden:
        return "Ogden";
    }
    FOUR_C_THROW("Unknown elasticity model type enum value.");
  }

  /**
   * @brief Dispatch an elasticity enum value to its concrete C++ model type.
   *
   * The callable must provide templated overloads via
   * `callable.template operator()<LinearElasticity>()` and
   * `callable.template operator()<OgdenHyperelasticity>()`.
   */
  template <typename Callable>
  void dispatch_elasticity_model_type(
      const ElasticityModelType elasticity_model_type, Callable&& callable)
  {
    switch (elasticity_model_type)
    {
      case ElasticityModelType::Linear:
        std::forward<Callable>(callable).template operator()<LinearElasticity>();
        return;
      case ElasticityModelType::Ogden:
        std::forward<Callable>(callable).template operator()<OgdenHyperelasticity>();
        return;
    }
    FOUR_C_THROW("Unknown elasticity model type enum value.");
  }

  /*
   * The elasticity model supplies the elastic pressure p_el(V, v0) and its partial derivatives to
   * the rheological model, which owns the terminal-unit equation. All functions act on one model
   * block and read the reference volume from TerminalUnitData::reference_volume_context.
   */

  /**
   * @brief Model-owned elastic-pressure partial derivatives for one terminal-unit block.
   *
   * The view avoids allocating temporary vectors during rheology assembly.
   */
  struct ElasticPressurePartialsView
  {
    const std::vector<double>& dp_el_dq;
    const std::vector<double>& dp_el_dv0;
  };

  /**
   * @brief Evaluate the elastic pressure of all elements at the current dofs.
   *
   * The values are stored in the model, which keeps them for the output.
   */
  const std::vector<double>& evaluate_elastic_pressure(ElasticityModel& elasticity_model,
      const TerminalUnitData& data, const Core::LinAlg::Vector<double>& locally_relevant_dofs,
      double dt);

  /**
   * @brief Evaluate d(p_el)/dq and d(p_el)/dv0 of all elements at the current dofs.
   */
  ElasticPressurePartialsView evaluate_elastic_pressure_partials(ElasticityModel& elasticity_model,
      const TerminalUnitData& data, const Core::LinAlg::Vector<double>& locally_relevant_dofs,
      double dt);

  /**
   * @brief Append the runtime output of the elasticity model.
   */
  void append_output(const ElasticityModel& elasticity_model, const TerminalUnitData& data,
      RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity);

  /**
   * @brief Read the parameters of all elements of the block from the input.
   */
  void initialize(ElasticityModel& elasticity_model, const TerminalUnitData& data,
      const ReducedLungParameters::LungTree::TerminalUnits::ElasticityModel& parameters);
}  // namespace ReducedLung::TerminalUnits::Elasticity

FOUR_C_NAMESPACE_CLOSE

#endif
