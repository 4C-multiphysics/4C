// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_TERMINAL_UNIT_RHEOLOGY_HPP
#define FOUR_C_REDUCED_LUNG_TERMINAL_UNIT_RHEOLOGY_HPP

#include "4C_config.hpp"

#include "4C_reduced_lung_input.hpp"
#include "4C_reduced_lung_terminal_unit_common.hpp"
#include "4C_reduced_lung_terminal_unit_elasticity.hpp"
#include "4C_utils_exceptions.hpp"

#include <utility>
#include <variant>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::TerminalUnits
{
  /**
   * @brief Kelvin-Voigt rheology data (parallel spring-dashpot branch).
   */
  struct KelvinVoigt
  {
    //! The input value that selects this model.
    static constexpr auto type = ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel::
        RheologicalModelType::KelvinVoigt;

    std::vector<double> viscosity_eta;
  };

  /**
   * @brief Four-element Maxwell rheology data.
   *
   * Stores the Kelvin-Voigt branch viscosity and Maxwell branch parameters plus the history
   * variable for Maxwell pressure.
   */
  struct FourElementMaxwell
  {
    //! The input value that selects this model.
    static constexpr auto type = ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel::
        RheologicalModelType::FourElementMaxwell;

    std::vector<double> viscosity_eta;
    std::vector<double> elasticity_E_m;
    std::vector<double> viscosity_eta_m;
    std::vector<double> maxwell_pressure_p_m;
  };

  /**
   * @brief Variant containing all supported terminal-unit rheology model data structs.
   */
  using RheologicalModel = std::variant<KelvinVoigt, FourElementMaxwell>;
}  // namespace ReducedLung::TerminalUnits

namespace ReducedLung::TerminalUnits::Rheology
{
  /**
   * @brief Enum type used in reduced-lung input for rheological model selection.
   */
  using RheologicalModelType =
      ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel::RheologicalModelType;

  /*
   * The rheological model owns the terminal-unit equation
   *   p1 - p2 - p_el(V, v0) - (viscous terms) = 0,
   * the elasticity model supplies p_el and its derivatives. All functions act on one model block.
   */

  /**
   * @brief Write the terminal-unit residuals of the block into @p residual.
   */
  void evaluate_residual(const RheologicalModel& rheological_model,
      ElasticityModel& elasticity_model, const TerminalUnitData& data,
      Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Define the fixed p1, p2, and q pattern of the terminal-unit rows of the block in
   * @p target, see LinearizationTarget. The pattern is the same for all rheological models.
   */
  void initialize_linearization(const TerminalUnitData& data, LinearizationTarget& target);

  /**
   * @brief Write the p1, p2, and q entries of the terminal-unit rows into @p target.
   *
   * Coupled recruitment makes the pressure entries state-dependent as well as the q one.
   */
  void evaluate_linearization(const RheologicalModel& rheological_model,
      ElasticityModel& elasticity_model, const TerminalUnitData& data, AssemblyScratch& scratch,
      LinearizationTarget& target, const Core::LinAlg::Vector<double>& locally_relevant_dofs,
      double dt);

  /**
   * @brief Advance the rheology history to the accepted solution of the time step @p dt.
   */
  void end_of_timestep(RheologicalModel& rheological_model, const TerminalUnitData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Append the runtime output of the rheological model.
   */
  void append_output(const RheologicalModel& rheological_model, const TerminalUnitData& data,
      RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity);

  /**
   * @brief Read the parameters of all elements of the block from the input and initialize the
   * history.
   */
  void initialize(RheologicalModel& rheological_model, const TerminalUnitData& data,
      const ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel& parameters);

  /**
   * @brief Call @p visit(name, values) for every history vector of the rheological model, i.e.
   * the state a restart has to restore. The names are part of the restart format.
   */
  template <typename Visitor>
  void visit_history(KelvinVoigt& /*model*/, Visitor&& /*visit*/)
  {
  }

  template <typename Visitor>
  void visit_history(FourElementMaxwell& model, Visitor&& visit)
  {
    visit("terminal_unit_maxwell_pressure", model.maxwell_pressure_p_m);
  }

  template <typename Visitor>
  void visit_history(RheologicalModel& rheological_model, Visitor&& visit)
  {
    std::visit([&](auto& model) { visit_history(model, visit); }, rheological_model);
  }
}  // namespace ReducedLung::TerminalUnits::Rheology

FOUR_C_NAMESPACE_CLOSE

#endif
