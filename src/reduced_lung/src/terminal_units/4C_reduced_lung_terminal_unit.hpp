// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_TERMINAL_UNIT_HPP
#define FOUR_C_REDUCED_LUNG_TERMINAL_UNIT_HPP

#include "4C_config.hpp"

#include "4C_linalg_map.hpp"
#include "4C_reduced_lung_dof_layout.hpp"
#include "4C_reduced_lung_terminal_unit_common.hpp"
#include "4C_reduced_lung_terminal_unit_elasticity.hpp"
#include "4C_reduced_lung_terminal_unit_recruitment.hpp"
#include "4C_reduced_lung_terminal_unit_rheology.hpp"

#include <map>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::TerminalUnits
{
  /**
   * @brief One terminal-unit model block: the elements sharing a rheological, an elasticity, and a
   * recruitment model.
   */
  struct TerminalUnitModel
  {
    TerminalUnitData data;
    RheologicalModel rheological_model;
    ElasticityModel elasticity_model;
    RecruitmentModel recruitment_model;
    AssemblyScratch scratch;
  };

  /**
   * @brief Number of dofs of every terminal unit, see ElementDofs: a terminal unit has a single
   * flow.
   */
  constexpr int n_dofs = 3;

  /**
   * @brief Local dof ids of the terminal unit @p i of the block @p model.
   */
  [[nodiscard]] inline LocalElementDofs local_element_dofs(
      const TerminalUnitModel& model, std::size_t i)
  {
    const auto& data = model.data;
    return {.p_in = data.lid_p1[i], .p_out = data.lid_p2[i], .q_in = data.lid_q[i], .q_out = -1};
  }

  /**
   * @brief Container for all terminal-unit model blocks in the local partition.
   */
  struct TerminalUnitContainer
  {
    std::vector<TerminalUnitModel> models;
  };

  /**
   * @brief Add the terminal unit @p global_element_id to the block of the selected rheological,
   * elasticity, and recruitment model, which is created if it does not exist yet.
   */
  void add_terminal_unit(TerminalUnitContainer& terminal_units, int global_element_id,
      int local_element_id,
      ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel::RheologicalModelType
          rheological_type,
      ReducedLungParameters::LungTree::TerminalUnits::ElasticityModel::ElasticityModelType
          elasticity_type,
      ReducedLungParameters::LungTree::TerminalUnits::RecruitmentModel::PressureLawType
          recruitment_type);

  /**
   * @brief Read the model parameters of all blocks from the input and initialize their state.
   *
   * Called once after all elements have been added to their blocks. Seeds the gas volume of each
   * element with its initial reference volume.
   */
  void initialize_models(TerminalUnitContainer& terminal_units,
      const ReducedLungParameters::LungTree::TerminalUnits& parameters);

  /*
   * Evaluation of one model block. The container functions below loop over all blocks.
   */

  /**
   * @brief Write the residuals of the block @p model into @p residual.
   */
  void evaluate_residual(TerminalUnitModel& model, Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Define the fixed pattern of the rows of the block @p model in @p target, see
   * LinearizationTarget.
   */
  void initialize_linearization(const TerminalUnitModel& model, LinearizationTarget& target);

  /**
   * @brief Write the state-dependent entries of the rows of the block @p model into @p target.
   */
  void evaluate_linearization(TerminalUnitModel& model, LinearizationTarget& target,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Bring the block @p model in sync with the current dofs.
   *
   * Assembly reads the reference volume from TerminalUnitData::reference_volume_context, so the
   * solver calls this whenever the dofs change, before any assembler.
   */
  void update_internal_state(TerminalUnitModel& model,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Advance volume and model history of the block @p model to the accepted solution.
   */
  void end_of_timestep(TerminalUnitModel& model,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Append the runtime output of the block @p model.
   */
  void append_output(const TerminalUnitModel& model, RuntimeOutputCollector& collector,
      ReducedLungParameters::OutputVerbosity verbosity);

  /*
   * Evaluation of all blocks of the container, in the same order and with the same meaning as the
   * block functions above.
   */

  void evaluate_residual(TerminalUnitContainer& terminal_units,
      Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  void initialize_linearization(
      const TerminalUnitContainer& terminal_units, LinearizationTarget& target);

  void evaluate_linearization(TerminalUnitContainer& terminal_units, LinearizationTarget& target,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  void update_internal_state(TerminalUnitContainer& terminal_units,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  void end_of_timestep(TerminalUnitContainer& terminal_units,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Assign local row ids for terminal-unit equations.
   */
  void assign_local_equation_ids(TerminalUnitContainer& terminal_units, int& n_local_equations);

  /**
   * @brief Assign the global dof ids of all terminal units from the dofs of their elements.
   */
  void assign_global_dof_ids(
      TerminalUnitContainer& terminal_units, const std::map<int, ElementDofs>& element_dofs);

  /**
   * @brief Append the global dof ids of all terminal units to @p dof_ids.
   */
  void append_global_dof_ids(
      const TerminalUnitContainer& terminal_units, std::vector<int>& dof_ids);

  /**
   * @brief Assign local dof ids from the locally relevant dof map.
   */
  void assign_local_dof_ids(
      TerminalUnitContainer& terminal_units, const Core::LinAlg::Map& locally_relevant_dof_map);

  /**
   * @brief Call @p visit(name, values) for every history vector of the block @p model, i.e. the
   * state a restart has to restore. The names are part of the restart format.
   */
  template <typename Visitor>
  void visit_history(TerminalUnitModel& model, Visitor&& visit)
  {
    visit("terminal_unit_volume", model.data.volume_v);
    Rheology::visit_history(model.rheological_model, visit);
    Recruitment::visit_history(model.recruitment_model, visit);
  }
}  // namespace ReducedLung::TerminalUnits

FOUR_C_NAMESPACE_CLOSE

#endif
