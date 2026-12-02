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
#include "4C_reduced_lung_terminal_unit_common.hpp"
#include "4C_reduced_lung_terminal_unit_elasticity.hpp"
#include "4C_reduced_lung_terminal_unit_recruitment.hpp"
#include "4C_reduced_lung_terminal_unit_rheology.hpp"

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
   * @brief Container for all terminal-unit model blocks in the local partition.
   */
  struct TerminalUnitContainer
  {
    std::vector<TerminalUnitModel> models;
  };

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
   * @brief Assemble the Jacobian rows of the block @p model.
   */
  void evaluate_jacobian(TerminalUnitModel& model, Core::LinAlg::SparseMatrix& jacobian,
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

  void evaluate_jacobian(TerminalUnitContainer& terminal_units,
      Core::LinAlg::SparseMatrix& jacobian,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Insert the fixed row patterns of all blocks into the tree solver once: p1, p2, and q
   * placeholders.
   */
  void initialize_tree_linearization(
      const TerminalUnitContainer& terminal_units, TreeLinearSolver& target);

  /**
   * @brief Write the state-dependent coefficients of all blocks into the row patterns created by
   * initialize_tree_linearization().
   */
  void evaluate_tree_linearization(TerminalUnitContainer& terminal_units, TreeLinearSolver& target,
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
   * @brief Assign local dof ids from the locally relevant dof map.
   */
  void assign_local_dof_ids(
      TerminalUnitContainer& terminal_units, const Core::LinAlg::Map& locally_relevant_dof_map);
}  // namespace ReducedLung::TerminalUnits

FOUR_C_NAMESPACE_CLOSE

#endif
