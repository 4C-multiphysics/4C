// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_AIRWAYS_HPP
#define FOUR_C_REDUCED_LUNG_AIRWAYS_HPP

#include "4C_config.hpp"

#include "4C_reduced_lung_airways_common.hpp"
#include "4C_reduced_lung_airways_flow_resistance.hpp"
#include "4C_reduced_lung_airways_wall_mechanics.hpp"
#include "4C_reduced_lung_dof_layout.hpp"

#include <map>
#include <variant>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::Airways
{
  /**
   * @brief One airway model block: the elements sharing a flow model and a wall model.
   */
  struct AirwayModel
  {
    AirwayData data;
    FlowModel flow_model;
    WallModel wall_model;
    AssemblyScratch scratch;
  };

  /**
   * @brief Number of equations of every airway of the block @p model: the momentum equation, and
   * for compliant walls the mass balance.
   */
  [[nodiscard]] inline int n_state_equations(const AirwayModel& model)
  {
    return std::visit([](const auto& flow, const auto& wall)
        { return flow.n_state_equations + wall.n_state_equations; }, model.flow_model,
        model.wall_model);
  }

  /**
   * @brief Number of dofs of every airway of the block @p model, see ElementDofs.
   */
  [[nodiscard]] inline int n_dofs(const AirwayModel& model) { return 2 + n_state_equations(model); }

  /**
   * @brief Local dof ids of the airway @p i of the block @p model.
   */
  [[nodiscard]] inline LocalElementDofs local_element_dofs(const AirwayModel& model, std::size_t i)
  {
    const auto& data = model.data;
    return {.p_in = data.lid_p1[i],
        .p_out = data.lid_p2[i],
        .q_in = data.lid_q1[i],
        .q_out = data.lid_q2.empty() ? data.lid_q1[i] : data.lid_q2[i]};
  }

  /**
   * @brief Container for all airway model blocks in the local partition.
   */
  struct AirwayContainer
  {
    std::vector<AirwayModel> models;
  };

  /**
   * @brief Add the airway @p global_element_id to the block of the selected flow and wall model,
   * which is created if it does not exist yet.
   *
   * @return The block the airway was added to.
   */
  AirwayModel& add_airway(AirwayContainer& airways, int global_element_id, int local_element_id,
      double ref_length,
      ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType flow_type,
      ReducedLungParameters::LungTree::Airways::WallModelType wall_type);

  /**
   * @brief Read the model parameters of all blocks from the input and initialize their state.
   *
   * Called once after all elements have been added to their blocks.
   */
  void initialize_models(AirwayContainer& airways,
      const ReducedLungParameters::LungTree::Airways& parameters,
      const ReducedLungParameters::AirProperties& air_properties);

  /**
   * @brief Evaluate the inputs of all blocks that stay constant over the Newton solve of a step,
   * e.g. the external pressure of compliant walls.
   *
   * Reads the boundary conditions, so it runs after BoundaryConditions::prepare_step() of the same
   * step.
   */
  void prepare_step(AirwayContainer& airways,
      const BoundaryConditions::BoundaryConditionContainer& boundary_conditions);

  /**
   * @brief Take the inputs of the last prepare_step() as the history of all blocks, as if that
   * step had been accepted. Starts the simulation from the inputs at the initial time.
   */
  void accept_step_inputs(AirwayContainer& airways);

  /*
   * Evaluation of one model block. The container functions below loop over all blocks.
   */

  /**
   * @brief Write the residuals of the block @p model into @p residual.
   */
  void evaluate_residual(AirwayModel& model, Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Define the fixed pattern of the rows of the block @p model in @p target, see
   * LinearizationTarget.
   */
  void initialize_linearization(const AirwayModel& model, LinearizationTarget& target);

  /**
   * @brief Write the state-dependent entries of the rows of the block @p model into @p target.
   */
  void evaluate_linearization(AirwayModel& model, LinearizationTarget& target,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Update the flow- and wall-model state of the block @p model from the current dofs.
   */
  void update_internal_state(
      AirwayModel& model, const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Advance the history of the block @p model to the accepted solution.
   */
  void end_of_timestep(
      AirwayModel& model, const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Append the runtime output of the block @p model.
   */
  void append_output(const AirwayModel& model, RuntimeOutputCollector& collector,
      ReducedLungParameters::OutputVerbosity verbosity);

  /*
   * Evaluation of all blocks of the container, in the same order and with the same meaning as the
   * block functions above.
   */

  void evaluate_residual(AirwayContainer& airways, Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  void initialize_linearization(const AirwayContainer& airways, LinearizationTarget& target);

  void evaluate_linearization(AirwayContainer& airways, LinearizationTarget& target,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  void update_internal_state(AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  void end_of_timestep(AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Assign local row ids for airway equations.
   */
  void assign_local_equation_ids(AirwayContainer& airways, int& n_local_equations);

  /**
   * @brief Assign the global dof ids of all airways from the dofs of their elements.
   */
  void assign_global_dof_ids(
      AirwayContainer& airways, const std::map<int, ElementDofs>& element_dofs);

  /**
   * @brief Append the global dof ids of all airways to @p dof_ids.
   */
  void append_global_dof_ids(const AirwayContainer& airways, std::vector<int>& dof_ids);

  /**
   * @brief Assign local dof ids from the locally relevant dof map.
   */
  void assign_local_dof_ids(
      AirwayContainer& airways, const Core::LinAlg::Map& locally_relevant_dof_map);

  /**
   * @brief Call @p visit(name, values) for every history vector of the block @p model, i.e. the
   * state a restart has to restore. The names are part of the restart format.
   */
  template <typename Visitor>
  void visit_history(AirwayModel& model, Visitor&& visit)
  {
    visit("airway_p1_n", model.data.p1_n);
    visit("airway_p2_n", model.data.p2_n);
    visit("airway_q1_n", model.data.q1_n);
    visit("airway_q2_n", model.data.q2_n);
    WallMechanics::visit_history(model.wall_model, visit);
  }
}  // namespace ReducedLung::Airways

FOUR_C_NAMESPACE_CLOSE

#endif
