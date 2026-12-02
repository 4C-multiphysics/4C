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
   * @brief Container for all airway model blocks in the local partition.
   */
  struct AirwayContainer
  {
    std::vector<AirwayModel> models;
  };

  /**
   * @brief Read the model parameters of all blocks from the input and initialize their state.
   *
   * Called once after all elements have been added to their blocks.
   */
  void initialize_models(
      AirwayContainer& airways, const ReducedLungParameters::LungTree::Airways& parameters);

  /**
   * @brief Evaluate the inputs of all blocks that stay constant over the Newton solve of the step
   * ending at @p time, e.g. the external pressure of compliant walls.
   *
   * Reads the boundary conditions, so it runs after BoundaryConditions::prepare_step().
   */
  void prepare_step(AirwayContainer& airways,
      const BoundaryConditions::BoundaryConditionContainer& boundary_conditions, double time);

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
   * @brief Assemble the Jacobian rows of the block @p model.
   */
  void evaluate_jacobian(AirwayModel& model, Core::LinAlg::SparseMatrix& jacobian,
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

  /**
   * @brief Assemble airway residual contributions for all local model blocks.
   */
  void update_residual_vector(Core::LinAlg::Vector<double>& res_vector, AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Assemble airway Jacobian contributions for all local model blocks.
   */
  void update_jacobian(Core::LinAlg::SparseMatrix& jac, AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Assemble static airway structured tree-linearization row patterns.
   *
   * Appends the coefficient row patterns consumed by the direct and generic structured tree
   * assembly paths.
   */
  void update_static_tree_linearization(TreeLinearSolver& target, AirwayContainer& airways);

  /**
   * @brief Update dynamic airway structured tree-linearization coefficients for all local blocks.
   *
   * Replaces only the flow-dependent coefficients in the row patterns created by
   * update_static_tree_linearization().
   */
  void update_tree_linearization(TreeLinearSolver& target, AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Assign local row ids for airway equations.
   */
  void assign_local_equation_ids(AirwayContainer& airways, int& n_local_equations);

  /**
   * @brief Assign local dof ids from the locally relevant dof map.
   */
  void assign_local_dof_ids(
      const Core::LinAlg::Map& locally_relevant_dof_map, AirwayContainer& airways);

  /**
   * @brief Synchronize model-internal state from converged dofs.
   */
  void update_internal_state_vectors(AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Run end-of-step updates, including history-variable advancement.
   */
  void end_of_timestep_routine(AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);
}  // namespace ReducedLung::Airways

FOUR_C_NAMESPACE_CLOSE

#endif
