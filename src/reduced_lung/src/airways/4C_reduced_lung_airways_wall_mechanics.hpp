// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_AIRWAYS_WALL_MECHANICS_HPP
#define FOUR_C_REDUCED_LUNG_AIRWAYS_WALL_MECHANICS_HPP

#include "4C_config.hpp"

#include "4C_reduced_lung_airways_common.hpp"
#include "4C_reduced_lung_airways_flow_resistance.hpp"
#include "4C_reduced_lung_input.hpp"
#include "4C_utils_exceptions.hpp"

#include <utility>
#include <variant>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::BoundaryConditions
{
  struct BoundaryConditionContainer;
}

namespace ReducedLung::Airways
{
  /**
   * @brief Rigid airway wall model data.
   */
  struct RigidWall
  {
    //! Wall equations per airway element.
    static constexpr int n_state_equations = 0;
  };

  /**
   * @brief Kelvin-Voigt airway wall model data based on dissertation M. Ismail (2014).
   *
   * The wall responds to the transmural pressure, i.e. the airway pressure minus the external
   * pressure acting on the outside of the wall. The external pressure is a prescribed input per
   * airway and time step (zero unless set): the wall equation only sees its change over a step,
   * so the state at the start of the simulation is the reference state of the wall.
   */
  struct KelvinVoigtWall
  {
    //! Wall equations per airway element: the mass balance of the compliant airway.
    static constexpr int n_state_equations = 1;

    std::vector<double> wall_poisson_ratio;
    std::vector<double> wall_elasticity;
    std::vector<double> wall_thickness;
    std::vector<double> viscous_time_constant;
    std::vector<double> viscous_phase_shift;
    std::vector<double> area_n;

    std::vector<double> area;
    std::vector<double> viscous_resistance_Rvisc;
    std::vector<double> compliance_C;
    std::vector<double> gamma_w;
    std::vector<double> beta_w;

    using ExternalPressureType =
        ReducedLungParameters::LungTree::Airways::WallModel::KelvinVoigt::ExternalPressure::Type;

    //! Where the external pressure of every airway comes from.
    std::vector<ExternalPressureType> external_pressure_type;
    //! Boundary condition definition the external pressure follows, -1 if none.
    std::vector<int> external_pressure_bc_id;
    //! External pressure on the wall at the end of the current time step.
    std::vector<double> external_pressure;
    //! External pressure on the wall at the end of the last accepted time step.
    std::vector<double> external_pressure_n;
  };

  /**
   * @brief Variant containing all supported airway wall models.
   */
  using WallModel = std::variant<RigidWall, KelvinVoigtWall>;
}  // namespace ReducedLung::Airways

namespace ReducedLung::Airways::WallMechanics
{
  /**
   * @brief Enum type used in reduced-lung input for airway wall-model selection.
   */
  using WallModelType = ReducedLungParameters::LungTree::Airways::WallModelType;

  /**
   * @brief Human-readable name for airway wall-model enum values.
   */
  inline const char* wall_model_name(const WallModelType wall_model_type)
  {
    switch (wall_model_type)
    {
      case WallModelType::Rigid:
        return "Rigid";
      case WallModelType::KelvinVoigt:
        return "KelvinVoigt";
    }
    FOUR_C_THROW("Unknown airway wall model type enum value.");
  }

  /**
   * @brief Dispatch a wall-model enum value to its concrete C++ model type.
   */
  template <typename Callable>
  void dispatch_wall_model_type(const WallModelType wall_model_type, Callable&& callable)
  {
    switch (wall_model_type)
    {
      case WallModelType::Rigid:
        std::forward<Callable>(callable).template operator()<RigidWall>();
        return;
      case WallModelType::KelvinVoigt:
        std::forward<Callable>(callable).template operator()<KelvinVoigtWall>();
        return;
    }
    FOUR_C_THROW("Unknown airway wall model type enum value.");
  }

  /*
   * The wall model owns the equations of an airway: the momentum equation, and for compliant walls
   * also the mass balance. The flow model supplies the resistance and inertia in them for the
   * FlowState the wall hands it; the wall applies the chain rule through its area. All functions
   * act on one model block; the buffers in @p scratch are overwritten.
   */

  /**
   * @brief Write the airway residuals of the block into @p residual.
   */
  void evaluate_residual(const WallModel& wall_model, const FlowModel& flow_model,
      const AirwayData& data, AssemblyScratch& scratch, Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Assemble the airway rows of the sparse Jacobian. Inserts the full rows into an unfilled
   * matrix and replaces only the state-dependent flow entries afterwards.
   */
  void evaluate_jacobian(const WallModel& wall_model, const FlowModel& flow_model,
      const AirwayData& data, AssemblyScratch& scratch, Core::LinAlg::SparseMatrix& jacobian,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Insert the fixed row pattern of the airway equations into the tree solver once.
   *
   * The flow entries are placeholders that evaluate_tree_linearization() replaces.
   */
  void initialize_tree_linearization(
      const WallModel& wall_model, const AirwayData& data, TreeLinearSolver& target);

  /**
   * @brief Write the state-dependent flow coefficients of the airway rows into the tree solver.
   */
  void evaluate_tree_linearization(const WallModel& wall_model, const FlowModel& flow_model,
      const AirwayData& data, AssemblyScratch& scratch, TreeLinearSolver& target,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief The state the flow model sees: the lumen area and the flows of all elements of the
   * block. The flows are stored in @p scratch, so the result is valid until it is overwritten.
   */
  FlowState flow_state(const WallModel& wall_model, const AirwayData& data,
      AssemblyScratch& scratch, const Core::LinAlg::Vector<double>& locally_relevant_dofs);

  /**
   * @brief Update the state-dependent wall quantities, e.g. area and compliance, from the dofs.
   */
  void update_internal_state(WallModel& wall_model, const AirwayData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Evaluate the inputs of the wall that stay constant over the Newton solve of the step
   * ending at @p time, e.g. an external pressure that follows a pleural pressure definition.
   */
  void prepare_step(WallModel& wall_model, const AirwayData& data,
      const BoundaryConditions::BoundaryConditionContainer& boundary_conditions, double time);

  /**
   * @brief Take the inputs of the last prepare_step() as the history, as if that step had been
   * accepted. Starts the simulation from the inputs at the initial time.
   */
  void accept_step_inputs(WallModel& wall_model, const AirwayData& data);

  /**
   * @brief Advance the wall history to the accepted solution of the time step @p dt.
   */
  void end_of_timestep(WallModel& wall_model, const AirwayData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt);

  /**
   * @brief Append the runtime output of the wall model.
   */
  void append_output(const WallModel& wall_model, const AirwayData& data,
      RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity);

  /**
   * @brief Read the parameters of all elements of the block from the input and initialize the
   * wall state at the reference area.
   */
  void initialize(WallModel& wall_model, const AirwayData& data,
      const ReducedLungParameters::LungTree::Airways::WallModel& parameters);
}  // namespace ReducedLung::Airways::WallMechanics

FOUR_C_NAMESPACE_CLOSE

#endif
