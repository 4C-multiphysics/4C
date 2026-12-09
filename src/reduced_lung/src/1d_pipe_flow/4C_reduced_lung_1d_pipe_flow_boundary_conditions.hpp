// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_BOUNDARY_CONDITIONS_HPP
#define FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_BOUNDARY_CONDITIONS_HPP

#include "4C_config.hpp"

#include "4C_linalg_vector.hpp"
#include "4C_reduced_lung_1d_pipe_flow_input.hpp"
#include "4C_reduced_lung_1d_pipe_flow_outlet.hpp"
#include "4C_reduced_lung_helpers.hpp"
#include "4C_utils_function.hpp"
#include "4C_utils_function_of_time.hpp"

#include <cstddef>
#include <functional>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  /**
   * Condition prescribed at a boundary node of the 1D network.
   */
  enum class BoundaryConditionType
  {
    Flow,
    Pressure,
  };

  struct NodeCondition
  {
    BoundaryConditionType bc_type;
    const Core::Utils::FunctionOfTime* function = nullptr;
  };

  struct ReflectionOutlet
  {
    double factor;
  };

  struct OutletModelIndex
  {
    std::size_t index;
  };

  using OutletCondition = std::variant<NodeCondition, ReflectionOutlet, OutletModelIndex>;
  using OutletConditionMap = std::unordered_map<int, OutletCondition>;

  /**
   * State at a boundary node of the network that is needed to apply its boundary condition
   * or an outlet model.
   */
  struct BoundaryConditionData
  {
    double time_n;
    double dt;
    double density_rho;
    double boundary_A;
    double boundary_u;
    double reference_area_element;
    double beta_element;
    double boundary_Pext;
    double characteristic_W_outgoing;
    double c_0;
    int normal;
    double viscous_resistance_K_R;
  };

  using BoundaryNodes = decltype(ReducedLung::LungMesh::bc_nodes);

  /**
   * Converged state at an outlet with an outlet model, needed to update the history of the model
   * once the time step is accepted.
   */
  struct OutletTrialState
  {
    double flow_Q;
    double area_A;
    double beta;
    double characteristic_W_outgoing;
  };

  /**
   * Assign the flow and pressure conditions of the input to the mesh nodes with the matching
   * `bc_id` and check that every definition and every `bc_id` of the mesh is used.
   */
  std::unordered_map<int, NodeCondition> make_node_conditions(
      const Parameters::BoundaryConditions& boundary_conditions,
      const std::function<const Core::Utils::FunctionOfTime&(int)>& function_of_time_by_id,
      const BoundaryNodes& bc_nodes);

  /**
   * Create the condition of every outlet node in @p outlet_boundary_nodes: a prescribed flow or
   * pressure if no global outlet model is defined, otherwise a reflection or an outlet model. The
   * outlet models are appended to @p all_outlets.
   */
  OutletConditionMap make_outlet_conditions(const Parameters& parameters,
      const std::function<const Core::Utils::FunctionOfAnything&(int)>& function_of_anything_by_id,
      const std::unordered_map<int, NodeCondition>& node_conditions,
      const std::unordered_map<int, int>& adjacent_pipe_element_of_node,
      const Core::LinAlg::Vector<double>& reference_area_0_evaluation,
      const std::vector<int>& outlet_boundary_nodes, std::vector<OutletModels::Outlet>& all_outlets,
      std::unordered_map<int, std::size_t>& outlet_model_index_by_global_nid);

  /**
   * Applies a boundary node with a prescribed pressure or flow. Used for inlets and for outlets
   * without an outlet model. Returns the boundary state (A, u).
   */
  std::pair<double, double> apply_node_condition(
      const NodeCondition& condition, const BoundaryConditionData& data);

  /**
   * Get conditions for A and u when flow Q is prescribed. Computed through Newton-Raphson with
   * f = (W_in - W_out)^4 /1024 (rho/beta)^2 /2 * (W_in + W_out) .
   * W_out is known from the domain, W_in needs to be determined from prescribed Q.
   * Constants needed for computation are the fluid density @param density_rho and the prescribed
   * flow in @param Q_condition .
   * Known parameters at the node are @param boundary_A0 @param characteristic_W_outgoing
   * @param beta
   * The computed conditions for A and u are written to @param A_condition and @param u_condition
   */
  void conditions_from_newton_raphson(const double density_rho, const double Q_condition,
      const double boundary_A0, const double characteristic_W_outgoing, const double beta,
      double& A_condition, double& u_condition);

  /**
   * Applies an outlet node with its outlet condition. Every alternative of OutletCondition needs
   * its own overload, so a new alternative does not compile until it is handled here. Returns
   * the boundary state (A, u). The history of the outlet models is not updated here, the data for
   * the update is stored in @p trial_outlet_states instead.
   */
  std::pair<double, double> apply_outlet_condition(const OutletCondition& outlet_condition,
      const BoundaryConditionData& data, std::vector<OutletModels::Outlet>& all_outlets,
      std::vector<OutletTrialState>& trial_outlet_states);
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE

#endif
