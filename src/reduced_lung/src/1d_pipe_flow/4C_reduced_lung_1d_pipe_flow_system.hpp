// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_SYSTEM_HPP
#define FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_SYSTEM_HPP

#include "4C_config.hpp"

#include "4C_linalg_vector.hpp"
#include "4C_reduced_lung_1d_pipe_flow_boundary_conditions.hpp"
#include "4C_reduced_lung_1d_pipe_flow_input.hpp"
#include "4C_reduced_lung_1d_pipe_flow_junctions.hpp"
#include "4C_reduced_lung_1d_pipe_flow_outlet.hpp"

#include <cstddef>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace Core::FE
{
  class Discretization;
}  // namespace Core::FE

namespace Core::LinAlg
{
  class SparseMatrix;
}  // namespace Core::LinAlg

namespace Core::Utils
{
  class FunctionManager;
}  // namespace Core::Utils

namespace ReducedLung::PipeFlow1D
{
  /**
   * @brief State at a boundary node collected during the element evaluation; the boundary
   * condition is applied after all elements are evaluated.
   */
  struct BoundaryNodeState
  {
    int node_id;
    int dof_id_A;
    int dof_id_u;
    BoundaryConditionData data;
  };

  /**
   * @brief The equations of one 1D pipe flow network on this rank and the state they act on.
   *
   * The state is the accepted solution [A_0 u_0 A_1 u_1 ...]^T. The parameters of the pipes are
   * stored on the nodes, taken from an adjacent pipe element. Vectors on the row maps are owned by
   * this rank; their copies on the column maps (`_evaluation`) are read by the element
   * evaluation.
   */
  struct System
  {
    //! Density of the fluid.
    double density_rho = 0.0;
    //! Viscous resistance of flow per unit length of tube.
    double viscous_resistance_K_R = 0.0;
    //! Poisson ratio of the vessel walls.
    double poisson_ratio_nu = 0.0;

    //! An adjacent pipe element of every column node, by global node id.
    std::unordered_map<int, int> adjacent_pipe_element_of_node;
    //! Flow or pressure condition of every node with a `bc_id` of the mesh, by global node id.
    std::unordered_map<int, NodeCondition> node_conditions;

    //! Accepted solution [A_0 u_0 A_1 u_1 ...]^T.
    std::unique_ptr<Core::LinAlg::Vector<double>> solution;
    std::unique_ptr<Core::LinAlg::Vector<double>> solution_for_evaluation;

    //! Elemental geometry and material parameters on nodal vectors.
    std::unique_ptr<Core::LinAlg::Vector<double>> reference_area_0;
    std::unique_ptr<Core::LinAlg::Vector<double>> reference_area_0_evaluation;
    std::unique_ptr<Core::LinAlg::Vector<double>> thickness_evaluation;
    std::unique_ptr<Core::LinAlg::Vector<double>> Young_evaluation;
    std::unique_ptr<Core::LinAlg::Vector<double>> beta;
    std::unique_ptr<Core::LinAlg::Vector<double>> beta_evaluation;
    //! -1 at inlets, +1 at outlets, and 0 at inner nodes of the network.
    std::unique_ptr<Core::LinAlg::Vector<double>> normals;
    std::unique_ptr<Core::LinAlg::Vector<double>> normals_evaluation;

    //! Boundary nodes owned by this rank, collected in the element evaluation of evaluate_step().
    std::vector<BoundaryNodeState> boundary_node_states;
    //! Outlet data of the last evaluate_step(), taken over by accept_step().
    std::vector<OutletTrialState> trial_outlet_states;

    //! Outlets owned by this rank, including the history of their models.
    OutletConditionMap outlet_conditions;
    std::vector<OutletModels::Outlet> all_outlets;
    std::unordered_map<int, std::size_t> outlet_model_index_by_global_nid;

    //! Junctions this rank participates in.
    std::vector<JunctionInfo> all_junctions;
    //! Nodes of all junctions, including those this rank does not participate in.
    std::unordered_set<int> junction_node_ids;
    std::unique_ptr<Core::LinAlg::Vector<double>> solution_for_junction;
    std::unique_ptr<Core::LinAlg::Vector<double>> area0_for_junctions;
    std::unique_ptr<Core::LinAlg::Vector<double>> beta_for_junctions;
    std::unique_ptr<Core::LinAlg::Vector<double>> characteristics_for_junctions;
    std::unique_ptr<Core::LinAlg::Vector<double>> owned_characteristics_at_junction;
    std::unique_ptr<Core::LinAlg::Vector<double>> normals_for_junctions;
    std::unique_ptr<Core::LinAlg::Vector<double>> updated_solutions_on_junctions;
    //! Contribution of the junctions to the right hand side.
    std::unique_ptr<Core::LinAlg::Vector<double>> rhs_junction;
  };

  /**
   * @brief Set up the parameters, the initial state, the junctions, and the boundary conditions
   * and outlets of the pipes of @p discretization. Collective.
   *
   * @param bc_nodes Constrained nodes, grouped by the id of their boundary condition definition.
   */
  System build_system(const Core::FE::Discretization& discretization, const Parameters& parameters,
      const BoundaryNodes& bc_nodes, const Core::Utils::FunctionManager& function_manager);

  /**
   * @brief Assemble the @p mass_matrix and the right hand side @p rhs of the step from the
   * accepted state at @p time_n to @p time_n + @p dt, including the fluxes at the boundaries and
   * junctions. The data to advance the outlet models is kept in System::trial_outlet_states.
   */
  void evaluate_step(System& system, Core::FE::Discretization& discretization,
      const std::shared_ptr<Core::LinAlg::SparseMatrix>& mass_matrix,
      const std::shared_ptr<Core::LinAlg::Vector<double>>& rhs, double time_n, double dt);

  /**
   * @brief Make @p trial_solution the accepted state and advance the history of the outlet models
   * with the data of the last evaluate_step() of step size @p dt.
   */
  void accept_step(System& system, const Core::LinAlg::Vector<double>& trial_solution, double dt);
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE

#endif
