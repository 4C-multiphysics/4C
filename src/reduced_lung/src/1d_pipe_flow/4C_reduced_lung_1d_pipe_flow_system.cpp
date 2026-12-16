// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_1d_pipe_flow_system.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_fem_general_assemblestrategy.hpp"
#include "4C_fem_general_element.hpp"
#include "4C_fem_general_node.hpp"
#include "4C_linalg_sparsematrix.hpp"
#include "4C_linalg_utils_sparse_algebra_manipulation.hpp"
#include "4C_reduced_lung_1d_pipe_flow_element.hpp"
#include "4C_reduced_lung_1d_pipe_flow_mesh.hpp"
#include "4C_utils_exceptions.hpp"

#include <Teuchos_ParameterList.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  namespace
  {
    /**
     * Fill the nodal parameters and set the solution to the initial state.
     */
    void initialize_parameters_and_state(System& system,
        const Core::FE::Discretization& discretization, const Parameters& parameters)
    {
      Core::LinAlg::Vector<double> thickness_th(*discretization.node_row_map());
      Core::LinAlg::Vector<double> Young(*discretization.node_row_map());

      fill_parameters(parameters, system.adjacent_pipe_element_of_node, *system.solution,
          *system.reference_area_0, thickness_th, Young, *system.beta, discretization);

      //  export to column vectors for parallel evaluation
      Core::LinAlg::export_to(*system.solution, *system.solution_for_evaluation);
      Core::LinAlg::export_to(*system.reference_area_0, *system.reference_area_0_evaluation);
      Core::LinAlg::export_to(thickness_th, *system.thickness_evaluation);
      Core::LinAlg::export_to(Young, *system.Young_evaluation);
      Core::LinAlg::export_to(*system.beta, *system.beta_evaluation);
    }

    /**
     * Compute the normals and check that all conditions sit on boundary nodes.
     */
    void compute_normals(System& system, const Core::FE::Discretization& discretization)
    {
      // Normals definition: Iteration over all elements and summing -1 for the first node, and +1
      // for the second node of the element -> Domain nodes sum up to 0, inflow nodes to -1 ,and
      // outflow nodes to +1
      for (const auto& element : discretization.my_col_element_range())
      {
        auto global_in = element.nodes()[0].global_id();
        auto global_out = element.nodes()[1].global_id();
        system.normals_evaluation->sum_into_global_value(global_in, -1);
        system.normals_evaluation->sum_into_global_value(global_out, 1);
      }

      Core::LinAlg::export_to(*system.normals_evaluation, *system.normals);
      Core::LinAlg::export_to(*system.normals, *system.normals_evaluation);

      // Conditions can only be attached to boundary nodes of the vessel network
      for (const auto& [node_id, condition] : system.node_conditions)
      {
        const int local_id = system.normals_evaluation->get_map().lid(node_id);
        if (local_id == -1) continue;  // the node is not known on this rank
        FOUR_C_ASSERT_ALWAYS(system.normals_evaluation->get_values()[local_id] != 0.0,
            "Node {} carries a boundary condition, but is not a boundary node of the vessel "
            "network.",
            node_id);
      }
    }

    /**
     * Find the junctions and outlets of the network and set up the data to evaluate them.
     */
    void build_junctions_and_outlets(System& system, const Core::FE::Discretization& discretization,
        const Parameters& parameters, const Core::Utils::FunctionManager& function_manager)
    {
      const MPI_Comm comm = discretization.get_comm();
      // Get local rank
      const int mpi_rank = Core::Communication::my_mpi_rank(comm);

      /**************************
       *Geometry check: go through geometry and check for junctions: same coordinates of nodes
       ************************/
      std::vector<NodeInfo> local_in_out_nodes;
      local_in_out_nodes.reserve(discretization.num_my_row_nodes());
      for (const auto& node : discretization.my_row_node_range())
      {
        // only add them to nodes if they are an inner or outer boundary node
        if (system.normals->get_values()[discretization.node_row_map()->lid(node.global_id())] !=
            0.0)
        {
          local_in_out_nodes.push_back(NodeInfo{
              .id = node.global_id(),
              .owner = mpi_rank,
              .dof_id_A = discretization.dof(node.user_node(), 0),
              .dof_id_u = discretization.dof(node.user_node(), 1),
              .x = node.x()[0],
              .y = node.x()[1],
              .z = node.x()[2],
          });
        }
      }

      auto all_in_out_nodes = Core::Communication::all_reduce(
          local_in_out_nodes, comm);  // contains all nodes with normal_in_out = +/-1
      std::unordered_set<int> visited_nodes;
      std::vector<int> outlet_boundary_nodes;

      for (auto it = all_in_out_nodes.begin(); it != all_in_out_nodes.end(); ++it)
      {
        const auto& [id1, owner1, dof_A1, dof_u1, x1, y1, z1] = *it;
        if (visited_nodes.contains(id1)) continue;

        JunctionInfo junction_info;
        junction_info.node_ids.push_back(id1);
        junction_info.node_owners.push_back(owner1);
        junction_info.dof_ids_A.push_back(dof_A1);
        junction_info.dof_ids_u.push_back(dof_u1);

        visited_nodes.insert(id1);
        for (auto it_other = it + 1; it_other != all_in_out_nodes.end(); ++it_other)
        {
          const auto& [id2, owner2, dof_A2, dof_u2, x2, y2, z2] = *it_other;
          // junctions
          if (constexpr double tol = 1e-10;
              std::abs(x1 - x2) < tol && std::abs(y1 - y2) < tol && std::abs(z1 - z2) < tol)
          {
            visited_nodes.insert(id2);
            junction_info.node_ids.push_back(id2);
            junction_info.node_owners.push_back(owner2);
            junction_info.dof_ids_A.push_back(dof_A2);
            junction_info.dof_ids_u.push_back(dof_u2);
          }
        }

        if (junction_info.node_ids.size() > 1)
        {
          system.junction_node_ids.insert(
              junction_info.node_ids.begin(), junction_info.node_ids.end());
          bool does_this_rank_participate = std::ranges::find(junction_info.node_owners,
                                                mpi_rank) != junction_info.node_owners.end();
          if (does_this_rank_participate) system.all_junctions.emplace_back(junction_info);
        }
        // treat single-node boundaries; outlet conditions are built after all nodes are classified
        else if (junction_info.node_ids.size() == 1 &&
                 system.normals_evaluation->get_map().lid(junction_info.node_ids.front()) != -1)
        {
          const int boundary_node_id = junction_info.node_ids.front();
          const int normal = static_cast<int>(system.normals_evaluation
                  ->get_values()[system.normals_evaluation->get_map().lid(boundary_node_id)]);

          if (normal == -1)
          {
            // inlet: flow or pressure has to be prescribed
            FOUR_C_ASSERT_ALWAYS(system.node_conditions.contains(boundary_node_id),
                "Inlet node {} needs a boundary condition 'flow' or 'pressure' (point data "
                "'bc_id').",
                boundary_node_id);
          }
          else
          {
            FOUR_C_ASSERT(normal == 1, "Boundary node {} has an invalid normal.", boundary_node_id);
            // an outlet is only applied on the rank that owns its node
            if (system.normals->get_map().lid(boundary_node_id) != -1)
              outlet_boundary_nodes.push_back(boundary_node_id);
          }
        }
      }

      system.outlet_conditions =
          make_outlet_conditions(parameters, function_manager, system.node_conditions,
              system.adjacent_pipe_element_of_node, *system.reference_area_0_evaluation,
              outlet_boundary_nodes, system.all_outlets, system.outlet_model_index_by_global_nid);
      system.trial_outlet_states.resize(system.all_outlets.size());

      // Now we have a list of all_junctions that are relevant on a rank. This means every rank know
      // which nodes/dof are required to evaluate the junction.
      std::vector<int> locally_relevant_dof_for_junctions;
      std::vector<int> locally_relevant_nodes_for_junctions;
      std::vector<int> owned_nodes_at_junctions;

      for (const auto& [node_ids, node_owners, dof_ids_A, dof_ids_u] : system.all_junctions)
      {
        // Collect nodes and dofs
        for (std::size_t i = 0; i < node_ids.size(); ++i)
        {
          int node_id = node_ids[i];
          // Locally relevant for junction
          // A
          locally_relevant_dof_for_junctions.push_back(dof_ids_A[i]);
          // u
          locally_relevant_dof_for_junctions.push_back(dof_ids_u[i]);
          // nodes and elements
          locally_relevant_nodes_for_junctions.push_back(node_id);
          // owned nodes
          if (node_owners[i] == mpi_rank)
          {
            owned_nodes_at_junctions.push_back(node_id);
          }
        }
      }

      // Define maps for junction mapping
      Core::LinAlg::Map locally_relevant_junction_dof_map(-1,
          static_cast<int>(locally_relevant_dof_for_junctions.size()),
          locally_relevant_dof_for_junctions.data(), 0, comm);
      Core::LinAlg::Map locally_relevant_junction_node_map(-1,
          static_cast<int>(locally_relevant_nodes_for_junctions.size()),
          locally_relevant_nodes_for_junctions.data(), 0, comm);
      Core::LinAlg::Map owned_junction_node_map(-1,
          static_cast<int>(owned_nodes_at_junctions.size()), owned_nodes_at_junctions.data(), 0,
          comm);

      system.solution_for_junction =
          std::make_unique<Core::LinAlg::Vector<double>>(locally_relevant_junction_dof_map);
      Core::LinAlg::export_to(*system.solution, *system.solution_for_junction);

      system.area0_for_junctions =
          std::make_unique<Core::LinAlg::Vector<double>>(locally_relevant_junction_node_map);
      Core::LinAlg::export_to(*system.reference_area_0, *system.area0_for_junctions);

      system.beta_for_junctions =
          std::make_unique<Core::LinAlg::Vector<double>>(locally_relevant_junction_node_map);
      Core::LinAlg::export_to(*system.beta, *system.beta_for_junctions);

      system.characteristics_for_junctions =
          std::make_unique<Core::LinAlg::Vector<double>>(locally_relevant_junction_node_map);
      system.owned_characteristics_at_junction =
          std::make_unique<Core::LinAlg::Vector<double>>(owned_junction_node_map);

      system.normals_for_junctions =
          std::make_unique<Core::LinAlg::Vector<double>>(locally_relevant_junction_node_map);
      Core::LinAlg::export_to(*system.normals, *system.normals_for_junctions);

      system.updated_solutions_on_junctions =
          std::make_unique<Core::LinAlg::Vector<double>>(locally_relevant_junction_dof_map);
    }

    /**
     * Apply the boundary nodes collected in the element evaluation with their boundary condition or
     * outlet model, and add the resulting boundary fluxes to the right hand side.
     */
    void apply_boundary_conditions(System& system, Core::LinAlg::Vector<double>& rhs)
    {
      for (const auto& [node_id, dof_id_A, dof_id_u, data] : system.boundary_node_states)
      {
        const bool is_inlet = data.normal == -1;
        FOUR_C_ASSERT(is_inlet || system.outlet_conditions.contains(node_id),
            "Outlet node {} has no outlet condition.", node_id);

        const auto [A_condition, u_condition] =
            is_inlet ? apply_node_condition(system.node_conditions.at(node_id), data)
                     : apply_outlet_condition(system.outlet_conditions.at(node_id), data,
                           system.all_outlets, system.trial_outlet_states);

        const double F1 = A_condition * u_condition;
        const double F2 = 0.5 * std::pow(u_condition, 2) +
                          (data.beta_element *
                              (std::sqrt(A_condition) - std::sqrt(data.reference_area_element))) /
                              system.density_rho;
        const double F1_h = data.boundary_A * data.boundary_u;
        const double F2_h = 0.5 * std::pow(data.boundary_u, 2) +
                            (data.beta_element * (std::sqrt(data.boundary_A) -
                                                     std::sqrt(data.reference_area_element))) /
                                system.density_rho;

        rhs.sum_into_global_value(dof_id_A, data.normal * (F1_h - F1));
        rhs.sum_into_global_value(dof_id_u, data.normal * (F2_h - F2));
      }
    }
  }  // namespace

  System build_system(const Core::FE::Discretization& discretization, const Parameters& parameters,
      const BoundaryNodes& bc_nodes, const Core::Utils::FunctionManager& function_manager)
  {
    System system;
    system.density_rho = parameters.fluid_properties.density;
    system.viscous_resistance_K_R =
        8.0 * std::numbers::pi * parameters.fluid_properties.dynamic_viscosity / system.density_rho;
    system.poisson_ratio_nu = parameters.vessels.wall_poisson_ratio;

    system.adjacent_pipe_element_of_node = create_adjacent_pipe_element_of_node(discretization);
    system.node_conditions =
        make_node_conditions(parameters.boundary_conditions, function_manager, bc_nodes);

    const auto make_vector = [](const Core::LinAlg::Map* map)
    { return std::make_unique<Core::LinAlg::Vector<double>>(*map); };
    system.solution = make_vector(discretization.dof_row_map());
    system.solution_for_evaluation = make_vector(discretization.dof_col_map());
    system.reference_area_0 = make_vector(discretization.node_row_map());
    system.reference_area_0_evaluation = make_vector(discretization.node_col_map());
    system.thickness_evaluation = make_vector(discretization.node_col_map());
    system.Young_evaluation = make_vector(discretization.node_col_map());
    system.beta = make_vector(discretization.node_row_map());
    system.beta_evaluation = make_vector(discretization.node_col_map());
    system.normals = make_vector(discretization.node_row_map());
    system.normals_evaluation = make_vector(discretization.node_col_map());
    system.rhs_junction = make_vector(discretization.dof_row_map());

    initialize_parameters_and_state(system, discretization, parameters);
    compute_normals(system, discretization);
    build_junctions_and_outlets(system, discretization, parameters, function_manager);
    return system;
  }

  void evaluate_step(System& system, Core::FE::Discretization& discretization,
      const std::shared_ptr<Core::LinAlg::SparseMatrix>& mass_matrix,
      const std::shared_ptr<Core::LinAlg::Vector<double>>& rhs, const double time_n,
      const double dt)
  {
    system.boundary_node_states.clear();
    system.rhs_junction->put_scalar(0.0);

    Teuchos::ParameterList dummy;
    Core::FE::AssembleStrategy strategy(0, 0, mass_matrix, nullptr, rhs, nullptr, nullptr);
    discretization.evaluate(dummy, strategy,
        [&](Core::Elements::Element& element, Core::Elements::LocationArray& la,
            Core::LinAlg::SerialDenseMatrix& element_matrix, Core::LinAlg::SerialDenseMatrix&,
            Core::LinAlg::SerialDenseVector& element_rhs, Core::LinAlg::SerialDenseVector&,
            Core::LinAlg::SerialDenseVector&)
        { evaluate_element(system, element, la, element_matrix, element_rhs, time_n, dt); });

    apply_boundary_conditions(system, *rhs);

    // export characteristics information to junction mapping
    Core::LinAlg::export_to(
        *system.owned_characteristics_at_junction, *system.characteristics_for_junctions);

    get_conditions_at_junctions(system.density_rho, *system.characteristics_for_junctions,
        *system.solution_for_junction, *system.normals_for_junctions, *system.area0_for_junctions,
        *system.beta_for_junctions, system.all_junctions, *system.updated_solutions_on_junctions);

    update_rhs_with_junction_properties(system.density_rho, *system.rhs_junction,
        *system.updated_solutions_on_junctions, *system.beta, *system.reference_area_0,
        *system.normals, *system.solution, system.all_junctions);

    // update rhs with contributions from junction
    rhs->update(1.0, *system.rhs_junction, 1.0);
  }

  void accept_step(
      System& system, const Core::LinAlg::Vector<double>& trial_solution, const double dt)
  {
    for (std::size_t i = 0; i < system.all_outlets.size(); ++i)
    {
      const OutletTrialState& trial = system.trial_outlet_states[i];
      system.all_outlets[i].update_outlet_data(trial.flow_Q, dt, trial.area_A, trial.beta,
          system.density_rho, trial.characteristic_W_outgoing);
    }

    system.solution->update(1.0, trial_solution, 0.0);
    Core::LinAlg::export_to(*system.solution, *system.solution_for_evaluation);
    Core::LinAlg::export_to(*system.solution, *system.solution_for_junction);
  }
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE
