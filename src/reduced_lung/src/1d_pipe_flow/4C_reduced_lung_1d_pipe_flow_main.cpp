// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_1d_pipe_flow_main.hpp"

#include "4C_comm_utils.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_fem_general_assemblestrategy.hpp"
#include "4C_fem_general_element.hpp"
#include "4C_fem_general_extract_values.hpp"
#include "4C_fem_general_node.hpp"
#include "4C_fem_general_utils_gausspoints.hpp"
#include "4C_global_data.hpp"
#include "4C_io_discretization_visualization_writer_mesh.hpp"
#include "4C_linalg_serialdensematrix.hpp"
#include "4C_linalg_serialdensevector.hpp"
#include "4C_linalg_utils_sparse_algebra_manipulation.hpp"
#include "4C_linear_solver_method_linalg.hpp"
#include "4C_rebalance.hpp"
#include "4C_reduced_lung_1d_pipe_flow_boundary_conditions.hpp"
#include "4C_reduced_lung_1d_pipe_flow_helpers.hpp"
#include "4C_reduced_lung_1d_pipe_flow_junctions.hpp"
#include "4C_reduced_lung_1d_pipe_flow_outlet.hpp"
#include "4C_reduced_lung_1d_pipe_flow_resulttest.hpp"
#include "4C_reduced_lung_1d_pipe_flow_structured_tree.hpp"
#include "4C_reduced_lung_helpers.hpp"
#include "4C_utils_function.hpp"
#include "4C_utils_function_of_time.hpp"

#include <Teuchos_StandardParameterEntryValidators.hpp>

#include <algorithm>
#include <array>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

FOUR_C_NAMESPACE_OPEN
namespace ReducedLung::PipeFlow1D
{
  namespace
  {
    struct OneDPipeFlowContext
    {
      const Parameters* parameters;
      std::function<const Core::Utils::FunctionOfTime&(int)> function_of_time_by_id;
      std::function<const Core::Utils::FunctionOfAnything&(int)> function_of_anything_by_id;
      const Teuchos::ParameterList* io_parameters;
      std::shared_ptr<Core::IO::OutputControl> output_control_file;
      const Teuchos::ParameterList* linear_solver_parameters;
      std::function<const Teuchos::ParameterList&(int)> solver_params_callback;
      Core::IO::Verbositylevel verbosity;
      std::function<void(std::shared_ptr<Core::Utils::ResultTest>)> add_field_test;
      std::function<void(MPI_Comm)> test_all;
      MPI_Comm local_comm;
      Core::Rebalance::RebalanceParameters rebalance_parameters;
    };

    OneDPipeFlowContext make_reduced_lung_1d_pipe_flow_context_from_problem(
        Global::Problem& problem, const Parameters& parameters)
    {
      return OneDPipeFlowContext{
          .parameters = &parameters,
          .function_of_time_by_id = [&problem](
                                        int function_id) -> const Core::Utils::FunctionOfTime&
          {
            return problem.function_manager().function_by_id<Core::Utils::FunctionOfTime>(
                function_id);
          },
          .function_of_anything_by_id =
              [&problem](int function_id) -> const Core::Utils::FunctionOfAnything&
          { return problem.function_by_id<Core::Utils::FunctionOfAnything>(function_id); },
          .io_parameters = &problem.io_params(),
          .output_control_file = problem.output_control_file(),
          .linear_solver_parameters = &problem.solver_params(parameters.dynamics.linear_solver),
          .solver_params_callback = problem.solver_params_callback(),
          .verbosity =
              Teuchos::getIntegralValue<Core::IO::Verbositylevel>(problem.io_params(), "VERBOSITY"),
          .add_field_test = [&problem](std::shared_ptr<Core::Utils::ResultTest> result_test)
          { problem.add_field_test(result_test); },
          .test_all = [&problem](MPI_Comm comm) { problem.test_all(comm); },
          .local_comm = problem.get_communicators().local_comm(),
          .rebalance_parameters =
              Core::Rebalance::RebalanceParameters{
                  .mesh_partitioning_parameters =
                      problem.parameters().get<Core::Rebalance::MeshPartitioningParameters>(
                          "MESH PARTITIONING"),
                  .geometric_search_parameters =
                      Core::GeometricSearch::geometric_search_params_factory(problem.parameters())},
      };
    }

    /**
     * Build the discretization of the vessel network from the VTU mesh. The parameters of the pipes
     * are evaluated per element.
     */
    std::shared_ptr<Core::FE::Discretization> build_discretization_from_vtu(
        const OneDPipeFlowContext& context, ReducedLung::LungMesh& mesh_info)
    {
      auto discretization =
          std::make_shared<Core::FE::Discretization>("artery", context.local_comm, 3);

      mesh_info = ReducedLung::build_discretization_from_mesh(
          *discretization, context.parameters->geometry.file, context.rebalance_parameters, 2);
      ReducedLung::resolve_mesh_data_fields(*discretization, mesh_info.mesh);

      mesh_info.mesh = {};

      discretization->fill_complete();
      return discretization;
    }

    std::unordered_map<int, int> create_adjacent_pipe_element_of_node(
        const Core::FE::Discretization& discretization)
    {
      std::unordered_map<int, int> adjacent_pipe_element_of_node;
      for (const auto& element : discretization.my_col_element_range())
      {
        for (const auto& node : element.nodes())
        {
          adjacent_pipe_element_of_node.emplace(node.global_id(), element.global_id());
        }
      }
      return adjacent_pipe_element_of_node;
    }
  }  // namespace

  void run_one_d_pipe_flow(const OneDPipeFlowContext& context)
  {
    // parameters for time and blood from input file
    const auto& pipe = context.parameters->vessels;
    const auto& dynamics = context.parameters->dynamics;
    const auto& fluid = context.parameters->fluid_properties;

    // constants of the solver, derived from the input
    const double density_rho = fluid.density;
    const double viscosity_mu = fluid.dynamic_viscosity;
    // viscous resistance of flow per unit length of tube
    const double viscous_resistance_K_R = 8.0 * std::numbers::pi * viscosity_mu / density_rho;
    const double poisson_ratio_nu = pipe.wall_poisson_ratio;
    const int n_steps = dynamics.number_of_steps;
    const int result_every = dynamics.results_every;

    // geometry read from VTU mesh: the pipe cells form the discretization, boundary conditions
    // are assigned to its nodes via their `bc_id`
    ReducedLung::LungMesh mesh_info;
    std::shared_ptr<Core::FE::Discretization> discretization =
        build_discretization_from_vtu(context, mesh_info);

    const auto adjacent_pipe_element_of_node =
        create_adjacent_pipe_element_of_node(*discretization);

    const std::unordered_map<int, NodeCondition> node_conditions =
        make_node_conditions(context.parameters->boundary_conditions,
            context.function_of_time_by_id, mesh_info.bc_nodes);

    // vectors with nodal properties (changing over time)
    Core::LinAlg::Vector<double> solution(*discretization->dof_row_map());
    Core::LinAlg::Vector<double> pressure_solution(*discretization->node_row_map());
    Core::LinAlg::Vector<double> flow_solution(*discretization->node_row_map());
    Core::LinAlg::Vector<double> radius_solution(*discretization->node_row_map());
    Core::LinAlg::Vector<double> solution_for_evaluation(*discretization->dof_col_map());

    // Vectors with elemental geometry and material parameters on nodal vectors
    Core::LinAlg::Vector<double> reference_area_0(*discretization->node_row_map());
    Core::LinAlg::Vector<double> reference_area_0_evaluation(*discretization->node_col_map());
    Core::LinAlg::Vector<double> thickness_th(*discretization->node_row_map());
    Core::LinAlg::Vector<double> thickness_evaluation(*discretization->node_col_map());
    Core::LinAlg::Vector<double> Young(*discretization->node_row_map());
    Core::LinAlg::Vector<double> Young_evaluation(*discretization->node_col_map());
    Core::LinAlg::Vector<double> beta(*discretization->node_row_map());
    Core::LinAlg::Vector<double> beta_evaluation(*discretization->node_col_map());

    fill_parameters(*context.parameters, adjacent_pipe_element_of_node, solution, reference_area_0,
        thickness_th, Young, beta, radius_solution, *discretization);

    //  export to column vectors for parallel evaluation
    Core::LinAlg::export_to(solution, solution_for_evaluation);
    Core::LinAlg::export_to(reference_area_0, reference_area_0_evaluation);
    Core::LinAlg::export_to(thickness_th, thickness_evaluation);
    Core::LinAlg::export_to(Young, Young_evaluation);
    Core::LinAlg::export_to(beta, beta_evaluation);

    pressure_solution.put_scalar(0.0);
    flow_solution.put_scalar(0.0);

    auto mass_matrix =
        std::make_shared<Core::LinAlg::SparseMatrix>(*discretization->dof_row_map(), 4);
    auto rhs = std::make_shared<Core::LinAlg::Vector<double>>(*discretization->dof_row_map());
    auto rhs_junction =
        std::make_shared<Core::LinAlg::Vector<double>>(*discretization->dof_row_map());

    // Normals definition: Iteration over all elements and summing -1 for the first node, and +1
    // for the second node of the element -> Domain nodes sum up to 0, inflow nodes to -1 ,and
    // outflow nodes to +1
    Core::LinAlg::Vector<double> normals(*discretization->node_row_map());
    Core::LinAlg::Vector<double> normals_evaluation(*discretization->node_col_map());

    for (const auto& element : discretization->my_col_element_range())
    {
      auto global_in = element.nodes()[0].global_id();
      auto global_out = element.nodes()[1].global_id();
      normals_evaluation.sum_into_global_value(global_in, -1);
      normals_evaluation.sum_into_global_value(global_out, 1);
    }

    Core::LinAlg::export_to(normals_evaluation, normals);
    Core::LinAlg::export_to(normals, normals_evaluation);

    // Conditions can only be attached to boundary nodes of the vessel network
    for (const auto& [node_id, condition] : node_conditions)
    {
      const int local_id = normals_evaluation.get_map().lid(node_id);
      if (local_id == -1) continue;  // the node is not known on this rank
      FOUR_C_ASSERT_ALWAYS(normals_evaluation.get_values()[local_id] != 0.0,
          "Node {} carries a boundary condition, but is not a boundary node of the vessel "
          "network.",
          node_id);
    }

    // Get local rank
    const int mpi_rank = Core::Communication::my_mpi_rank(discretization->get_comm());
    const auto comm = discretization->get_comm();

    /**************************
     *Geometry check: go through geometry and check for junctions: same coordinates of nodes
     ************************/
    std::vector<NodeInfo> local_in_out_nodes;
    local_in_out_nodes.reserve(discretization->num_my_row_nodes());
    for (const auto& node : discretization->my_row_node_range())
    {
      // only add them to nodes if they are an inner or outer boundary node
      if (normals.get_values()[discretization->node_row_map()->lid(node.global_id())] != 0.0)
      {
        local_in_out_nodes.push_back(NodeInfo{
            .id = node.global_id(),
            .owner = mpi_rank,
            .dof_id_A = discretization->dof(node.user_node(), 0),
            .dof_id_u = discretization->dof(node.user_node(), 1),
            .x = node.x()[0],
            .y = node.x()[1],
            .z = node.x()[2],
        });
      }
    }

    auto all_in_out_nodes = Core::Communication::all_reduce(
        local_in_out_nodes, comm);  // contains all nodes with normal_in_out = +/-1
    std::unordered_set<int> visited_nodes;
    std::vector<JunctionInfo> all_junctions;
    // Nodes of all junctions, including those this rank does not participate in.
    std::unordered_set<int> junction_node_ids;
    std::vector<int> outlet_boundary_nodes;
    std::vector<OutletModels::Outlet> all_outlets;
    std::unordered_map<int, std::size_t> outlet_model_index_by_global_nid;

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
        junction_node_ids.insert(junction_info.node_ids.begin(), junction_info.node_ids.end());
        bool does_this_rank_participate = std::ranges::find(junction_info.node_owners, mpi_rank) !=
                                          junction_info.node_owners.end();
        if (does_this_rank_participate) all_junctions.emplace_back(junction_info);
      }
      // treat single-node boundaries; outlet conditions are built after all nodes are classified
      else if (junction_info.node_ids.size() == 1 &&
               normals_evaluation.get_map().lid(junction_info.node_ids.front()) != -1)
      {
        const int boundary_node_id = junction_info.node_ids.front();
        const int normal = static_cast<int>(
            normals_evaluation.get_values()[normals_evaluation.get_map().lid(boundary_node_id)]);

        if (normal == -1)
        {
          // inlet: flow or pressure has to be prescribed
          FOUR_C_ASSERT_ALWAYS(node_conditions.contains(boundary_node_id),
              "Inlet node {} needs a boundary condition 'flow' or 'pressure' (point data "
              "'bc_id').",
              boundary_node_id);
        }
        else
        {
          FOUR_C_ASSERT(normal == 1, "Boundary node {} has an invalid normal.", boundary_node_id);
          outlet_boundary_nodes.push_back(boundary_node_id);
        }
      }
    }

    const OutletConditionMap outlet_conditions =
        make_outlet_conditions(*context.parameters, context.function_of_anything_by_id,
            node_conditions, adjacent_pipe_element_of_node, reference_area_0_evaluation,
            outlet_boundary_nodes, all_outlets, outlet_model_index_by_global_nid);
    // Now we have a list of all_junctions that are relevant on a rank. This means every rank know
    // which nodes/dof are required to evaluate the junction.
    std::vector<int> locally_relevant_dof_for_junctions;
    std::vector<int> locally_relevant_nodes_for_junctions;
    std::vector<int> owned_nodes_at_junctions;

    for (const auto& [node_ids, node_owners, dof_ids_A, dof_ids_u] : all_junctions)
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
    Core::LinAlg::Map owned_junction_node_map(-1, static_cast<int>(owned_nodes_at_junctions.size()),
        owned_nodes_at_junctions.data(), 0, comm);

    Core::LinAlg::Vector<double> solution_for_junction(locally_relevant_junction_dof_map);
    Core::LinAlg::export_to(solution, solution_for_junction);

    Core::LinAlg::Vector<double> area0_for_junctions(locally_relevant_junction_node_map);
    Core::LinAlg::export_to(reference_area_0, area0_for_junctions);

    Core::LinAlg::Vector<double> beta_for_junctions(locally_relevant_junction_node_map);
    Core::LinAlg::export_to(beta, beta_for_junctions);

    Core::LinAlg::Vector<double> characteristics_for_junctions(locally_relevant_junction_node_map);
    Core::LinAlg::Vector<double> owned_characteristics_at_junction(owned_junction_node_map);

    Core::LinAlg::Vector<double> normals_for_junctions(locally_relevant_junction_node_map);
    Core::LinAlg::export_to(normals, normals_for_junctions);

    Core::LinAlg::Vector<double> updated_solutions_on_junctions(locally_relevant_junction_dof_map);

    /************/

    double time_n = 0.0;
    double dt = dynamics.time_increment;

    Core::FE::AssembleStrategy strategy(0, 0, mass_matrix, nullptr, rhs, nullptr, nullptr);

    const auto compute_local_contributions =
        [&](Core::Elements::Element& element, Core::Elements::LocationArray& la,
            Core::LinAlg::SerialDenseMatrix& element_matrix, Core::LinAlg::SerialDenseMatrix&,
            Core::LinAlg::SerialDenseVector& element_rhs, Core::LinAlg::SerialDenseVector&,
            Core::LinAlg::SerialDenseVector&) -> void
    {
      // Values on element (constant over element)
      int in_id = reference_area_0_evaluation.get_map().lid(element.node_ids()[0]);
      const double beta_element = beta_evaluation.get_values()[in_id];
      const double Young_element = Young_evaluation.get_values()[in_id];
      const double thickness_element = thickness_evaluation.get_values()[in_id];
      const double reference_area_element = reference_area_0_evaluation.get_values()[in_id];

      Core::LinAlg::Matrix<2, 1> Pext_node;
      Pext_node(0, 0) = 0;
      Pext_node(1, 0) = 0;

      // check size of element_matrix
      FOUR_C_ASSERT(element_matrix.num_cols() == 4, "Internal error.");
      FOUR_C_ASSERT(element_matrix.num_rows() == 4, "Internal error.");
      Core::FE::GaussIntegration gauss_integration(element.shape());
      // get solution at time n for local element
      std::vector<double> local_solution =
          Core::FE::extract_values(solution_for_evaluation, la[0].lm_);

      // check if element is part of a boundary or junction
      std::array<bool, 2> is_junction = {false, false};
      std::array<bool, 2> is_boundary = {false, false};
      std::array<int, 2> normal_in_out = {0, 0};

      for (int inode = 0; inode < element.num_node(); ++inode)
      {
        int global_node_id = element.nodes()[inode]->id();
        // Check that node is on rank
        if (auto normal_id = normals_evaluation.get_map().lid(global_node_id); normal_id != -1)
        {
          normal_in_out[inode] = static_cast<int>(normals_evaluation.get_values()[normal_id]);

          FOUR_C_ASSERT(
              normal_in_out[inode] == 0 || normal_in_out[inode] == 1 || normal_in_out[inode] == -1,
              "Normals should be 0, 1 or -1");
        }

        // check if junction or outer boundary

        // set property if node is junction or boundary
        if (junction_node_ids.contains(global_node_id))
        {
          is_junction[inode] = true;
        }
        else if (normal_in_out[inode] == -1 || normal_in_out[inode] == 1)
        {
          is_boundary[inode] = true;
        }
        FOUR_C_ASSERT(is_junction[inode] + is_boundary[inode] == 0 ||
                          is_junction[inode] + is_boundary[inode] == 1,
            "Node can only be part of boundary OR junction. Or be part of the "
            "domain.");
      }


      // Computation of domain
      for (int gp = 0; gp < gauss_integration.num_points(); ++gp)
      {
        const double* xi = gauss_integration.point(gp);
        double weight = gauss_integration.weight(gp);

        // get dNdxi and N at xi
        Core::LinAlg::Matrix<1, 2> dN_dxi_1dof;
        shape_function_1d_deriv1(dN_dxi_1dof, *xi, element.shape());
        Core::LinAlg::Matrix<1, 2> N_1dof;
        shape_function_1d(N_1dof, *xi, element.shape());

        // derivatives on elements
        constexpr double dA0_dxi_gp =
            0;  // since A0 is assumed as elemental value, no spatial derivative
        constexpr double dYoung_dxi_gp =
            0;  // since Young is assumed as elemental value, no spatial derivative

        // Defining the shape function matrices
        Core::LinAlg::Matrix<2, 2 * 2> N_matrix;
        //  Defining the matrix : derivative of shape functions
        Core::LinAlg::Matrix<2, 2 * 2> dNdxi_matrix;
        // Define parameters based on gp, fill N and dNdxi
        N_matrix.clear();
        dNdxi_matrix.clear();
        // define shape function matrices
        for (int i = 0; i < 2; i++)
        {
          dNdxi_matrix(0, 2 * i) = dN_dxi_1dof(0, i);
          dNdxi_matrix(1, 2 * i + 1) = dN_dxi_1dof(0, i);

          N_matrix(0, 2 * i) = N_1dof(0, i);
          N_matrix(1, 2 * i + 1) = N_1dof(0, i);
        }

        // Calculate the length of artery element
        const double L = compute_length(element);
        FOUR_C_ASSERT(L != 0, "Length of element is zero on element {}", element.id());
        // Calculate further helpers
        const double det = L * 0.5;
        const double inv_det = 1.0 / det;

        // U = [A u]^T
        Core::LinAlg::Matrix<2, 1> U;
        U.put_scalar(0.0);
        for (int i = 0; i < 2; i++)
        {
          for (int j = 0; j < 4; j++)
          {
            U(i, 0) += N_matrix(i, j) * local_solution[j];
          }
        }

        double area_A = U(0);
        FOUR_C_ASSERT(area_A > 0, "area < 0");
        double velocity_u = U(1);

        // flux dF/dU
        Core::LinAlg::Matrix<2, 2> H;
        H(0, 0) = velocity_u;
        H(0, 1) = area_A;
        H(1, 0) = 0.5 * beta_element / (density_rho * std::sqrt(area_A));
        H(1, 1) = velocity_u;

        // Define helpers for test functions Psi
        // characteristic speed lambda = |u +/- c|
        const double sound_speed = std::sqrt(0.5 * beta_element * std::sqrt(area_A) / density_rho);
        const double lambda_max =
            std::max(std::abs(velocity_u + sound_speed), std::abs(velocity_u - sound_speed));

        const double delta = std::abs(0.5 * L / lambda_max);
        // Define the test functions according to Petrov Galerkin Psi = N + delta * H^T * dNdxi
        // * dxidx
        Core::LinAlg::Matrix<2, 2 * 2> Psi_matrix;
        compute_psi_matrix(Psi_matrix, N_matrix, dNdxi_matrix, H, L, delta);

        //--------------------------------------------------------------------------------------
        // compute element_matrix
        for (int i = 0; i < 4; ++i)
        {
          for (int j = 0; j < 4; ++j)
          {
            for (int k = 0; k < 2; ++k)
            {
              element_matrix(i, j) += weight * det * Psi_matrix(k, i) * N_matrix(k, j);
            }
          }
        }

        //----------------------------------------------------------------------------------
        // Compute right hand side
        //(Psi^T, F(U)) - (Psi^T, H * dU/dx)

        //  Psi * H * Nxi * local_solution
        for (int i = 0; i < 4; ++i)
        {
          for (int j = 0; j < 2; ++j)
          {
            for (int k = 0; k < 2; ++k)
            {
              for (int l = 0; l < 4; ++l)
              {
                element_rhs(i) += (-1.0) *
                                  (Psi_matrix(j, i) * H(j, k) * dNdxi_matrix(k, l) * inv_det *
                                      local_solution[l]) *
                                  weight * det;
              }
            }
          }
        }

        // source term:F(U) = [0, f]
        // f = K_R * u - dp_dbeta dbeta_dx + dp_dA0 * dA0_dx
        const double dp_dbeta = std::sqrt(area_A) - std::sqrt(reference_area_element);
        //(A_0 (h_0 * dE/dx + dh_0/dx * E) - h_0 * E * dA_0/dx ) / A_0^2
        // assumption: thickness = const
        const double dbeta_dx =
            (std::sqrt(std::numbers::pi) *
                    ((thickness_element * dYoung_dxi_gp * inv_det) * reference_area_element) -
                thickness_element * Young_element * dA0_dxi_gp * inv_det) /
            std::pow(reference_area_element * (1 - std::pow(poisson_ratio_nu, 2)), 2);
        const double dp_dA0 = ((-0.5) * beta_element) / std::sqrt(reference_area_element);

        Core::LinAlg::Matrix<2, 1> S;
        S.put_scalar(0.0);
        S(1, 0) +=
            (-1 / density_rho) * (viscous_resistance_K_R * density_rho * velocity_u / area_A +
                                     dp_dA0 * dA0_dxi_gp * inv_det + dp_dbeta * dbeta_dx);

        // Apply source term
        for (int i = 0; i < 4; ++i)
        {
          for (int j = 0; j < 2; ++j)
          {
            element_rhs(i) += Psi_matrix(j, i) * S(j, 0) * det * weight;
          }
        }
      }

      //-------------------------------------------------------------------------------------------
      // BOUNDARY CONDITIONS
      //----------------------------------------------------------------------------------------
      // iterate over both nodes in element
      for (int boundary_local_index = 0; boundary_local_index < element.num_node();
          ++boundary_local_index)
      {
        if (is_boundary[boundary_local_index] || is_junction[boundary_local_index])
        {
          double xi = normal_in_out[boundary_local_index];
          Core::LinAlg::Matrix<2, 2 * 2> N_matrix;
          //  Defining the matrix : derivative of shape functions
          Core::LinAlg::Matrix<2, 2 * 2> dNdxi_matrix;
          // get dNdxi and N at xi
          Core::LinAlg::Matrix<1, 2> dN_dxi_1dof;
          shape_function_1d_deriv1(dN_dxi_1dof, xi, element.shape());
          Core::LinAlg::Matrix<1, 2> N_1dof;
          shape_function_1d(N_1dof, xi, element.shape());

          N_matrix.clear();
          dNdxi_matrix.clear();
          // define shape function matrices
          for (int i = 0; i < 2; i++)
          {
            dNdxi_matrix(0, 2 * i) = dN_dxi_1dof(0, i);
            dNdxi_matrix(1, 2 * i + 1) = dN_dxi_1dof(0, i);

            N_matrix(0, 2 * i) = N_1dof(0, i);
            N_matrix(1, 2 * i + 1) = N_1dof(0, i);
          }

          // get values at boundary node
          double boundary_Pext = Pext_node(boundary_local_index, 0);
          // get values at other node
          int inner_local_index = 1 - boundary_local_index;
          int boundary_A_index = 2 * boundary_local_index;
          int inner_A_index = 2 * inner_local_index;

          // read in current boundary values from solution vector
          double boundary_A = local_solution[boundary_A_index];
          double boundary_u = local_solution[boundary_A_index + 1];

          // flux dF/dU
          Core::LinAlg::Matrix<2, 2> H;
          H(0, 0) = boundary_u;
          H(0, 1) = boundary_A;
          H(1, 0) = 0.5 * beta_element / (density_rho * std::sqrt(boundary_A));
          H(1, 1) = boundary_u;

          // Define the test functions according to Petrov Galerkin Psi = N + delta * H^T *
          // dNdxi * dxidx

          // sound speed at boundary node
          const double sound_speed_c_boundary =
              std::sqrt(0.5 * beta_element * (std::sqrt(boundary_A) / density_rho));
          const double lambda_max = std::max(std::abs(boundary_u + sound_speed_c_boundary),
              std::abs(boundary_u - sound_speed_c_boundary));
          const double L = compute_length(element);
          const double delta = std::abs(0.5 * L / lambda_max);
          Core::LinAlg::Matrix<2, 2 * 2> Psi_matrix;
          compute_psi_matrix(Psi_matrix, N_matrix, dNdxi_matrix, H, L, delta);
          //++++++++++++++++++

          // read in current element values from solution vector
          double inner_A = local_solution[inner_A_index];
          double inner_u = local_solution[inner_A_index + 1];

          double lambda_out =
              boundary_u + (normal_in_out[boundary_local_index]) * sound_speed_c_boundary;
          // lambda_1 > 0, lambda_2 < 0
          if (boundary_u > sound_speed_c_boundary)
          {
            FOUR_C_ASSERT(
                false, "Flow not subcritical in element {} at time {}", element.id(), time_n);
          }

          FOUR_C_ASSERT(normal_in_out[boundary_local_index] * lambda_out * dt < L,
              "Characteristic computation out of element {}.", element.id());

          // extrapolation: computation of outgoing characteristic extrapolated from last time
          // step (x = 0 + lambda_2 * dt)
          double N1 = 1 - normal_in_out[boundary_local_index] * (dt * lambda_out / L);
          double N2 = normal_in_out[boundary_local_index] * dt * lambda_out / L;

          // extrapolation of variables at x = lambda * dt
          double A_l = N1 * boundary_A + N2 * inner_A;
          double u_l = N1 * boundary_u + N2 * inner_u;
          double c_l = std::sqrt(beta_element * std::sqrt(A_l) / (2 * density_rho));

          // defining outgoing characteristic at dt*lambda
          double characteristic_W_outgoing = u_l + normal_in_out[boundary_local_index] * 4 * c_l;
          // characteristics in reference state
          double c_0 =
              std::sqrt(beta_element * std::sqrt(reference_area_element) / (2 * density_rho));

          // if junction, update outgoing characteristics
          if (is_junction[boundary_local_index])
          {
            // update characteristics for later junction computation
            if (int global_id = element.node_ids()[boundary_local_index];
                owned_characteristics_at_junction.get_map().lid(global_id) >= 0)
            {
              owned_characteristics_at_junction.replace_local_value(
                  owned_characteristics_at_junction.get_map().lid(global_id),
                  characteristic_W_outgoing);
            }
          }

          //-------------------------------------------------------------------------------
          // when outer boundary: prescribed boundary condition or outlet model
          //-------------------------------------------------------------------------------
          else
          {
            const int global_node_id = element.node_ids()[boundary_local_index];

            const BoundaryConditionData boundary_condition_data{.time_n = time_n,
                .dt = dt,
                .density_rho = density_rho,
                .boundary_A = boundary_A,
                .boundary_u = boundary_u,
                .reference_area_element = reference_area_element,
                .beta_element = beta_element,
                .boundary_Pext = boundary_Pext,
                .characteristic_W_outgoing = characteristic_W_outgoing,
                .c_0 = c_0,
                .normal = normal_in_out[boundary_local_index],
                .viscous_resistance_K_R = viscous_resistance_K_R};

            // outlet
            const auto close_outlet = [&]()
            {
              const auto outlet_condition_it = outlet_conditions.find(global_node_id);
              FOUR_C_ASSERT(outlet_condition_it != outlet_conditions.end(),
                  "Outlet node {} has no outlet condition.", global_node_id);

              return apply_outlet_condition(
                  outlet_condition_it->second, boundary_condition_data, all_outlets);
            };

            const bool is_inlet = normal_in_out[boundary_local_index] == -1;
            const auto [A_condition, u_condition] =
                is_inlet ? apply_node_condition(
                               node_conditions.at(global_node_id), boundary_condition_data)
                         : close_outlet();

            FOUR_C_ASSERT(
                (boundary_u + sound_speed_c_boundary) * dt / L < 1, "CFL condition violated.");

            double F1 = A_condition * u_condition;
            double F2 =
                0.5 * std::pow(u_condition, 2) +
                (beta_element * (std::sqrt(A_condition) - std::sqrt(reference_area_element))) /
                    density_rho;
            double F1_h = boundary_A * boundary_u;
            double F2_h =
                0.5 * std::pow(boundary_u, 2) +
                (beta_element * (std::sqrt(boundary_A) - std::sqrt(reference_area_element))) /
                    density_rho;

            element_rhs(2 * boundary_local_index) +=
                normal_in_out[boundary_local_index] * (F1_h - F1);
            element_rhs(2 * boundary_local_index + 1) +=
                normal_in_out[boundary_local_index] * (F2_h - F2);
          }  // boundary
        }  // boundary || junction
      }  // loop over nodes in element
    };

    /** --------------------------------------------------------------------------------------------
     * Time steps
     */
    Teuchos::ParameterList dummy;
    // Visualization setup
    Core::IO::DiscretizationVisualizationWriterMesh visualization_writer(
        discretization, Core::IO::visualization_parameters_factory(
                            context.io_parameters->sublist("RUNTIME VTK OUTPUT"),
                            *context.output_control_file, 0.0));
    visualization_writer.reset();
    visualization_writer.append_element_owner("Owner");
    visualization_writer.append_result_data_vector_with_context(
        solution, Core::IO::OutputEntity::dof, {"A", "u"});
    visualization_writer.append_result_data_vector_with_context(
        pressure_solution, Core::IO::OutputEntity::node, {"p"});
    visualization_writer.append_result_data_vector_with_context(
        flow_solution, Core::IO::OutputEntity::node, {"Q"});
    visualization_writer.append_result_data_vector_with_context(
        radius_solution, Core::IO::OutputEntity::node, {"r"});
    visualization_writer.write_to_disk(0.0, 0);

    // Setup solver
    Core::LinAlg::Solver solver(*context.linear_solver_parameters, discretization->get_comm(),
        context.solver_params_callback, context.verbosity);

    auto y = std::make_shared<Core::LinAlg::Vector<double>>(*discretization->dof_row_map());

    // Time loop
    for (int i = 0; i < n_steps; i++)
    {
      time_n = i * dt;
      const double time_np = time_n + dt;

      // get mass_matrix and rhs
      discretization->evaluate(dummy, strategy, compute_local_contributions);

      // export characteristics information to junction mapping
      Core::LinAlg::export_to(owned_characteristics_at_junction, characteristics_for_junctions);

      get_conditions_at_junctions(density_rho, characteristics_for_junctions, solution_for_junction,
          normals_for_junctions, area0_for_junctions, beta_for_junctions, all_junctions,
          updated_solutions_on_junctions);

      update_rhs_with_junction_properties(density_rho, *rhs_junction,
          updated_solutions_on_junctions, beta, reference_area_0, normals, solution, all_junctions);

      //     update rhs with contributions from junction
      rhs->update(1.0, *rhs_junction, 1.0);

      mass_matrix->epetra_matrix().FillComplete();

      solver.hard_reset();
      // y = M^-1 * rhs
      [[maybe_unused]] int error = solver.solve(mass_matrix, y, rhs, {});
      FOUR_C_ASSERT(error == 0, "Error Code {}: solver solve failed.", error);

      mass_matrix->zero();

      // U_n+1 = 1.0 * U_n + dt*y
      solution.update(dt, y->as_multi_vector(), 1.0);
      Core::LinAlg::export_to(solution, solution_for_evaluation);
      Core::LinAlg::export_to(solution, solution_for_junction);

      // reset used vectors
      rhs->put_scalar(0.0);
      rhs_junction->put_scalar(0.0);
      y->put_scalar(0.0);

      if (result_every > 0 && (i + 1) % result_every == 0)
      {
        // output for visualization
        for (const auto& node : discretization->my_row_node_range())
        {
          int local_id = discretization->node_row_map()->lid(node.global_id());
          const int A_dof = discretization->dof(node.user_node(), 0);
          const int u_dof = discretization->dof(node.user_node(), 1);
          const int A_id = solution.get_map().lid(A_dof);
          const int u_id = solution.get_map().lid(u_dof);
          FOUR_C_ASSERT(solution.get_values()[A_id] > 0,
              "area in solution_np < 0 at node {}, time {}", node.global_id(), time_n);
          double pressure_p =
              beta.get_values()[local_id] * (std::sqrt(solution.get_values()[A_id]) -
                                                std::sqrt(reference_area_0.get_values()[local_id]));
          pressure_solution.replace_local_value(local_id, pressure_p);
          flow_solution.replace_local_value(
              local_id, solution.get_values()[A_id] * solution.get_values()[u_id]);
          radius_solution.replace_local_value(
              local_id, std::sqrt(solution.get_values()[A_id] / std::numbers::pi));
        }

        TEUCHOS_FUNC_TIME_MONITOR("Write output");
        visualization_writer.reset();
        visualization_writer.append_element_owner("Owner");
        visualization_writer.append_result_data_vector_with_context(
            solution, Core::IO::OutputEntity::dof, {"A", "u"});
        visualization_writer.append_result_data_vector_with_context(
            pressure_solution, Core::IO::OutputEntity::node, {"p"});
        visualization_writer.append_result_data_vector_with_context(
            flow_solution, Core::IO::OutputEntity::node, {"Q"});
        visualization_writer.append_result_data_vector_with_context(
            radius_solution, Core::IO::OutputEntity::node, {"r"});

        visualization_writer.write_to_disk(time_np, i + 1);
      }
    }
    Teuchos::TimeMonitor::summarize();
    // Result tests
    auto sol_ptr = std::make_shared<const Core::LinAlg::Vector<double>>(solution);
    std::shared_ptr<Core::Utils::ResultTest> resulttest =
        std::make_shared<ResultTest>(discretization, sol_ptr, std::move(all_outlets),
            std::move(outlet_model_index_by_global_nid));
    context.add_field_test(resulttest);
    context.test_all(discretization->get_comm());
  }

  void pipe_flow_1d_main()
  {
    Global::Problem& problem = *Global::Problem::instance();
    const auto parameters = problem.parameters().get<Parameters>("reduced_lung_1d_pipe_flow");
    const OneDPipeFlowContext context =
        make_reduced_lung_1d_pipe_flow_context_from_problem(problem, parameters);
    run_one_d_pipe_flow(context);
  }
}  // namespace ReducedLung::PipeFlow1D
FOUR_C_NAMESPACE_CLOSE
