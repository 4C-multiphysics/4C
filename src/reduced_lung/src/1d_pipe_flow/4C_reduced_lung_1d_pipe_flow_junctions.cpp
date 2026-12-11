// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_1d_pipe_flow_junctions.hpp"

#include "4C_utils_exceptions.hpp"
#include "4C_utils_local_newton.hpp"

#include <cmath>
#include <tuple>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  void compute_residual(Core::LinAlg::SerialDenseVector& f, const int N_connected_nodes,
      const Core::LinAlg::SerialDenseVector& x, const std::vector<double>& junction_normal,
      const std::vector<double>& junction_ref_area_A0,
      const std::vector<double>& junction_characteristic_out,
      const std::vector<double>& junction_beta, const double density_rho)
  {
    // define vectors with primary variables at junction
    std::vector<double> junction_velocity_u(N_connected_nodes);
    std::vector<double> junction_area_A(N_connected_nodes);
    for (int i = 0; i < N_connected_nodes; i++)
    {
      junction_velocity_u[i] = x(i);
      junction_area_A[i] = x(N_connected_nodes + i);
    }

    // initialize the residual
    f.putScalar(0.0);

    // fill the entities that have to do with forward characteristic speeds
    for (int i = 0; i < N_connected_nodes; i++)
    {
      f[i] = junction_velocity_u[i] +
             junction_normal[i] * 4.0 * std::pow(junction_area_A[i], 0.25) *
                 std::sqrt(0.5 * junction_beta[i] / density_rho) -
             junction_characteristic_out[i];
    }

    // fill the entities that have to do with the mass conservation
    f[N_connected_nodes] = 0.0;
    for (int i = 0; i < N_connected_nodes; i++)
    {
      f[N_connected_nodes] += junction_normal[i] * junction_area_A[i] * junction_velocity_u[i];
    }

    // fill the entities that have to do with the pressure conservation
    // reference pressure
    const double P0 =
        0.5 * density_rho * std::pow(junction_velocity_u[0], 2) +
        junction_beta[0] * (std::sqrt(junction_area_A[0]) - std::sqrt(junction_ref_area_A0[0]));
    for (int i = 1; i < N_connected_nodes; i++)
    {
      f[N_connected_nodes + i] =
          P0 - (0.5 * density_rho * std::pow(junction_velocity_u[i], 2) +
                   junction_beta[i] *
                       (std::sqrt(junction_area_A[i]) - std::sqrt(junction_ref_area_A0[i])));
    }
  }

  void compute_jacobian(Core::LinAlg::SerialDenseMatrix& jacobian, const int N_connected_nodes,
      const Core::LinAlg::SerialDenseVector& x, const std::vector<double>& junction_normal,
      const std::vector<double>& junction_beta, const double density_rho)
  {
    std::vector<double> junction_velocity_u(N_connected_nodes);
    std::vector<double> junction_area_A(N_connected_nodes);
    for (int i = 0; i < N_connected_nodes; i++)
    {
      junction_velocity_u[i] = x(i);
      junction_area_A[i] = x(N_connected_nodes + i);
    }
    jacobian.putScalar(0.0);

    // fill the entities that have to do with forward characteristic speeds
    for (int i = 0; i < N_connected_nodes; i++)
    {
      jacobian(i, i) = 1.0;
      jacobian(i, i + N_connected_nodes) = junction_normal[i] *
                                           std::pow(junction_area_A[i], -0.75) *
                                           std::sqrt(0.5 * junction_beta[i] / density_rho);
    }

    // fill the entities that have to do with the mass conservation
    for (int i = 0; i < N_connected_nodes; i++)
    {
      jacobian(N_connected_nodes, i) = junction_normal[i] * junction_area_A[i];
      jacobian(N_connected_nodes, N_connected_nodes + i) =
          junction_normal[i] * junction_velocity_u[i];
    }

    // fill the entities that have to do with the pressure conservation
    // reference pressure of first node in junction
    const double P_u = density_rho * junction_velocity_u[0];
    const double P_A = 0.5 * junction_beta[0] / (std::sqrt(junction_area_A[0]));
    // pressure conservation
    for (int i = 1; i < N_connected_nodes; i++)
    {
      jacobian(N_connected_nodes + i, 0) = P_u;
      jacobian(N_connected_nodes + i, i) = -density_rho * junction_velocity_u[i];
      jacobian(N_connected_nodes + i, N_connected_nodes) = P_A;
      jacobian(N_connected_nodes + i, N_connected_nodes + i) =
          -0.5 * junction_beta[i] / (std::sqrt(junction_area_A[i]));
    }
  }

  void get_conditions_at_junctions(const double density_rho,
      const Core::LinAlg::Vector<double>& characteristics_for_junction,
      Core::LinAlg::Vector<double>& solution_for_junction,
      const Core::LinAlg::Vector<double>& normals_for_junction,
      const Core::LinAlg::Vector<double>& area0_for_junction,
      const Core::LinAlg::Vector<double>& beta_for_junction,
      const std::vector<JunctionInfo>& all_junctions, Core::LinAlg::Vector<double>& dof_update)
  {
    for (const auto& junction : all_junctions)
    {
      // Get number of connected nodes
      const int N_connected_nodes = static_cast<int>(junction.node_ids.size());
      // create vectors for node data
      // the junction conditions are computed on every rank that participates in the junction
      std::vector<double> junction_area_A(N_connected_nodes);
      std::vector<double> junction_velocity_u(N_connected_nodes);
      std::vector<double> junction_normal(N_connected_nodes);
      std::vector<double> junction_beta(N_connected_nodes);
      std::vector<double> junction_characteristic_out(N_connected_nodes);
      std::vector<double> junction_ref_area_A0(N_connected_nodes);

      for (int i = 0; i < N_connected_nodes; ++i)
      {
        int global_node_id = junction.node_ids[i];

        // get local ID for solution
        const int local_A_id = solution_for_junction.get_map().lid(junction.dof_ids_A[i]);
        const int local_u_id = solution_for_junction.get_map().lid(junction.dof_ids_u[i]);
        const int local_node_id = characteristics_for_junction.get_map().lid(global_node_id);

        // get data from node
        junction_area_A[i] = solution_for_junction.get_values()[local_A_id];
        junction_velocity_u[i] = solution_for_junction.get_values()[local_u_id];
        junction_characteristic_out[i] = characteristics_for_junction.get_values()[local_node_id];
        junction_normal[i] = normals_for_junction.get_values()[local_node_id];

        FOUR_C_ASSERT(junction_normal[i] == -1.0 || junction_normal[i] == 1.0,
            "Junction normals need to be in/ outlet");

        junction_ref_area_A0[i] = area0_for_junction.get_values()[local_node_id];
        junction_beta[i] = beta_for_junction.get_values()[local_node_id];
      }

      /**************************************************************/
      // Newton-Raphson-method

      // first guess from old values
      // x = [u_0 u_1 ... u_N A_0 A_1 ... A_N]^T
      Core::LinAlg::SerialDenseVector x(2 * N_connected_nodes, true);
      for (int i = 0; i < N_connected_nodes; ++i)
      {
        x(i) = junction_velocity_u[i];
        x(N_connected_nodes + i) = junction_area_A[i];
      }

      auto residuum_and_jacobian_evaluator = [&](Core::LinAlg::SerialDenseVector& x_eval)
          -> std::tuple<Core::LinAlg::SerialDenseVector, Core::LinAlg::SerialDenseMatrix>
      {
        Core::LinAlg::SerialDenseVector f(2 * N_connected_nodes, true);
        compute_residual(f, N_connected_nodes, x_eval, junction_normal, junction_ref_area_A0,
            junction_characteristic_out, junction_beta, density_rho);

        Core::LinAlg::SerialDenseMatrix Jacobian(
            2 * N_connected_nodes, 2 * N_connected_nodes, true);
        compute_jacobian(
            Jacobian, N_connected_nodes, x_eval, junction_normal, junction_beta, density_rho);

        return {f, Jacobian};
      };

      x = Core::Utils::solve_local_newton(residuum_and_jacobian_evaluator, x, 1e-8, 50);

      for (int i = 0; i < N_connected_nodes; ++i)
      {
        // set A_np and u_np for application of fluxes at junctions
        dof_update.replace_global_value(junction.dof_ids_A[i], x(i + N_connected_nodes));
        dof_update.replace_global_value(junction.dof_ids_u[i], x(i));
      }
    }
  }

  void update_rhs_with_junction_properties(const double density_rho,
      Core::LinAlg::Vector<double>& rhs_junction,
      const Core::LinAlg::Vector<double>& solution_update_junction,
      const Core::LinAlg::Vector<double>& beta, const Core::LinAlg::Vector<double>& reference_area,
      const Core::LinAlg::Vector<double>& normals, const Core::LinAlg::Vector<double>& solution,
      const std::vector<JunctionInfo>& all_junctions)
  {
    for (const auto& junction : all_junctions)
    {
      for (std::size_t i = 0; i < junction.node_ids.size(); ++i)
      {
        const int global_node_id = junction.node_ids[i];
        // node found on this rank
        if (const int local_node_id = normals.get_map().lid(global_node_id); local_node_id != -1)
        {
          const int local_A_id = solution.get_map().lid(junction.dof_ids_A[i]);
          const int local_u_id = solution.get_map().lid(junction.dof_ids_u[i]);
          const int junction_dof_id_A =
              solution_update_junction.get_map().lid(junction.dof_ids_A[i]);
          const int junction_dof_id_u =
              solution_update_junction.get_map().lid(junction.dof_ids_u[i]);
          FOUR_C_ASSERT(local_A_id != -1 && local_u_id != -1,
              "Dofs of owned junction node {} are not in the solution map.", global_node_id);
          FOUR_C_ASSERT(junction_dof_id_A != -1 && junction_dof_id_u != -1,
              "Dofs of junction node {} are not in the junction update map.", global_node_id);

          const double A_condition = solution_update_junction.get_values()[junction_dof_id_A];
          const double u_condition = solution_update_junction.get_values()[junction_dof_id_u];

          const double A_n = solution.get_values()[local_A_id];
          const double u_n = solution.get_values()[local_u_id];
          const double beta_node = beta.get_values()[local_node_id];
          const double A0_node = reference_area.get_values()[local_node_id];
          const double normal_in_out = normals.get_values()[local_node_id];
          // derive flux over boundaries
          const double F1 = A_condition * u_condition;
          const double F2 =
              0.5 * std::pow(u_condition, 2) +
              (beta_node * (std::sqrt(A_condition) - std::sqrt(A0_node))) / density_rho;
          const double F1_h = A_n * u_n;
          const double F2_h = 0.5 * std::pow(u_n, 2) +
                              (beta_node * (std::sqrt(A_n) - std::sqrt(A0_node))) / density_rho;

          // set values in rhs_junction
          rhs_junction.replace_global_value(junction.dof_ids_A[i], normal_in_out * (F1_h - F1));
          rhs_junction.replace_global_value(junction.dof_ids_u[i], normal_in_out * (F2_h - F2));
        }
      }
    }
  }
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE
