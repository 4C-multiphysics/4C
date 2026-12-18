// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_1d_pipe_flow_element.hpp"

#include "4C_fem_general_extract_values.hpp"
#include "4C_fem_general_node.hpp"
#include "4C_fem_general_utils_gausspoints.hpp"
#include "4C_reduced_lung_1d_pipe_flow_system.hpp"
#include "4C_utils_exceptions.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  double compute_length(const Core::Elements::Element& element)
  {
    const auto& p1 = element.nodes()[0]->x();
    const auto& p2 = element.nodes()[1]->x();

    // Calculate the length of artery element
    const double sum_of_squares = (p1[0] - p2[0]) * (p1[0] - p2[0]) +
                                  (p1[1] - p2[1]) * (p1[1] - p2[1]) +
                                  (p1[2] - p2[2]) * (p1[2] - p2[2]);
    const double L = std::sqrt(sum_of_squares);
    return L;
  }

  void compute_psi_matrix(Core::LinAlg::Matrix<2, 4>& Psi_matrix,
      const Core::LinAlg::Matrix<2, 4>& N_matrix, const Core::LinAlg::Matrix<2, 4>& dNdxi_matrix,
      const Core::LinAlg::Matrix<2, 2>& flux_jacobian, const double L, const double delta)
  {
    const double inv_det = 2.0 / L;
    Psi_matrix = N_matrix;
    for (int i = 0; i < 2; i++)
    {
      for (int j = 0; j < 4; j++)
      {
        for (int k = 0; k < 2; k++)
        {
          Psi_matrix(i, j) += delta * flux_jacobian(k, i) * dNdxi_matrix(k, j) * inv_det;
        }
      }
    }
  }

  void evaluate_element(System& system, Core::Elements::Element& element,
      Core::Elements::LocationArray& la, Core::LinAlg::SerialDenseMatrix& element_matrix,
      Core::LinAlg::SerialDenseVector& element_rhs, const double time_n, const double dt)
  {
    // Values on element (constant over element)
    int in_id = system.reference_area_0_evaluation->get_map().lid(element.node_ids()[0]);
    const double beta_element = system.beta_evaluation->get_values()[in_id];
    const double Young_element = system.Young_evaluation->get_values()[in_id];
    const double thickness_element = system.thickness_evaluation->get_values()[in_id];
    const double reference_area_element = system.reference_area_0_evaluation->get_values()[in_id];

    Core::LinAlg::Matrix<2, 1> Pext_node;
    Pext_node(0, 0) = 0;
    Pext_node(1, 0) = 0;

    // check size of element_matrix
    FOUR_C_ASSERT(element_matrix.num_cols() == 4, "Internal error.");
    FOUR_C_ASSERT(element_matrix.num_rows() == 4, "Internal error.");
    Core::FE::GaussIntegration gauss_integration(element.shape());
    // get solution at time n for local element
    std::vector<double> local_solution =
        Core::FE::extract_values(*system.solution_for_evaluation, la[0].lm_);

    // check if element is part of a boundary or junction
    std::array<bool, 2> is_junction = {false, false};
    std::array<bool, 2> is_boundary = {false, false};
    std::array<int, 2> normal_in_out = {0, 0};

    for (int inode = 0; inode < element.num_node(); ++inode)
    {
      int global_node_id = element.nodes()[inode]->id();
      // Check that node is on rank
      if (auto normal_id = system.normals_evaluation->get_map().lid(global_node_id);
          normal_id != -1)
      {
        normal_in_out[inode] = static_cast<int>(system.normals_evaluation->get_values()[normal_id]);

        FOUR_C_ASSERT(
            normal_in_out[inode] == 0 || normal_in_out[inode] == 1 || normal_in_out[inode] == -1,
            "Normals should be 0, 1 or -1");
      }

      // check if junction or outer boundary

      // set property if node is junction or boundary
      if (system.junction_node_ids.contains(global_node_id))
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
      H(1, 0) = 0.5 * beta_element / (system.density_rho * std::sqrt(area_A));
      H(1, 1) = velocity_u;

      // Define helpers for test functions Psi
      // characteristic speed lambda = |u +/- c|
      const double sound_speed =
          std::sqrt(0.5 * beta_element * std::sqrt(area_A) / system.density_rho);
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
              element_rhs(i) +=
                  (-1.0) *
                  (Psi_matrix(j, i) * H(j, k) * dNdxi_matrix(k, l) * inv_det * local_solution[l]) *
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
          std::pow(reference_area_element * (1 - std::pow(system.poisson_ratio_nu, 2)), 2);
      const double dp_dA0 = ((-0.5) * beta_element) / std::sqrt(reference_area_element);

      Core::LinAlg::Matrix<2, 1> S;
      S.put_scalar(0.0);
      S(1, 0) += (-1 / system.density_rho) *
                 (system.viscous_resistance_K_R * system.density_rho * velocity_u / area_A +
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
        H(1, 0) = 0.5 * beta_element / (system.density_rho * std::sqrt(boundary_A));
        H(1, 1) = boundary_u;

        // Define the test functions according to Petrov Galerkin Psi = N + delta * H^T *
        // dNdxi * dxidx

        // sound speed at boundary node
        const double sound_speed_c_boundary =
            std::sqrt(0.5 * beta_element * (std::sqrt(boundary_A) / system.density_rho));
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
        double c_l = std::sqrt(beta_element * std::sqrt(A_l) / (2 * system.density_rho));

        // Outgoing characteristic at x = lambda * dt with viscous correction
        const double characteristic_W_outgoing =
            u_l + normal_in_out[boundary_local_index] * 4 * c_l +
            dt * (-system.viscous_resistance_K_R * boundary_u / boundary_A);
        // characteristics in reference state
        double c_0 =
            std::sqrt(beta_element * std::sqrt(reference_area_element) / (2 * system.density_rho));

        // if junction, update outgoing characteristics
        if (is_junction[boundary_local_index])
        {
          // update characteristics for later junction computation
          if (int global_id = element.node_ids()[boundary_local_index];
              system.owned_characteristics_at_junction->get_map().lid(global_id) >= 0)
          {
            system.owned_characteristics_at_junction->replace_local_value(
                system.owned_characteristics_at_junction->get_map().lid(global_id),
                characteristic_W_outgoing);
          }
        }

        //-------------------------------------------------------------------------------
        // when outer boundary: collect data for prescribed boundary condition or outlet model
        //-------------------------------------------------------------------------------
        else
        {
          FOUR_C_ASSERT(
              (boundary_u + sound_speed_c_boundary) * dt / L < 1, "CFL condition violated.");

          // applied by the owner of the node after the evaluation of all elements
          if (const int global_node_id = element.node_ids()[boundary_local_index];
              system.normals->get_map().lid(global_node_id) != -1)
          {
            system.boundary_node_states.push_back({.node_id = global_node_id,
                .dof_id_A = la[0].lm_[boundary_A_index],
                .dof_id_u = la[0].lm_[boundary_A_index + 1],
                .data = {.time_np = time_n + dt,
                    .dt = dt,
                    .density_rho = system.density_rho,
                    .boundary_A = boundary_A,
                    .boundary_u = boundary_u,
                    .reference_area_element = reference_area_element,
                    .beta_element = beta_element,
                    .boundary_Pext = boundary_Pext,
                    .characteristic_W_outgoing = characteristic_W_outgoing,
                    .c_0 = c_0,
                    .normal = normal_in_out[boundary_local_index]}});
          }
        }  // boundary
      }  // boundary || junction
    }  // loop over nodes in element
  }
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE
