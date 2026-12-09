// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_1d_pipe_flow_helpers.hpp"

#include "4C_fem_general_element.hpp"
#include "4C_fem_general_node.hpp"
#include "4C_utils_exceptions.hpp"
#include "4C_utils_local_newton.hpp"

#include <cmath>
#include <numbers>
#include <tuple>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  void fill_parameters(const Parameters& parameters,
      const std::unordered_map<int, int>& adjacent_pipe_element_of_node,
      Core::LinAlg::Vector<double>& solution, Core::LinAlg::Vector<double>& reference_area,
      Core::LinAlg::Vector<double>& thickness, Core::LinAlg::Vector<double>& Young,
      Core::LinAlg::Vector<double>& beta, Core::LinAlg::Vector<double>& radius,
      const Core::FE::Discretization& discretization)
  {
    const auto& pipe = parameters.vessels;
    const double poisson_ratio_nu = pipe.wall_poisson_ratio;

    // elemental vectors
    for (const auto& node : discretization.my_row_node_range())
    {
      const int node_gid = node.global_id();
      const auto element_it = adjacent_pipe_element_of_node.find(node_gid);
      FOUR_C_ASSERT(element_it != adjacent_pipe_element_of_node.end(),
          "Node {} has no adjacent pipe element.", node_gid);
      const int pipe_element_id = element_it->second;

      const double Young_value = pipe.young_modulus.at(pipe_element_id);
      const double r0_value = pipe.radius.at(pipe_element_id);
      const double A0_value = std::numbers::pi * r0_value * r0_value;
      const double th_value = pipe.wall_thickness.at(pipe_element_id);
      const double beta_value = (std::sqrt(std::numbers::pi) * th_value * Young_value) /
                                ((1 - std::pow(poisson_ratio_nu, 2)) * A0_value);

      Young.replace_global_value(node_gid, Young_value);
      reference_area.replace_global_value(node_gid, A0_value);
      radius.replace_global_value(node_gid, r0_value);
      thickness.replace_global_value(node_gid, th_value);
      beta.replace_global_value(node_gid, beta_value);

      // initial state
      const int A_dof = discretization.dof(node.user_node(), 0);
      const int u_dof = discretization.dof(node.user_node(), 1);
      solution.replace_global_value(A_dof, A0_value);
      solution.replace_global_value(u_dof, 0.0);
    }
  }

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
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE
