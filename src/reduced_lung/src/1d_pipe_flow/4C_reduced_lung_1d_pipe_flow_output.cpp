// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_1d_pipe_flow_output.hpp"

#include "4C_fem_discretization.hpp"
#include "4C_fem_general_node.hpp"
#include "4C_io_discretization_visualization_writer_mesh.hpp"
#include "4C_utils_exceptions.hpp"

#include <cmath>
#include <numbers>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  void collect_runtime_output_data(
      Core::IO::DiscretizationVisualizationWriterMesh& visualization_writer,
      const Core::FE::Discretization& discretization, const Core::LinAlg::Vector<double>& solution,
      const Core::LinAlg::Vector<double>& beta,
      const Core::LinAlg::Vector<double>& reference_area_0, const double time)
  {
    Core::LinAlg::Vector<double> pressure_solution(*discretization.node_row_map());
    Core::LinAlg::Vector<double> flow_solution(*discretization.node_row_map());
    Core::LinAlg::Vector<double> radius_solution(*discretization.node_row_map());

    for (const auto& node : discretization.my_row_node_range())
    {
      int local_id = discretization.node_row_map()->lid(node.global_id());
      const int A_dof = discretization.dof(node.user_node(), 0);
      const int u_dof = discretization.dof(node.user_node(), 1);
      const int A_id = solution.get_map().lid(A_dof);
      const int u_id = solution.get_map().lid(u_dof);
      FOUR_C_ASSERT(solution.get_values()[A_id] > 0, "area in solution_np < 0 at node {}, time {}",
          node.global_id(), time);
      double pressure_p =
          beta.get_values()[local_id] * (std::sqrt(solution.get_values()[A_id]) -
                                            std::sqrt(reference_area_0.get_values()[local_id]));
      pressure_solution.replace_local_value(local_id, pressure_p);
      flow_solution.replace_local_value(
          local_id, solution.get_values()[A_id] * solution.get_values()[u_id]);
      radius_solution.replace_local_value(
          local_id, std::sqrt(solution.get_values()[A_id] / std::numbers::pi));
    }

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
  }
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE
