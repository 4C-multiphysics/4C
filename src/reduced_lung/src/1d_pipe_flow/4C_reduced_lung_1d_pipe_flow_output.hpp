// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_OUTPUT_HPP
#define FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_OUTPUT_HPP

#include "4C_config.hpp"

#include "4C_linalg_vector.hpp"

FOUR_C_NAMESPACE_OPEN

namespace Core::FE
{
  class Discretization;
}  // namespace Core::FE

namespace Core::IO
{
  class DiscretizationVisualizationWriterMesh;
}  // namespace Core::IO

namespace ReducedLung::PipeFlow1D
{
  /**
   * @brief Collect the runtime output of the 1D pipe flow in @p visualization_writer: the owner of
   * every element, the solution [A u], and the pressure p, flow Q, and radius r computed from it at
   * every row node.
   *
   * @param time Time of @p solution, used in error messages.
   */
  void collect_runtime_output_data(
      Core::IO::DiscretizationVisualizationWriterMesh& visualization_writer,
      const Core::FE::Discretization& discretization, const Core::LinAlg::Vector<double>& solution,
      const Core::LinAlg::Vector<double>& beta,
      const Core::LinAlg::Vector<double>& reference_area_0, double time);
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE

#endif
