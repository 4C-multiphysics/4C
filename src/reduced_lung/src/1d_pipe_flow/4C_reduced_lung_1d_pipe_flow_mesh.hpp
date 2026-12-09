// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_MESH_HPP
#define FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_MESH_HPP

#include "4C_config.hpp"

#include "4C_linalg_vector.hpp"
#include "4C_reduced_lung_1d_pipe_flow_input.hpp"
#include "4C_reduced_lung_mesh.hpp"

#include <mpi.h>

#include <filesystem>
#include <memory>
#include <unordered_map>

FOUR_C_NAMESPACE_OPEN

namespace Core::FE
{
  class Discretization;
}  // namespace Core::FE

namespace Core::Rebalance
{
  struct RebalanceParameters;
}  // namespace Core::Rebalance

namespace ReducedLung::PipeFlow1D
{
  /**
   * Build the discretization of the vessel network from the VTU mesh @p mesh_file. The pipe cells
   * form the discretization; the mesh data the input refers to and the cell blocks and constrained
   * nodes of the mesh are kept in @p mesh_info.
   */
  std::shared_ptr<Core::FE::Discretization> build_discretization_from_vtu(MPI_Comm comm,
      const std::filesystem::path& mesh_file,
      const Core::Rebalance::RebalanceParameters& rebalance_parameters,
      ReducedLung::LungMesh& mesh_info);

  /**
   * An adjacent pipe element of every column node, by global node id.
   */
  std::unordered_map<int, int> create_adjacent_pipe_element_of_node(
      const Core::FE::Discretization& discretization);

  /**
   * Fills vectors created from nodal maps with data from input file.
   *
   * Input values are listed in @param parameters (`vessels`) and accessed to fill
   * the passed vectors.
   * The following vectors are filled with properties for each node, using the elementwise input
   * fields through @param adjacent_pipe_element_of_node:
   * @param reference_area @param thickness @param Young @param beta @param radius
   * e.g. X = [X_0 X_1 ...]^T The solution
   * vector is set to the initial state with the two DOF/ node:
   *    @param solution = [A_0 u_0 A_1 u_1 ...]^T
   *  The @param discretization is required, as writing to the vectors is
   * performed across MPI ranks.
   */
  void fill_parameters(const Parameters& parameters,
      const std::unordered_map<int, int>& adjacent_pipe_element_of_node,
      Core::LinAlg::Vector<double>& solution, Core::LinAlg::Vector<double>& reference_area,
      Core::LinAlg::Vector<double>& thickness, Core::LinAlg::Vector<double>& Young,
      Core::LinAlg::Vector<double>& beta, Core::LinAlg::Vector<double>& radius,
      const Core::FE::Discretization& discretization);
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE

#endif
