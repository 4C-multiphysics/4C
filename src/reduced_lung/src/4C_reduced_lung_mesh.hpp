// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_MESH_HPP
#define FOUR_C_REDUCED_LUNG_MESH_HPP

#include "4C_config.hpp"

#include "4C_io_mesh.hpp"
#include "4C_reduced_lung_input.hpp"

#include <array>
#include <filesystem>
#include <map>
#include <span>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace Core::FE
{
  class Discretization;
}

namespace Core::Rebalance
{
  struct RebalanceParameters;
}

namespace ReducedLung
{
  /*!
   * @brief The cell blocks of the lung mesh.
   *
   * Element ids are handed out consecutively across the cell blocks in mesh.cell_blocks() order,
   * so every block covers a contiguous range of global element ids. This information is small and
   * replicated on all ranks, unlike the mesh itself.
   */
  struct LungMeshBlocks
  {
    //! Ids of the cell blocks, in mesh.cell_blocks() iteration order.
    std::vector<int> ids;
    //! Number of elements in each cell block.
    std::vector<int> sizes;
  };

  /*!
   * @brief The mesh the reduced lung tree was built from.
   */
  struct LungMesh
  {
    //! The mesh that was read. Only rank 0 holds actual data. It is the source of all input
    //! fields that are given as `from_mesh` and can be released once resolve_mesh_data_fields()
    //! has run, since the fields copy out the data they need.
    Core::IO::MeshInput::Mesh<3> mesh;
    //! The cell blocks of the mesh, replicated on all ranks.
    LungMeshBlocks blocks;
    //! The constrained nodes of the mesh, grouped by the boundary condition id they carry and
    //! sorted within each group. Taken from the `bc_id` point data of the mesh, where the id 0
    //! means "unconstrained" and is therefore not part of this map. Replicated on all ranks.
    std::map<int, std::vector<int>> bc_nodes;
  };

  /*!
   * @brief Build a minimal discretization from nodes and line2 connectivity.
   *
   * Creates line2 elements with a lightweight geometry-only element type. Nodes and elements are
   * numbered consecutively in the order in which they are passed, and the connectivity of an
   * element is interpreted as [node_in, node_out], i.e. it is oriented along the flow direction.
   *
   * @param discretization Target 4C discretization to populate.
   * @param node_coordinates Nodal coordinates, indexed by 0-based node id.
   * @param element_nodes Element connectivity as [node_in, node_out] with 0-based node ids,
   *   indexed by 0-based element id.
   * @param rebalance_parameters Parameters for mesh rebalancing/partitioning.
   * @param num_dof_per_node Number of dofs the discretization assigns to every node.
   */
  void build_discretization_from_nodes_and_elements(Core::FE::Discretization& discretization,
      std::span<const std::array<double, 3>> node_coordinates,
      std::span<const std::array<int, 2>> element_nodes,
      const Core::Rebalance::RebalanceParameters& rebalance_parameters, int num_dof_per_node = 1);

  /*!
   * @brief Build a minimal discretization from a VTU mesh file.
   *
   * Reads the mesh on rank 0 and creates line2 elements with a lightweight geometry-only element
   * type, registering node coordinates/element connectivity for distribution, rebalancing, and
   * output. Nodes and elements are numbered consecutively in the order in which they appear in
   * the mesh file, and the connectivity of a cell is interpreted as [node_in, node_out], i.e. the
   * cells must be oriented along the flow direction.
   *
   * @param discretization Target 4C discretization to populate.
   * @param mesh_file Path to the VTU mesh file.
   * @param rebalance_parameters Parameters for mesh rebalancing/partitioning.
   * @param num_dof_per_node Number of dofs the discretization assigns to every node.
   *
   * @return The mesh that was read together with its cell block layout.
   */
  LungMesh build_discretization_from_mesh(Core::FE::Discretization& discretization,
      const std::filesystem::path& mesh_file,
      const Core::Rebalance::RebalanceParameters& rebalance_parameters, int num_dof_per_node = 1);

  /*!
   * @brief Initialize all input fields that are given as `from_mesh` from the lung mesh.
   *
   * This mirrors what Global::read_fields() does for the `fields` section of the input file. The
   * reduced lung does not go through Global::Problem for its discretization, so it resolves the
   * references to mesh data against its own mesh instead.
   *
   * @note This must be called before the dofs of @p discretization are assigned, because the
   * redistribution of the fields is triggered by the post_assign_dofs callback.
   *
   * @param discretization The reduced lung discretization.
   * @param mesh The lung mesh. Only rank 0 holds actual data.
   */
  void resolve_mesh_data_fields(
      Core::FE::Discretization& discretization, const Core::IO::MeshInput::Mesh<3>& mesh);

  /*!
   * @brief Determine the type of every element in the tree from the cell block it belongs to.
   *
   * @throws If a cell block of the mesh is claimed by no or by more than one element type, or if
   *   an element type claims a cell block that does not exist in the mesh.
   *
   * @return The element type of every element, indexed by global element id.
   */
  std::vector<ReducedLungParameters::LungTree::ElementType> create_element_types(
      const LungMeshBlocks& blocks, const ReducedLungParameters::LungTree& lung_tree);

}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE

#endif
