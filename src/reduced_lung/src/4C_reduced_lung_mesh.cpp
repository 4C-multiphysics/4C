// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_mesh.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_fem_discretization_builder.hpp"
#include "4C_fem_general_cell_type_traits.hpp"
#include "4C_io_vtu_reader.hpp"
#include "4C_rebalance.hpp"
#include "4C_utils_exceptions.hpp"

#include <algorithm>
#include <ranges>
#include <set>
#include <string>
#include <unordered_map>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  void build_discretization_from_nodes_and_elements(Core::FE::Discretization& discretization,
      std::span<const std::array<double, 3>> node_coordinates,
      std::span<const std::array<int, 2>> element_nodes,
      const Core::Rebalance::RebalanceParameters& rebalance_parameters, const int num_dof_per_node)
  {
    Core::FE::DiscretizationBuilder<3> builder(discretization.get_comm());

    const int num_nodes = static_cast<int>(node_coordinates.size());
    for (int node_id = 0; node_id < num_nodes; ++node_id)
    {
      builder.add_node(node_coordinates[node_id], node_id, nullptr);
    }

    const int num_elements = static_cast<int>(element_nodes.size());
    for (int element_id = 0; element_id < num_elements; ++element_id)
    {
      const auto& node_ids = element_nodes[element_id];
      if (node_ids[0] < 0 || node_ids[0] >= num_nodes || node_ids[1] < 0 ||
          node_ids[1] >= num_nodes)
      {
        FOUR_C_THROW("Element {} references node ids outside [0, {}].", element_id, num_nodes - 1);
      }
      if (node_ids[0] == node_ids[1])
      {
        FOUR_C_THROW("Element {} uses identical in/out node ids.", element_id);
      }

      builder.add_element(Core::FE::CellType::line2, node_ids, element_id,
          Core::FE::DiscretizationBuilder<3>::DofInfo{
              .num_dof_per_node = num_dof_per_node,
              .num_dof_per_element = 0,
          });
    }

    builder.build(discretization, rebalance_parameters);
  }

  LungMesh build_discretization_from_mesh(Core::FE::Discretization& discretization,
      const std::filesystem::path& mesh_file,
      const Core::Rebalance::RebalanceParameters& rebalance_parameters, const int num_dof_per_node)
  {
    LungMesh lung_mesh;
    std::vector<std::array<double, 3>> node_coordinates;
    std::vector<std::array<int, 2>> element_nodes;

    const MPI_Comm comm = discretization.get_comm();
    if (Core::Communication::my_mpi_rank(comm) == 0)
    {
      lung_mesh.mesh = Core::IO::MeshInput::Mesh<3>(Core::IO::VTU::read_vtu_file(mesh_file));

      // read_vtu_file() already asserts that the mesh has points and non-empty cell blocks.
      for (const auto& coordinate : lung_mesh.mesh.points()) node_coordinates.push_back(coordinate);

      // Element ids are handed out consecutively across all cell blocks in mesh.cell_blocks()
      // order. This matches the numbering that Core::IO::MeshInput::read_value_from_cell_data()
      // uses, so that cell data of the mesh can be indexed by the global element id.
      for (const auto& cell_block : lung_mesh.mesh.cell_blocks())
      {
        if (cell_block.cell_type() != Core::FE::CellType::line2)
        {
          FOUR_C_THROW(
              "The reduced lung tree only supports line2 cells, but cell block {} of mesh file "
              "'{}' has cell type '{}'.",
              cell_block.label(), mesh_file.string(),
              Core::FE::cell_type_to_string(cell_block.cell_type()));
        }

        // group_id is already unique among accepted cell blocks with cell_type==line2.
        lung_mesh.blocks.ids.push_back(static_cast<int>(cell_block.group_id()));
        lung_mesh.blocks.sizes.push_back(static_cast<int>(cell_block.size()));

        for (const auto& cell : cell_block.cells())
        {
          element_nodes.push_back({cell[0], cell[1]});
        }
      }

      if (!lung_mesh.mesh.has_point_data("bc_id"))
      {
        FOUR_C_THROW(
            "The mesh file '{}' does not contain the point data array 'bc_id'. It assigns every "
            "node the id of the boundary condition it carries, or 0 if it carries none.",
            mesh_file.string());
      }

      std::unordered_map<int, int> bc_id_of_node;
      Core::IO::MeshInput::read_value_from_point_data(lung_mesh.mesh, "bc_id", bc_id_of_node);
      for (const auto& [node_id, bc_id] : bc_id_of_node)
      {
        if (bc_id == 0) continue;
        if (bc_id < 0)
        {
          FOUR_C_THROW(
              "Node {} of mesh file '{}' has the negative boundary condition id {}. Ids must be "
              "positive, 0 means that the node carries no boundary condition.",
              node_id, mesh_file.string(), bc_id);
        }
        lung_mesh.bc_nodes[bc_id].push_back(node_id);
      }
      for (auto& nodes : lung_mesh.bc_nodes | std::views::values) std::ranges::sort(nodes);
    }

    Core::Communication::broadcast(lung_mesh.blocks.ids, 0, comm);
    Core::Communication::broadcast(lung_mesh.blocks.sizes, 0, comm);
    Core::Communication::broadcast(lung_mesh.bc_nodes, 0, comm);

    build_discretization_from_nodes_and_elements(
        discretization, node_coordinates, element_nodes, rebalance_parameters, num_dof_per_node);

    return lung_mesh;
  }

  namespace
  {
    /**
     * Check that @p array_name can be read as cell data from @p mesh, and throw an error naming
     * the actual problem otherwise. Without this, a `from_mesh` reference to something that is not
     * cell data would fail deep inside read_value_from_cell_data() with a message that does not
     * mention the reduced lung's cells-only restriction at all.
     */
    void assert_readable_as_cell_data(
        const Core::IO::MeshInput::Mesh<3>& mesh, const std::string& array_name)
    {
      std::set<std::string> available_cell_data;
      bool in_all_blocks = true;
      for (const auto& cell_block : mesh.cell_blocks())
      {
        for (const auto& name : cell_block.cell_data() | std::views::keys)
        {
          available_cell_data.insert(name);
        }
        if (!cell_block.cell_data().contains(array_name)) in_all_blocks = false;
      }
      if (in_all_blocks) return;

      if (mesh.has_point_data(array_name))
      {
        FOUR_C_THROW(
            "The input field '{}' is given as `from_mesh`, but '{}' is point data of the lung "
            "mesh. The reduced lung reads input fields from cell data only.",
            array_name, array_name);
      }

      std::string available;
      for (const auto& name : available_cell_data)
      {
        if (!available.empty()) available += ", ";
        available += name;
      }
      if (available.empty()) available = "none";

      FOUR_C_THROW(
          "The input field '{}' is given as `from_mesh`, but the lung mesh does not have a cell "
          "data array '{}' in all of its cell blocks. Available cell data: {}.",
          array_name, array_name, available);
    }
  }  // namespace

  void resolve_mesh_data_fields(
      Core::FE::Discretization& discretization, const Core::IO::MeshInput::Mesh<3>& mesh)
  {
    auto& registry = Core::IO::global_mesh_data_input_field_registry();

    // The reduced lung only ever reads cell data.
    constexpr auto basis = Core::IO::FieldDataBasis::cells;

    // Only rank 0 holds the mesh, so it is the only one that can check the requested arrays.
    const bool have_mesh = Core::Communication::my_mpi_rank(discretization.get_comm()) == 0;

    for (auto& [array_name, field_data] : registry.fields)
    {
      if (field_data.init_functions.empty()) continue;
      if (have_mesh) assert_readable_as_cell_data(mesh, array_name);

      for (const auto& init : field_data.init_functions | std::views::values)
      {
        init(discretization, mesh, basis, array_name);
      }
    }

    discretization.callbacks().post_assign_dofs.add(
        [&registry](const Core::FE::Discretization& dis)
        {
          const auto& target_map = *dis.element_col_map();
          for (auto& field_data : registry.fields | std::views::values)
          {
            for (const auto& redistribute : field_data.redistribute_functions | std::views::values)
            {
              redistribute(target_map);
            }
          }
        });
  }

  std::vector<ReducedLungParameters::LungTree::ElementType> create_element_types(
      const LungMeshBlocks& blocks, const ReducedLungParameters::LungTree& lung_tree)
  {
    using ElementType = ReducedLungParameters::LungTree::ElementType;

    std::map<int, ElementType> type_of_block;
    const auto claim_blocks = [&](const std::vector<int>& block_ids, ElementType element_type)
    {
      for (const int block_id : block_ids)
      {
        const auto [it, inserted] = type_of_block.emplace(block_id, element_type);
        if (!inserted)
        {
          if (it->second == element_type)
          {
            FOUR_C_THROW(
                "Cell block {} is listed more than once in the same `element_blocks`.", block_id);
          }
          FOUR_C_THROW("Cell block {} is claimed by more than one element type.", block_id);
        }
        if (std::ranges::find(blocks.ids, block_id) == blocks.ids.end())
        {
          FOUR_C_THROW("Cell block {} does not exist in the mesh.", block_id);
        }
      }
    };
    claim_blocks(lung_tree.airways.element_blocks, ElementType::Airway);
    claim_blocks(lung_tree.terminal_units.element_blocks, ElementType::TerminalUnit);

    std::vector<ElementType> element_types;
    for (std::size_t i = 0; i < blocks.ids.size(); ++i)
    {
      const auto it = type_of_block.find(blocks.ids[i]);
      if (it == type_of_block.end())
      {
        FOUR_C_THROW(
            "Cell block {} of the mesh is not claimed by any element type. Add it to the "
            "`element_blocks` of either `airways` or `terminal_units`.",
            blocks.ids[i]);
      }
      element_types.insert(element_types.end(), blocks.sizes[i], it->second);
    }

    return element_types;
  }
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE
