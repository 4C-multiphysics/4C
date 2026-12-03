// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_dof_layout.hpp"

#include "4C_comm_exporter.hpp"
#include "4C_comm_mpi_utils.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_fem_general_element.hpp"
#include "4C_fem_general_node.hpp"
#include "4C_utils_exceptions.hpp"

#include <algorithm>
#include <numeric>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  std::map<int, ElementDofs> number_element_dofs(
      const Core::FE::Discretization& discretization, const std::map<int, int>& dof_counts)
  {
    const MPI_Comm comm = discretization.get_comm();
    const Core::LinAlg::Map& element_row_map = *discretization.element_row_map();

    // Number in the order of the global element ids: move the counts to a map that hands out
    // contiguous ranges of element ids, number them there, and move the result back.
    const Core::LinAlg::Map linear_map(discretization.num_global_elements(), 0, comm);

    std::map<int, int> counts = dof_counts;
    Core::Communication::Exporter(element_row_map, linear_map, comm).do_export(counts);

    const int my_total = std::accumulate(counts.begin(), counts.end(), 0,
        [](int sum, const auto& entry) { return sum + entry.second; });
    const std::vector<int> totals = Core::Communication::all_gather(my_total, comm);
    int first =
        std::accumulate(totals.begin(), totals.begin() + Core::Communication::my_mpi_rank(comm), 0);

    std::map<int, std::vector<int>> dofs;
    for (const auto& [element_id, count] : counts)
    {
      dofs[element_id] = {first, count};
      first += count;
    }
    Core::Communication::Exporter(linear_map, element_row_map, comm).do_export(dofs);

    std::map<int, ElementDofs> element_dofs;
    for (const auto& [element_id, dof] : dofs)
    {
      element_dofs[element_id] = ElementDofs{.first = dof[0], .count = dof[1]};
    }
    return element_dofs;
  }

  std::map<int, std::vector<AdjacentElement>> collect_adjacent_elements(
      const Core::FE::Discretization& discretization,
      const std::map<int, ElementDofs>& element_dofs)
  {
    const MPI_Comm comm = discretization.get_comm();

    // Every element at an owned node is a column element, so the owner of a node sees all of
    // them once the dofs of the column elements are known.
    std::map<int, std::vector<int>> column_element_dofs;
    for (const auto& [element_id, dofs] : element_dofs)
    {
      column_element_dofs[element_id] = {dofs.first, dofs.count};
    }
    Core::Communication::Exporter(
        *discretization.element_row_map(), *discretization.element_col_map(), comm)
        .do_export(column_element_dofs);

    // Flattened {element id, first dof, number of dofs, starts here} of every adjacent element.
    constexpr int n_values = 4;
    std::map<int, std::vector<int>> adjacency;
    for (const auto& node : discretization.my_row_node_range())
    {
      auto& values = adjacency[node.global_id()];
      for (const auto& element : node.adjacent_elements())
      {
        const auto& dofs = column_element_dofs.at(element.global_id());
        const bool starts_here = element.nodes()[0].global_id() == node.global_id();
        values.insert(values.end(), {element.global_id(), dofs[0], dofs[1], starts_here ? 1 : 0});
      }
    }
    Core::Communication::Exporter(
        *discretization.node_row_map(), *discretization.node_col_map(), comm)
        .do_export(adjacency);

    std::map<int, std::vector<AdjacentElement>> adjacent_elements;
    for (const auto& [node_id, values] : adjacency)
    {
      auto& elements = adjacent_elements[node_id];
      for (std::size_t k = 0; k < values.size(); k += n_values)
      {
        elements.push_back(AdjacentElement{.element_id = values[k],
            .dofs = ElementDofs{.first = values[k + 1], .count = values[k + 2]},
            .starts_here = values[k + 3] == 1});
      }
      std::ranges::sort(elements, {}, &AdjacentElement::element_id);
    }
    return adjacent_elements;
  }

  Core::LinAlg::Map create_row_map(MPI_Comm comm, const EquationCounts& counts)
  {
    const Core::LinAlg::Map state_equations(-1, counts.state, 0, comm);
    const Core::LinAlg::Map junction_equations(
        -1, counts.junction, state_equations.num_global_elements(), comm);
    const Core::LinAlg::Map boundary_equations(-1, counts.boundary,
        state_equations.num_global_elements() + junction_equations.num_global_elements(), comm);

    std::vector<int> row_ids;
    row_ids.reserve(counts.state + counts.junction + counts.boundary);
    for (const auto* map : {&state_equations, &junction_equations, &boundary_equations})
    {
      row_ids.insert(row_ids.end(), map->my_global_elements(),
          map->my_global_elements() + map->num_my_elements());
    }

    return Core::LinAlg::Map(-1, static_cast<int>(row_ids.size()), row_ids.data(), 0, comm);
  }

  Core::LinAlg::Map create_column_map(MPI_Comm comm, std::vector<int> dof_ids)
  {
    std::ranges::sort(dof_ids);
    const auto [first_duplicate, end] = std::ranges::unique(dof_ids);
    dof_ids.erase(first_duplicate, end);

    return Core::LinAlg::Map(-1, static_cast<int>(dof_ids.size()), dof_ids.data(), 0, comm);
  }
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE
