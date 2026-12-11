// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_DOF_LAYOUT_HPP
#define FOUR_C_REDUCED_LUNG_DOF_LAYOUT_HPP

#include "4C_config.hpp"

#include "4C_linalg_map.hpp"

#include <mpi.h>

#include <map>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace Core::FE
{
  class Discretization;
}

namespace ReducedLung
{
  /**
   * @brief The global dofs of one element.
   *
   * Every element has an inlet pressure, an outlet pressure, and an inflow, and if its outflow
   * differs from its inflow also an outflow. They are numbered consecutively from @p first in
   * this order. This is the only place that knows this order.
   */
  struct ElementDofs
  {
    int first = -1;
    int count = 0;

    [[nodiscard]] int p_in() const { return first; }
    [[nodiscard]] int p_out() const { return first + 1; }
    [[nodiscard]] int q_in() const { return first + 2; }
    //! The outflow, which is the inflow for elements with a single flow.
    [[nodiscard]] int q_out() const { return first + count - 1; }
  };

  /**
   * @brief Local ids of the dofs of one element in the locally relevant dof map, named as in
   * ElementDofs.
   */
  struct LocalElementDofs
  {
    int p_in;
    int p_out;
    int q_in;
    //! -1 for terminal units: their flow fills the alveolar volume, nothing flows out.
    int q_out;
  };

  /**
   * @brief One element at a node of the tree, as seen from that node.
   */
  struct AdjacentElement
  {
    int element_id = -1;
    ElementDofs dofs;
    //! Whether the node is the inlet of the element, i.e. the element starts there.
    bool starts_here = false;
  };

  /**
   * @brief Number the dofs of all elements consecutively in the order of the global element ids.
   *
   * @param dof_counts Number of dofs of every row element, by global element id.
   * @return The dofs of every row element, by global element id. Collective.
   */
  std::map<int, ElementDofs> number_element_dofs(
      const Core::FE::Discretization& discretization, const std::map<int, int>& dof_counts);

  /**
   * @brief The elements at every node of the row elements, sorted by global element id.
   *
   * Every rank only sees the nodes of its own elements, but at each of them all elements of the
   * tree, including those owned by other ranks. Collective.
   *
   * @param element_dofs The dofs of every row element, see number_element_dofs().
   * @return The adjacent elements of every column node, by global node id.
   */
  std::map<int, std::vector<AdjacentElement>> collect_adjacent_elements(
      const Core::FE::Discretization& discretization,
      const std::map<int, ElementDofs>& element_dofs);

  /**
   * @brief Number of local equations of each kind, in the order they are numbered locally.
   */
  struct EquationCounts
  {
    //! Equations of the airways and terminal units.
    int state = 0;
    //! Equations of the connections and bifurcations.
    int junction = 0;
    int boundary = 0;
  };

  /**
   * @brief The map of the owned equations. Globally, all state equations come first, then all
   * junction equations, then all boundary conditions; within each kind the ranks follow each
   * other.
   */
  Core::LinAlg::Map create_row_map(MPI_Comm comm, const EquationCounts& counts);

  /**
   * @brief The map of the dofs @p dof_ids the owned equations depend on, in ascending order.
   * Duplicates are allowed.
   */
  Core::LinAlg::Map create_column_map(MPI_Comm comm, std::vector<int> dof_ids);
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE

#endif
