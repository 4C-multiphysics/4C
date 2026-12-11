// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_JUNCTIONS_HPP
#define FOUR_C_REDUCED_LUNG_JUNCTIONS_HPP

#include "4C_config.hpp"

#include "4C_reduced_lung_dof_layout.hpp"

#include <array>
#include <map>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace Core::FE
{
  class Discretization;
}

namespace Core::LinAlg
{
  class Map;
  template <typename T>
  class Vector;
}  // namespace Core::LinAlg

namespace ReducedLung
{
  class LinearizationTarget;

  namespace Junctions
  {
    /**
     * @brief Shared data container for all connections of two elements.
     *
     * Stores identifiers and dof mappings for connection equations.
     */
    struct ConnectionData
    {
      /**
       * @brief Dof ordering for connection equations and structured coefficient assembly.
       */
      enum DofNumbering
      {
        p_out_parent = 0,  ///< Outlet pressure of the parent element.
        p_in_child = 1,    ///< Inlet pressure of the child element.
        q_out_parent = 2,  ///< Outlet flow of the parent element.
        q_in_child = 3     ///< Inlet flow of the child element.
      };

      //! First of the two equations (pressure, then flow) of each connection.
      std::vector<int> first_global_equation_id;
      std::vector<int> first_local_equation_id;
      std::vector<int> global_parent_element_id;
      std::vector<int> global_child_element_id;
      std::vector<std::array<int, 4>> global_dof_ids;  ///< Global dof ids in DofNumbering order.
      std::vector<std::array<int, 4>> local_dof_ids;   ///< Local dof ids in DofNumbering order.

      [[nodiscard]] size_t size() const { return global_parent_element_id.size(); }
      void clear();
      void add_connection(
          int global_parent_id, int global_child_id, const std::array<int, 4>& dof_ids);
    };

    /**
     * @brief Shared data container for all bifurcations with one parent element splitting into two
     * child elements.
     *
     * Stores identifiers and dof mappings for bifurcation equations.
     */
    struct BifurcationData
    {
      /**
       * @brief Dof ordering for bifurcation equations and structured coefficient assembly.
       */
      enum DofNumbering
      {
        p_out_parent = 0,  ///< Outlet pressure of the parent element.
        p_in_child_1 = 1,  ///< Inlet pressure of the first child element.
        p_in_child_2 = 2,  ///< Inlet pressure of the second child element.
        q_out_parent = 3,  ///< Outlet flow of the parent element.
        q_in_child_1 = 4,  ///< Inlet flow of the first child element.
        q_in_child_2 = 5   ///< Inlet flow of the second child element.
      };

      //! First of the three equations (pressure to child 1 and 2, then flow) of each bifurcation.
      std::vector<int> first_global_equation_id;
      std::vector<int> first_local_equation_id;
      std::vector<int> global_parent_element_id;
      std::vector<int> global_child_1_element_id;
      std::vector<int> global_child_2_element_id;
      std::vector<std::array<int, 6>> global_dof_ids;  ///< Global dof ids in DofNumbering order.
      std::vector<std::array<int, 6>> local_dof_ids;   ///< Local dof ids in DofNumbering order.

      [[nodiscard]] size_t size() const { return global_parent_element_id.size(); }
      void clear();
      void add_bifurcation(int global_parent_id, int global_child_1_id, int global_child_2_id,
          const std::array<int, 6>& dof_ids);
    };

    /*!
     * @brief Create the junction at the outlet node of every row element.
     *
     * Every element points away from the root: its first node is its inlet, its second node its
     * outlet. The element is the parent of the junction at its outlet, and the other elements at
     * that node are its children, sorted by global element id. A node with one other element is a
     * connection, with two a bifurcation.
     *
     * @param adjacent_elements The elements at every column node, see collect_adjacent_elements().
     */
    void create_junctions(const Core::FE::Discretization& discretization,
        const std::map<int, std::vector<AdjacentElement>>& adjacent_elements,
        ConnectionData& connections, BifurcationData& bifurcations);

    /**
     * @brief Append the global dof ids the junction equations depend on to @p dof_ids.
     */
    void append_global_dof_ids(const ConnectionData& connections,
        const BifurcationData& bifurcations, std::vector<int>& dof_ids);

    void assign_local_equation_ids(
        ConnectionData& connections, BifurcationData& bifurcations, int& n_local_equations);

    void assign_global_equation_ids(ConnectionData& connections, BifurcationData& bifurcations,
        const Core::LinAlg::Map& row_map);

    /**
     * @brief Assign local dof ids and cache named dof handles for junction assembly.
     */
    void assign_local_dof_ids(ConnectionData& connections, BifurcationData& bifurcations,
        const Core::LinAlg::Map& locally_relevant_dof_map);

    void evaluate_residual(const ConnectionData& connections, const BifurcationData& bifurcations,
        Core::LinAlg::Vector<double>& rhs,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs);

    /**
     * @brief Define the constant linearization of all junction equations in @p target.
     */
    void initialize_linearization(const ConnectionData& connections,
        const BifurcationData& bifurcations, LinearizationTarget& target);
  }  // namespace Junctions
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE

#endif
