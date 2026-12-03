// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_junctions.hpp"

#include "4C_fem_discretization.hpp"
#include "4C_fem_general_element.hpp"
#include "4C_linalg_map.hpp"
#include "4C_linalg_vector.hpp"
#include "4C_reduced_lung_linearization.hpp"
#include "4C_utils_exceptions.hpp"

#include <array>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  namespace Junctions
  {
    void ConnectionData::clear()
    {
      first_global_equation_id.clear();
      first_local_equation_id.clear();
      global_parent_element_id.clear();
      global_child_element_id.clear();
      global_dof_ids.clear();
      local_dof_ids.clear();
    }

    void ConnectionData::add_connection(
        int global_parent_id, int global_child_id, const std::array<int, 4>& dof_ids)
    {
      first_global_equation_id.push_back(-1);
      first_local_equation_id.push_back(-1);
      global_parent_element_id.push_back(global_parent_id);
      global_child_element_id.push_back(global_child_id);
      global_dof_ids.push_back(dof_ids);
      local_dof_ids.push_back({-1, -1, -1, -1});
    }

    void BifurcationData::clear()
    {
      first_global_equation_id.clear();
      first_local_equation_id.clear();
      global_parent_element_id.clear();
      global_child_1_element_id.clear();
      global_child_2_element_id.clear();
      global_dof_ids.clear();
      local_dof_ids.clear();
    }

    void BifurcationData::add_bifurcation(int global_parent_id, int global_child_1_id,
        int global_child_2_id, const std::array<int, 6>& dof_ids)
    {
      first_global_equation_id.push_back(-1);
      first_local_equation_id.push_back(-1);
      global_parent_element_id.push_back(global_parent_id);
      global_child_1_element_id.push_back(global_child_1_id);
      global_child_2_element_id.push_back(global_child_2_id);
      global_dof_ids.push_back(dof_ids);
      local_dof_ids.push_back({-1, -1, -1, -1, -1, -1});
    }

    void create_junctions(const Core::FE::Discretization& discretization,
        const std::map<int, std::vector<AdjacentElement>>& adjacent_elements,
        ConnectionData& connections, BifurcationData& bifurcations)
    {
      connections.clear();
      bifurcations.clear();

      for (auto ele : discretization.my_row_element_range())
      {
        const int parent_id = ele.global_id();
        const int node_out = ele.nodes()[1].global_id();
        const auto node_out_it = adjacent_elements.find(node_out);
        FOUR_C_ASSERT_ALWAYS(node_out_it != adjacent_elements.end(),
            "Node {} missing from element adjacency map.", node_out);

        const AdjacentElement* parent = nullptr;
        std::vector<const AdjacentElement*> children;
        for (const auto& element : node_out_it->second)
        {
          if (element.element_id == parent_id)
            parent = &element;
          else
            children.push_back(&element);
        }
        FOUR_C_ASSERT_ALWAYS(parent != nullptr,
            "Element {} is missing from the adjacency of its outlet node {}.", parent_id, node_out);
        if (children.size() > 2) FOUR_C_THROW("Too many elements at junction.");
        for (const auto* child : children)
        {
          FOUR_C_ASSERT_ALWAYS(child->starts_here,
              "Elements {} and {} both end at node {}. Every element must point away from the "
              "root, i.e. its first node must be the outlet node of its parent.",
              parent_id, child->element_id, node_out);
        }

        const ElementDofs& dofs = parent->dofs;
        if (children.size() == 1)
        {
          const ElementDofs& child = children[0]->dofs;
          connections.add_connection(parent_id, children[0]->element_id,
              {dofs.p_out(), child.p_in(), dofs.q_out(), child.q_in()});
        }
        else if (children.size() == 2)
        {
          const ElementDofs& child_1 = children[0]->dofs;
          const ElementDofs& child_2 = children[1]->dofs;
          bifurcations.add_bifurcation(parent_id, children[0]->element_id, children[1]->element_id,
              {dofs.p_out(), child_1.p_in(), child_2.p_in(), dofs.q_out(), child_1.q_in(),
                  child_2.q_in()});
        }
      }
    }

    void append_global_dof_ids(const ConnectionData& connections,
        const BifurcationData& bifurcations, std::vector<int>& dof_ids)
    {
      for (const auto& ids : connections.global_dof_ids)
      {
        dof_ids.insert(dof_ids.end(), ids.begin(), ids.end());
      }
      for (const auto& ids : bifurcations.global_dof_ids)
      {
        dof_ids.insert(dof_ids.end(), ids.begin(), ids.end());
      }
    }

    void assign_local_equation_ids(
        ConnectionData& connections, BifurcationData& bifurcations, int& n_local_equations)
    {
      for (size_t i = 0; i < connections.size(); ++i)
      {
        // Every connection adds 1 momentum and 1 mass balance equation.
        connections.first_local_equation_id[i] = n_local_equations;
        n_local_equations += 2;
      }
      for (size_t i = 0; i < bifurcations.size(); ++i)
      {
        // Every bifurcation adds 2 momentum balance equations and 1 mass balance equation.
        bifurcations.first_local_equation_id[i] = n_local_equations;
        n_local_equations += 3;
      }
    }

    void assign_global_equation_ids(ConnectionData& connections, BifurcationData& bifurcations,
        const Core::LinAlg::Map& row_map)
    {
      for (size_t i = 0; i < connections.size(); ++i)
      {
        connections.first_global_equation_id[i] =
            row_map.gid(connections.first_local_equation_id[i]);
      }
      for (size_t i = 0; i < bifurcations.size(); ++i)
      {
        bifurcations.first_global_equation_id[i] =
            row_map.gid(bifurcations.first_local_equation_id[i]);
      }
    }

    void assign_local_dof_ids(ConnectionData& connections, BifurcationData& bifurcations,
        const Core::LinAlg::Map& locally_relevant_dof_map)
    {
      for (size_t i = 0; i < connections.size(); ++i)
      {
        for (size_t j = 0; j < connections.global_dof_ids[i].size(); ++j)
        {
          connections.local_dof_ids[i][j] =
              locally_relevant_dof_map.lid(connections.global_dof_ids[i][j]);
        }
      }
      for (size_t i = 0; i < bifurcations.size(); ++i)
      {
        for (size_t j = 0; j < bifurcations.global_dof_ids[i].size(); ++j)
        {
          bifurcations.local_dof_ids[i][j] =
              locally_relevant_dof_map.lid(bifurcations.global_dof_ids[i][j]);
        }
      }
    }

    void evaluate_residual(const ConnectionData& connections, const BifurcationData& bifurcations,
        Core::LinAlg::Vector<double>& rhs,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs)
    {
      auto residual_values = rhs.local_values_as_span();
      const auto dof_values = locally_relevant_dofs.local_values_as_span();
      for (size_t i = 0; i < connections.size(); ++i)
      {
        const auto& local_dof_ids = connections.local_dof_ids[i];
        const int first_row = connections.first_local_equation_id[i];
        const double pressure_res = dof_values[local_dof_ids[ConnectionData::p_out_parent]] -
                                    dof_values[local_dof_ids[ConnectionData::p_in_child]];
        residual_values[static_cast<std::size_t>(first_row)] = pressure_res;

        const double flow_res = dof_values[local_dof_ids[ConnectionData::q_out_parent]] -
                                dof_values[local_dof_ids[ConnectionData::q_in_child]];
        residual_values[static_cast<std::size_t>(first_row + 1)] = flow_res;
      }

      for (size_t i = 0; i < bifurcations.size(); ++i)
      {
        const auto& local_dof_ids = bifurcations.local_dof_ids[i];
        const int first_row = bifurcations.first_local_equation_id[i];
        const double child_1_pressure_res =
            dof_values[local_dof_ids[BifurcationData::p_out_parent]] -
            dof_values[local_dof_ids[BifurcationData::p_in_child_1]];
        residual_values[static_cast<std::size_t>(first_row)] = child_1_pressure_res;

        const double child_2_pressure_res =
            dof_values[local_dof_ids[BifurcationData::p_out_parent]] -
            dof_values[local_dof_ids[BifurcationData::p_in_child_2]];
        residual_values[static_cast<std::size_t>(first_row + 1)] = child_2_pressure_res;

        const double flow_res = dof_values[local_dof_ids[BifurcationData::q_out_parent]] -
                                dof_values[local_dof_ids[BifurcationData::q_in_child_1]] -
                                dof_values[local_dof_ids[BifurcationData::q_in_child_2]];
        residual_values[static_cast<std::size_t>(first_row + 2)] = flow_res;
      }
    }

    void initialize_linearization(const ConnectionData& connections,
        const BifurcationData& bifurcations, LinearizationTarget& target)
    {
      // The junction equations are linear, so their linearization is constant.
      for (size_t i = 0; i < connections.size(); ++i)
      {
        const auto& local_dof_ids = connections.local_dof_ids[i];
        const int pressure_row = connections.first_local_equation_id[i];
        const int flow_row = pressure_row + 1;

        target.set_value(pressure_row, local_dof_ids[ConnectionData::p_out_parent], 1.0);
        target.set_value(pressure_row, local_dof_ids[ConnectionData::p_in_child], -1.0);
        target.set_value(flow_row, local_dof_ids[ConnectionData::q_out_parent], 1.0);
        target.set_value(flow_row, local_dof_ids[ConnectionData::q_in_child], -1.0);
      }

      for (size_t i = 0; i < bifurcations.size(); ++i)
      {
        const auto& local_dof_ids = bifurcations.local_dof_ids[i];
        const int child_1_pressure_row = bifurcations.first_local_equation_id[i];
        const int child_2_pressure_row = child_1_pressure_row + 1;
        const int flow_row = child_1_pressure_row + 2;

        target.set_value(child_1_pressure_row, local_dof_ids[BifurcationData::p_out_parent], 1.0);
        target.set_value(child_1_pressure_row, local_dof_ids[BifurcationData::p_in_child_1], -1.0);
        target.set_value(child_2_pressure_row, local_dof_ids[BifurcationData::p_out_parent], 1.0);
        target.set_value(child_2_pressure_row, local_dof_ids[BifurcationData::p_in_child_2], -1.0);
        target.set_value(flow_row, local_dof_ids[BifurcationData::q_out_parent], 1.0);
        target.set_value(flow_row, local_dof_ids[BifurcationData::q_in_child_1], -1.0);
        target.set_value(flow_row, local_dof_ids[BifurcationData::q_in_child_2], -1.0);
      }
    }
  }  // namespace Junctions
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE
