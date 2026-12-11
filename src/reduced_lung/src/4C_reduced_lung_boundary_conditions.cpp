// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_boundary_conditions.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_fem_general_element.hpp"
#include "4C_fem_general_node.hpp"
#include "4C_linalg_map.hpp"
#include "4C_linalg_vector.hpp"
#include "4C_reduced_lung_linearization.hpp"
#include "4C_reduced_lung_terminal_unit.hpp"
#include "4C_utils_exceptions.hpp"
#include "4C_utils_function_manager.hpp"
#include "4C_utils_function_of_time.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <ranges>
#include <set>
#include <utility>
#include <variant>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  namespace BoundaryConditions
  {
    namespace
    {
      using InputFromFunction = ReducedLungParameters::BoundaryConditions::FromFunctionDefinition;

      /**
       * Human-readable name of a constrained variable, for error messages.
       */
      [[nodiscard]] const char* constrained_variable_label(ConstrainedVariable variable)
      {
        switch (variable)
        {
          case ConstrainedVariable::Pressure:
            return "pressure";
          case ConstrainedVariable::Flow:
            return "flow";
        }
        return "unknown";
      }

      /**
       * Pleural pressure over the normalized terminal unit volume
       * xi = (V - residual_volume) / (total_lung_capacity - residual_volume), with the
       * pressure_offset looked up for @p global_element_id, which allows it to vary spatially.
       */
      [[nodiscard]] double evaluate_volume_dependent_pleural_pressure(
          const VolumeDependentPleuralPressure& pleural_pressure, double total_terminal_unit_volume,
          int global_element_id)
      {
        const auto& curve = pleural_pressure.normalized_linear_exponential;
        const double xi = (total_terminal_unit_volume - pleural_pressure.residual_volume) /
                          (pleural_pressure.total_lung_capacity - pleural_pressure.residual_volume);
        const double pressure_offset =
            curve.pressure_offset.at(global_element_id, "pressure_offset");
        return pressure_offset + curve.linear_coefficient * xi +
               curve.exponential_coefficient * (std::exp(curve.exponential_rate * xi) - 1.0);
      }

      /**
       * The value a boundary condition prescribes in the step of the last prepare_step() for the
       * entry attached to @p global_element_id. One overload per alternative of ValueModel.
       */
      [[nodiscard]] double prescribed_value(const TimeFunction& time_function,
          const BoundaryConditionContainer& boundary_conditions, int /*global_element_id*/)
      {
        FOUR_C_ASSERT(time_function.function != nullptr,
            "Implementation error: function {} of a boundary condition was not resolved.",
            time_function.function_id);
        return time_function.function->evaluate(boundary_conditions.time);
      }

      [[nodiscard]] double prescribed_value(const VolumeDependentPleuralPressure& pleural_pressure,
          const BoundaryConditionContainer& boundary_conditions, int global_element_id)
      {
        switch (pleural_pressure.coupling)
        {
          case VolumeDependentPleuralPressure::Coupling::Frozen:
            // The volume is the one of the last converged timestep, so the value stays constant
            // over the Newton solve.
            return evaluate_volume_dependent_pleural_pressure(pleural_pressure,
                boundary_conditions.total_terminal_unit_volume, global_element_id);
        }
        FOUR_C_THROW("Unknown coupling of volume-dependent pleural pressure.");
      }

      /**
       * Build the value a function-valued definition prescribes.
       */
      [[nodiscard]] ValueModel make_value_model(
          const InputFromFunction& definition, const Core::Utils::FunctionManager& function_manager)
      {
        return TimeFunction{.function_id = definition.function_id,
            .function = &function_manager.function_by_id<Core::Utils::FunctionOfTime>(
                definition.function_id)};
      }

      /**
       * Build the value a pleural pressure definition prescribes.
       */
      [[nodiscard]] ValueModel make_value_model(const VolumeDependentPleuralPressure& definition)
      {
        // Relates two parameters, so the input specs cannot check it.
        if (definition.total_lung_capacity <= definition.residual_volume)
        {
          FOUR_C_THROW(
              "The volume-dependent pleural pressure definition {} requires total_lung_capacity > "
              "residual_volume, got {} <= {}.",
              definition.id, definition.total_lung_capacity, definition.residual_volume);
        }

        return definition;
      }

      /**
       * The definitions of the input file and the `bc_id`s of the mesh must describe the same set
       * of boundary conditions: every id used by the mesh needs a definition, and every definition
       * needs at least one node. Definition ids must be unique across all condition types
       * combined; that they are positive is checked by the input specs.
       *
       * Runs before the definitions are resolved, so an input/mesh mismatch is reported first.
       */
      void check_definition_ids(const ReducedLungParameters::BoundaryConditions& bc_parameters,
          const std::map<int, std::vector<int>>& bc_nodes)
      {
        std::set<int> definition_ids;

        const auto check_id = [&](int id)
        {
          if (!definition_ids.insert(id).second)
          {
            FOUR_C_THROW("Boundary condition definition id {} is defined more than once.", id);
          }
          if (!bc_nodes.contains(id))
          {
            FOUR_C_THROW(
                "Boundary condition definition {} is not used by any node of the mesh. Assign "
                "it by setting 'bc_id' to {} on the respective nodes.",
                id, id);
          }
        };

        for (const auto& definition : bc_parameters.pressure) check_id(definition.id);
        for (const auto& definition : bc_parameters.flow) check_id(definition.id);
        for (const auto& definition : bc_parameters.volume_dependent_pleural_pressure)
          check_id(definition.id);

        for (const int bc_id : bc_nodes | std::views::keys)
        {
          if (!definition_ids.contains(bc_id))
          {
            FOUR_C_THROW(
                "The mesh assigns the boundary condition id {} to some of its nodes, but no "
                "definition with this id exists in the input file.",
                bc_id);
          }
        }
      }

      /**
       * Turn every definition of the input into an empty model, indexed by definition id. The
       * caller fills in the entries of the nodes it owns. Every rank resolves every definition,
       * so a broken one fails identically everywhere.
       */
      std::map<int, BoundaryConditionModel> resolve_boundary_condition_definitions(
          const ReducedLungParameters::BoundaryConditions& bc_parameters,
          const Core::Utils::FunctionManager& function_manager)
      {
        std::map<int, BoundaryConditionModel> definitions;

        const auto add_model = [&](int id, ConstrainedVariable variable, ValueModel value_model)
        {
          BoundaryConditionModel model;
          model.definition_id = id;
          model.constrained_variable = variable;
          model.value_model = std::move(value_model);
          definitions.emplace(id, std::move(model));
        };

        const auto add_from_function_definitions =
            [&](ConstrainedVariable variable, const std::vector<InputFromFunction>& list)
        {
          for (const auto& definition : list)
          {
            add_model(definition.id, variable, make_value_model(definition, function_manager));
          }
        };

        add_from_function_definitions(ConstrainedVariable::Pressure, bc_parameters.pressure);
        add_from_function_definitions(ConstrainedVariable::Flow, bc_parameters.flow);
        for (const auto& definition : bc_parameters.volume_dependent_pleural_pressure)
        {
          add_model(definition.id, ConstrainedVariable::Pressure, make_value_model(definition));
        }

        return definitions;
      }

      /**
       * Sum the volume of all terminal units across all ranks. Collective.
       */
      [[nodiscard]] double compute_total_terminal_unit_volume(
          const TerminalUnits::TerminalUnitContainer& terminal_units, MPI_Comm comm)
      {
        double local_volume = 0.0;
        for (const auto& model : terminal_units.models)
        {
          for (const double volume : model.data.volume_v)
          {
            local_volume += volume;
          }
        }
        return Core::Communication::sum_all(local_volume, comm);
      }
    }  // namespace

    void BoundaryConditionData::add_entry(
        int node_id_value, int element_id_value, int global_dof_id_value)
    {
      node_id.push_back(node_id_value);
      global_element_id.push_back(element_id_value);
      local_equation_id.push_back(-1);
      global_equation_id.push_back(-1);
      global_dof_id.push_back(global_dof_id_value);
      local_dof_id.push_back(-1);
    }

    void create_boundary_conditions(const Core::FE::Discretization& discretization,
        const ReducedLungParameters& parameters, const std::map<int, std::vector<int>>& bc_nodes,
        const std::map<int, std::vector<AdjacentElement>>& adjacent_elements,
        const Core::Utils::FunctionManager& function_manager,
        BoundaryConditionContainer& boundary_conditions)
    {
      boundary_conditions.models.clear();

      const auto& bc_parameters = parameters.boundary_conditions;
      check_definition_ids(bc_parameters, bc_nodes);
      const auto definitions =
          resolve_boundary_condition_definitions(bc_parameters, function_manager);

      // Derived from the input, not from the models: the reduction is collective, but a model
      // only exists on the rank owning its element.
      boundary_conditions.requires_total_terminal_unit_volume =
          !bc_parameters.volume_dependent_pleural_pressure.empty();

      boundary_conditions.pressure_definitions.clear();
      for (const auto& [id, definition] : definitions)
      {
        if (definition.constrained_variable == ConstrainedVariable::Pressure)
        {
          boundary_conditions.pressure_definitions.emplace(id, definition.value_model);
        }
      }

      // The definitions every constrained node carries. A node from the mesh carries exactly one.
      std::map<int, std::vector<int>> definitions_of_node;
      for (const auto& [bc_id, nodes] : bc_nodes)
      {
        for (const int node_id : nodes)
        {
          if (node_id < 0 || node_id >= discretization.num_global_nodes())
          {
            FOUR_C_THROW(
                "Node {} with boundary condition id {} is not part of the tree.", node_id, bc_id);
          }
          definitions_of_node[node_id].push_back(bc_id);
        }
      }

      struct Entry
      {
        int bc_id;
        int node_id;
        int element_id;
        int global_dof_id;
      };
      std::vector<Entry> entries;
      std::map<std::pair<int, ConstrainedVariable>, int> bc_per_node_and_variable;
      for (auto ele : discretization.my_row_element_range())
      {
        const auto nodes = ele.nodes();
        for (const bool is_inlet : {true, false})
        {
          const int node_id = nodes[is_inlet ? 0 : 1].global_id();
          const auto node_it = definitions_of_node.find(node_id);
          if (node_it == definitions_of_node.end()) continue;

          const auto& at_node = adjacent_elements.at(node_id);
          if (at_node.size() != 1u)
          {
            FOUR_C_THROW(
                "Node {} with boundary condition id {} must connect to exactly one element, but "
                "connects to {} elements.",
                node_id, node_it->second.front(), at_node.size());
          }
          const ElementDofs& dofs = at_node.front().dofs;

          for (const int bc_id : node_it->second)
          {
            const auto variable = definitions.at(bc_id).constrained_variable;

            // Unreachable for a `bc_nodes` built from the mesh; guards callers that assemble it
            // themselves.
            const auto [duplicate_it, inserted] =
                bc_per_node_and_variable.emplace(std::make_pair(node_id, variable), bc_id);
            if (!inserted)
            {
              FOUR_C_THROW(
                  "Multiple {} boundary conditions assigned to node {} (definitions {} and {}).",
                  constrained_variable_label(variable), node_id, duplicate_it->second, bc_id);
            }

            const int global_dof_id = variable == ConstrainedVariable::Pressure
                                          ? (is_inlet ? dofs.p_in() : dofs.p_out())
                                          : (is_inlet ? dofs.q_in() : dofs.q_out());
            entries.push_back({.bc_id = bc_id,
                .node_id = node_id,
                .element_id = ele.global_id(),
                .global_dof_id = global_dof_id});
          }
        }
      }

      // A constrained node that is part of the mesh but of no element gets no entry anywhere.
      int n_constrained = 0;
      for (const auto& nodes : bc_nodes | std::views::values)
      {
        n_constrained += static_cast<int>(nodes.size());
      }
      if (Core::Communication::sum_all(
              static_cast<int>(entries.size()), discretization.get_comm()) != n_constrained)
      {
        FOUR_C_THROW("Some nodes with a boundary condition id are not part of any element.");
      }

      std::ranges::sort(entries, {},
          [](const Entry& entry) { return std::make_pair(entry.bc_id, entry.node_id); });
      for (const auto& entry : entries)
      {
        if (boundary_conditions.models.empty() ||
            boundary_conditions.models.back().definition_id != entry.bc_id)
        {
          boundary_conditions.models.push_back(definitions.at(entry.bc_id));
        }
        boundary_conditions.models.back().data.add_entry(
            entry.node_id, entry.element_id, entry.global_dof_id);
      }
    }

    void append_global_dof_ids(
        const BoundaryConditionContainer& boundary_conditions, std::vector<int>& dof_ids)
    {
      for (const auto& model : boundary_conditions.models)
      {
        dof_ids.insert(
            dof_ids.end(), model.data.global_dof_id.begin(), model.data.global_dof_id.end());
      }
    }

    double prescribed_pressure(const BoundaryConditionContainer& boundary_conditions,
        int definition_id, int global_element_id)
    {
      const auto it = boundary_conditions.pressure_definitions.find(definition_id);
      FOUR_C_ASSERT_ALWAYS(it != boundary_conditions.pressure_definitions.end(),
          "Boundary condition definition {} is not a pressure or volume-dependent pleural "
          "pressure definition.",
          definition_id);
      return std::visit([&](const auto& value)
          { return prescribed_value(value, boundary_conditions, global_element_id); }, it->second);
    }

    int count_boundary_conditions(const BoundaryConditionContainer& boundary_conditions)
    {
      int count = 0;
      for (const auto& model : boundary_conditions.models)
      {
        count += static_cast<int>(model.data.size());
      }
      return count;
    }

    void assign_local_equation_ids(
        BoundaryConditionContainer& boundary_conditions, int& n_local_equations)
    {
      for (auto& model : boundary_conditions.models)
      {
        for (size_t i = 0; i < model.data.size(); ++i)
        {
          model.data.local_equation_id[i] = n_local_equations;
          n_local_equations++;
        }
      }
    }

    void assign_global_equation_ids(
        BoundaryConditionContainer& boundary_conditions, const Core::LinAlg::Map& row_map)
    {
      for (auto& model : boundary_conditions.models)
      {
        for (size_t i = 0; i < model.data.size(); ++i)
        {
          model.data.global_equation_id[i] = row_map.gid(model.data.local_equation_id[i]);
        }
      }
    }

    void assign_local_dof_ids(BoundaryConditionContainer& boundary_conditions,
        const Core::LinAlg::Map& locally_relevant_dof_map)
    {
      for (auto& model : boundary_conditions.models)
      {
        for (size_t i = 0; i < model.data.size(); ++i)
        {
          model.data.local_dof_id[i] = locally_relevant_dof_map.lid(model.data.global_dof_id[i]);
        }
      }
    }

    void evaluate_residual(const BoundaryConditionContainer& boundary_conditions,
        Core::LinAlg::Vector<double>& rhs,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs)
    {
      auto residual_values = rhs.local_values_as_span();
      const auto dof_values = locally_relevant_dofs.local_values_as_span();
      for (const auto& model : boundary_conditions.models)
      {
        const auto& data = model.data;
        std::visit(
            [&](const auto& value)
            {
              for (size_t i = 0; i < data.size(); ++i)
              {
                residual_values[static_cast<std::size_t>(data.local_equation_id[i])] =
                    dof_values[data.local_dof_id[i]] -
                    prescribed_value(value, boundary_conditions, data.global_element_id[i]);
              }
            },
            model.value_model);
      }
    }

    void prepare_step(BoundaryConditionContainer& boundary_conditions,
        const TerminalUnits::TerminalUnitContainer& terminal_units, double time, MPI_Comm comm)
    {
      boundary_conditions.time = time;
      if (boundary_conditions.requires_total_terminal_unit_volume)
      {
        boundary_conditions.total_terminal_unit_volume =
            compute_total_terminal_unit_volume(terminal_units, comm);
      }
    }

    void initialize_linearization(
        const BoundaryConditionContainer& boundary_conditions, LinearizationTarget& target)
    {
      for (const auto& model : boundary_conditions.models)
      {
        for (size_t i = 0; i < model.data.size(); ++i)
        {
          target.set_value(model.data.local_equation_id[i], model.data.local_dof_id[i], 1.0);
        }
      }
    }
  }  // namespace BoundaryConditions
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE
