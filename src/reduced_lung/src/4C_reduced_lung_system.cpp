// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_system.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_fem_general_element.hpp"
#include "4C_fem_general_node.hpp"
#include "4C_reduced_lung_linearization.hpp"

#include <cmath>
#include <iostream>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  namespace
  {
    /**
     * Distance between the two nodes of a line2 element.
     */
    template <typename ElementRefType>
    double element_length(const ElementRefType& ele)
    {
      FOUR_C_ASSERT_ALWAYS(ele.num_nodes() == 2u,
          "Reduced lung elements must have exactly 2 nodes, but element {} has {}.",
          ele.global_id(), ele.num_nodes());

      auto node_iterator = ele.nodes().begin();
      const std::span<const double> x_in = (*node_iterator).x();
      ++node_iterator;
      const std::span<const double> x_out = (*node_iterator).x();

      double length_squared = 0.0;
      for (std::size_t d = 0; d < 3u; ++d)
      {
        const double delta = x_in[d] - x_out[d];
        length_squared += delta * delta;
      }
      return std::sqrt(length_squared);
    }
  }  // namespace

  std::map<int, int> create_local_element_models(const Core::FE::Discretization& discretization,
      const ReducedLungParameters& parameters,
      std::span<const ReducedLungParameters::LungTree::ElementType> element_types,
      Airways::AirwayContainer& airways, TerminalUnits::TerminalUnitContainer& terminal_units)
  {
    std::map<int, int> dof_per_ele;

    for (auto ele : discretization.my_row_element_range())
    {
      const int global_element_id = ele.global_id();
      const int local_element_id = discretization.element_row_map()->lid(global_element_id);
      FOUR_C_ASSERT_ALWAYS(local_element_id >= 0,
          "Element {} not found in element row map while iterating row elements.",
          global_element_id);

      const double ref_length = element_length(ele);

      FOUR_C_ASSERT_ALWAYS(global_element_id < static_cast<int>(element_types.size()),
          "Element {} has no element type.", global_element_id);
      const auto element_type = element_types[global_element_id];
      if (element_type == ReducedLungParameters::LungTree::ElementType::Airway)
      {
        const auto& input = parameters.lung_tree.airways;
        const auto& model = Airways::add_airway(airways, global_element_id, local_element_id,
            ref_length, input.flow_model.resistance_type.at(global_element_id, "resistance_type"),
            input.wall_model_type.at(global_element_id, "wall_model_type"));
        dof_per_ele[global_element_id] = Airways::n_dofs(model);
      }
      else if (element_type == ReducedLungParameters::LungTree::ElementType::TerminalUnit)
      {
        const auto& input = parameters.lung_tree.terminal_units;
        TerminalUnits::add_terminal_unit(terminal_units, global_element_id, local_element_id,
            input.rheological_model.rheological_model_type.at(
                global_element_id, "rheological_model_type"),
            input.elasticity_model.elasticity_model_type.at(
                global_element_id, "elasticity_model_type"),
            input.recruitment_model.pressure_law_type.at(global_element_id, "pressure_law_type"));
        dof_per_ele[global_element_id] = TerminalUnits::n_dofs;
      }
      else
      {
        FOUR_C_THROW("Unknown reduced lung element type.");
      }
    }

    Airways::initialize_models(airways, parameters.lung_tree.airways, parameters.air_properties);
    TerminalUnits::initialize_models(terminal_units, parameters.lung_tree.terminal_units);
    return dof_per_ele;
  }

  System build_system(const Core::FE::Discretization& discretization,
      const ReducedLungParameters& parameters,
      std::span<const ReducedLungParameters::LungTree::ElementType> element_types,
      const std::map<int, std::vector<int>>& bc_nodes,
      const Core::Utils::FunctionManager& function_manager)
  {
    const MPI_Comm comm = discretization.get_comm();
    System system;

    // The per-element setup maps are scoped so they are freed before the long-lived maps and
    // vectors are allocated. Freeing them later leaves a fragmented heap that slows down every
    // allocation-heavy operation in the time loop, e.g. the matrix redistribution of a parallel
    // direct solver.
    {
      const std::map<int, int> dof_counts = create_local_element_models(
          discretization, parameters, element_types, system.airways, system.terminal_units);
      system.element_dofs = number_element_dofs(discretization, dof_counts);
    }
    Airways::assign_global_dof_ids(system.airways, system.element_dofs);
    TerminalUnits::assign_global_dof_ids(system.terminal_units, system.element_dofs);

    {
      const auto adjacent_elements = collect_adjacent_elements(discretization, system.element_dofs);
      BoundaryConditions::create_boundary_conditions(discretization, parameters, bc_nodes,
          adjacent_elements, function_manager, system.boundary_conditions);
      Junctions::create_junctions(
          discretization, adjacent_elements, system.connections, system.bifurcations);
    }

    EquationCounts counts;
    int n_local_equations = 0;
    Airways::assign_local_equation_ids(system.airways, n_local_equations);
    TerminalUnits::assign_local_equation_ids(system.terminal_units, n_local_equations);
    counts.state = n_local_equations;
    Junctions::assign_local_equation_ids(
        system.connections, system.bifurcations, n_local_equations);
    counts.junction = n_local_equations - counts.state;
    BoundaryConditions::assign_local_equation_ids(system.boundary_conditions, n_local_equations);
    counts.boundary = n_local_equations - counts.state - counts.junction;
    system.row_map = std::make_unique<Core::LinAlg::Map>(create_row_map(comm, counts));

    std::vector<int> dof_ids;
    Airways::append_global_dof_ids(system.airways, dof_ids);
    TerminalUnits::append_global_dof_ids(system.terminal_units, dof_ids);
    Junctions::append_global_dof_ids(system.connections, system.bifurcations, dof_ids);
    BoundaryConditions::append_global_dof_ids(system.boundary_conditions, dof_ids);
    system.locally_relevant_dof_map =
        std::make_unique<Core::LinAlg::Map>(create_column_map(comm, std::move(dof_ids)));

    Junctions::assign_global_equation_ids(system.connections, system.bifurcations, *system.row_map);
    BoundaryConditions::assign_global_equation_ids(system.boundary_conditions, *system.row_map);

    const auto& dof_map = *system.locally_relevant_dof_map;
    Airways::assign_local_dof_ids(system.airways, dof_map);
    TerminalUnits::assign_local_dof_ids(system.terminal_units, dof_map);
    Junctions::assign_local_dof_ids(system.connections, system.bifurcations, dof_map);
    BoundaryConditions::assign_local_dof_ids(system.boundary_conditions, dof_map);

    system.locally_relevant_dofs = std::make_unique<Core::LinAlg::Vector<double>>(dof_map, true);
    if (Core::Communication::num_mpi_ranks(comm) > 1)
    {
      system.dof_importer = std::make_unique<Core::LinAlg::Import>(dof_map, *system.row_map);
    }

    return system;
  }

  void print_instantiated_object_counts(const System& system, MPI_Comm comm)
  {
    const auto count_elements = [](const auto& container)
    {
      int count = 0;
      for (const auto& model : container.models)
      {
        count += static_cast<int>(model.data.number_of_elements());
      }
      return count;
    };
    const int n_airways = Core::Communication::sum_all(count_elements(system.airways), comm);
    const int n_terminal_units =
        Core::Communication::sum_all(count_elements(system.terminal_units), comm);
    const int n_connections =
        Core::Communication::sum_all(static_cast<int>(system.connections.size()), comm);
    const int n_bifurcations =
        Core::Communication::sum_all(static_cast<int>(system.bifurcations.size()), comm);
    const int n_boundary_conditions = Core::Communication::sum_all(
        BoundaryConditions::count_boundary_conditions(system.boundary_conditions), comm);

    if (Core::Communication::my_mpi_rank(comm) == 0)
    {
      // clang-format off
      std::cout << "--------- Instantiated objects ---------"
                << "\nAirways:              |  " << n_airways
                << "\nTerminal Units:       |  " << n_terminal_units
                << "\nConnections:          |  " << n_connections
                << "\nBifurcations:         |  " << n_bifurcations
                << "\nBoundary Conditions:  |  " << n_boundary_conditions << "\n\n"
                << std::flush;
      // clang-format on
    }
  }

  void prepare_step(System& system, double time, MPI_Comm comm)
  {
    // The boundary conditions go first: the airways read the pressures they prescribe.
    BoundaryConditions::prepare_step(system.boundary_conditions, system.terminal_units, time, comm);
    Airways::prepare_step(system.airways, system.boundary_conditions);
  }

  void sync_state(System& system, const Core::LinAlg::Vector<double>& x, double dt)
  {
    auto& dofs = *system.locally_relevant_dofs;
    // In serial, x and the locally relevant dofs hold the same dofs in the same order, so a plain
    // copy replaces the import. This runs at every residual and linearization evaluation.
    if (Core::Communication::num_mpi_ranks(x.get_comm()) == 1)
    {
      dofs.update(1.0, x, 0.0);
    }
    else
    {
      dofs.import(x, *system.dof_importer, Core::LinAlg::CombineMode::insert);
    }

    Airways::update_internal_state(system.airways, dofs, dt);
    TerminalUnits::update_internal_state(system.terminal_units, dofs, dt);
  }

  void evaluate_residual(System& system, Core::LinAlg::Vector<double>& residual, double dt)
  {
    const auto& dofs = *system.locally_relevant_dofs;
    residual.put_scalar(0.0);
    Airways::evaluate_residual(system.airways, residual, dofs, dt);
    TerminalUnits::evaluate_residual(system.terminal_units, residual, dofs, dt);
    Junctions::evaluate_residual(system.connections, system.bifurcations, residual, dofs);
    BoundaryConditions::evaluate_residual(system.boundary_conditions, residual, dofs);
  }

  void initialize_linearization(const System& system, LinearizationTarget& target)
  {
    Airways::initialize_linearization(system.airways, target);
    TerminalUnits::initialize_linearization(system.terminal_units, target);
    Junctions::initialize_linearization(system.connections, system.bifurcations, target);
    BoundaryConditions::initialize_linearization(system.boundary_conditions, target);
  }

  void evaluate_linearization(System& system, LinearizationTarget& target, double dt)
  {
    // The junctions and boundary conditions are linear; their entries never change.
    const auto& dofs = *system.locally_relevant_dofs;
    Airways::evaluate_linearization(system.airways, target, dofs, dt);
    TerminalUnits::evaluate_linearization(system.terminal_units, target, dofs, dt);
  }

  void accept_step(System& system, double dt)
  {
    const auto& dofs = *system.locally_relevant_dofs;
    TerminalUnits::end_of_timestep(system.terminal_units, dofs, dt);
    Airways::end_of_timestep(system.airways, dofs, dt);
  }
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE
