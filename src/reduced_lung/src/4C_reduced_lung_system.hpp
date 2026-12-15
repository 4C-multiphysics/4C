// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_SYSTEM_HPP
#define FOUR_C_REDUCED_LUNG_SYSTEM_HPP

#include "4C_config.hpp"

#include "4C_linalg_map.hpp"
#include "4C_linalg_transfer.hpp"
#include "4C_linalg_vector.hpp"
#include "4C_reduced_lung_airways.hpp"
#include "4C_reduced_lung_boundary_conditions.hpp"
#include "4C_reduced_lung_dof_layout.hpp"
#include "4C_reduced_lung_input.hpp"
#include "4C_reduced_lung_junctions.hpp"
#include "4C_reduced_lung_terminal_unit.hpp"

#include <mpi.h>

#include <map>
#include <memory>
#include <span>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace Core::FE
{
  class Discretization;
}

namespace Core::Utils
{
  class FunctionManager;
}

namespace ReducedLung
{
  class LinearizationTarget;

  /**
   * @brief The equations of one reduced-lung tree owned by this rank and the dofs they act on.
   *
   * The local equations are numbered in this order: the state equations of the airways and the
   * terminal units, the junction equations, and the boundary conditions. Each part writes its
   * own rows of the residual and the linearization.
   */
  struct System
  {
    Airways::AirwayContainer airways;
    TerminalUnits::TerminalUnitContainer terminal_units;
    Junctions::ConnectionData connections;
    Junctions::BifurcationData bifurcations;
    BoundaryConditions::BoundaryConditionContainer boundary_conditions;

    //! Dofs of every row element, by global element id.
    std::map<int, ElementDofs> element_dofs;

    //! Owned equations. It is also the distribution of the solution vector.
    std::unique_ptr<Core::LinAlg::Map> row_map;
    //! Dofs the owned equations depend on.
    std::unique_ptr<Core::LinAlg::Map> locally_relevant_dof_map;
    //! Values of the locally relevant dofs at the current state.
    std::unique_ptr<Core::LinAlg::Vector<double>> locally_relevant_dofs;
    //! Moves owned dofs into the locally relevant dofs; only built when running in parallel.
    std::unique_ptr<Core::LinAlg::Import> dof_importer;
  };

  /**
   * @brief Create the airway and terminal-unit models of the row elements.
   *
   * @return The number of dofs of every row element, by global element id.
   */
  std::map<int, int> create_local_element_models(const Core::FE::Discretization& discretization,
      const ReducedLungParameters& parameters,
      std::span<const ReducedLungParameters::LungTree::ElementType> element_types,
      Airways::AirwayContainer& airways, TerminalUnits::TerminalUnitContainer& terminal_units);

  /**
   * @brief Create the airways, terminal units, junctions, and boundary conditions of the row
   * elements of @p discretization and number their dofs and equations.
   *
   * @param element_types Type of every element, by global element id.
   * @param bc_nodes Constrained nodes, grouped by the id of their boundary condition definition.
   */
  System build_system(const Core::FE::Discretization& discretization,
      const ReducedLungParameters& parameters,
      std::span<const ReducedLungParameters::LungTree::ElementType> element_types,
      const std::map<int, std::vector<int>>& bc_nodes,
      const Core::Utils::FunctionManager& function_manager);

  /**
   * @brief Print the number of airways, terminal units, junctions, and boundary conditions of
   * all ranks. Collective.
   */
  void print_instantiated_object_counts(const System& system, MPI_Comm comm);

  /**
   * @brief Evaluate the inputs that stay constant over the Newton solve of the step ending at
   * @p time. They follow from the accepted state, so repeated solves of the same step see the same
   * values. Collective.
   */
  void prepare_step(System& system, double time, MPI_Comm comm);

  /**
   * @brief Set the current state to the solution vector @p x and update the internal state of
   * the models, which the assembly reads.
   */
  void sync_state(System& system, const Core::LinAlg::Vector<double>& x, double dt);

  /**
   * @brief Write all rows of @p residual at the current state.
   */
  void evaluate_residual(System& system, Core::LinAlg::Vector<double>& residual, double dt);

  /**
   * @brief Define the fixed pattern of all rows in @p target, see LinearizationTarget.
   */
  void initialize_linearization(const System& system, LinearizationTarget& target);

  /**
   * @brief Write the state-dependent entries of all rows into @p target at the current state.
   */
  void evaluate_linearization(System& system, LinearizationTarget& target, double dt);

  /**
   * @brief Advance the history of the models to the current state, the solution of the step
   * @p dt.
   */
  void accept_step(System& system, double dt);
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE

#endif
