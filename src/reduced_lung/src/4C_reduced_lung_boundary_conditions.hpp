// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_BOUNDARY_CONDITIONS_HPP
#define FOUR_C_REDUCED_LUNG_BOUNDARY_CONDITIONS_HPP

#include "4C_config.hpp"

#include "4C_reduced_lung_dof_layout.hpp"
#include "4C_reduced_lung_input.hpp"

#include <mpi.h>

#include <cstdint>
#include <map>
#include <variant>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace Core::FE
{
  class Discretization;
}

namespace ReducedLung::TerminalUnits
{
  struct TerminalUnitContainer;
}

namespace Core::LinAlg
{
  class Map;
  template <typename T>
  class Vector;
}  // namespace Core::LinAlg

namespace Core::Utils
{
  class FunctionManager;
  class FunctionOfTime;
}  // namespace Core::Utils

namespace ReducedLung
{
  class LinearizationTarget;

  namespace BoundaryConditions
  {
    /**
     * @brief The solution variable a boundary condition constrains.
     *
     * At most one condition may constrain a given variable on a given node.
     */
    enum class ConstrainedVariable : std::uint8_t
    {
      Pressure,
      Flow,
    };

    /**
     * @brief Shared data container for all boundary condition entities.
     *
     * Stores identifiers and dof mappings for the boundary condition equations. This uses a
     * struct-of-arrays layout for efficient assembly loops.
     */
    struct BoundaryConditionData
    {
      // Global node id for each boundary condition.
      std::vector<int> node_id;
      // Global element id attached to the boundary node.
      std::vector<int> global_element_id;
      // Local equation id.
      std::vector<int> local_equation_id;
      // Global equation id.
      std::vector<int> global_equation_id;
      // Global dof id for the constrained variable.
      std::vector<int> global_dof_id;
      // Local dof id for the constrained variable.
      std::vector<int> local_dof_id;

      /**
       * @brief Number of entries stored in this data block.
       */
      [[nodiscard]] size_t size() const { return node_id.size(); }
      /**
       * @brief Append a new boundary condition entry.
       */
      void add_entry(int node_id_value, int element_id_value, int global_dof_id_value);
    };

    /**
     * @brief A prescribed value that follows a function of time.
     */
    struct TimeFunction
    {
      int function_id = 0;
      //! Never null after create_boundary_conditions().
      const Core::Utils::FunctionOfTime* function = nullptr;
    };

    /**
     * @brief A pleural pressure evaluated from the total volume of all terminal units.
     *
     * The input definition already holds exactly the curve parameters the assembly needs, so it
     * is used as is.
     */
    using VolumeDependentPleuralPressure =
        ReducedLungParameters::BoundaryConditions::VolumeDependentPleuralPressureDefinition;

    /**
     * @brief How a boundary condition computes the value it prescribes.
     */
    using ValueModel = std::variant<TimeFunction, VolumeDependentPleuralPressure>;

    /**
     * @brief Boundary condition model containing a homogeneous set of equations.
     *
     * A model holds the entries of exactly one input definition. Every entry evaluates
     * to the same value model, but the value it prescribes may differ per entry, e.g. when the
     * volume-dependent pleural pressure's offset varies spatially over the boundary nodes of the
     * definition.
     *
     * Every value model prescribes a value that is constant over the Newton solve of a step, so
     * every entry contributes a Dirichlet row: the constrained dof minus the prescribed value.
     */
    struct BoundaryConditionModel
    {
      //! The `id` of the input definition all entries of this model come from.
      int definition_id = 0;
      ConstrainedVariable constrained_variable = ConstrainedVariable::Pressure;
      ValueModel value_model;
      BoundaryConditionData data;
    };

    /**
     * @brief Container for all boundary condition models.
     */
    struct BoundaryConditionContainer
    {
      std::vector<BoundaryConditionModel> models;

      //! Time at the end of the step of the last prepare_step().
      double time = 0.0;
      //! Total volume of all terminal units of the last converged timestep.
      double total_terminal_unit_volume = 0.0;
      //! Whether any condition needs the volume; the collective reduction is skipped otherwise.
      bool requires_total_terminal_unit_volume = false;
      //! Value model of every definition that prescribes a pressure, by definition id. Known on all
      //! ranks, independent of which nodes a rank owns.
      std::map<int, ValueModel> pressure_definitions;
    };

    /*!
     * @brief Create boundary condition models from the input parameters and the mesh.
     *
     * Every definition of the input applies to all nodes that carry its id in the `bc_id` point
     * data of the mesh. A constrained node must be the end of exactly one element; the rank
     * owning that element owns the condition. This function creates one model per definition
     * with entries on this rank, ordered by definition id and node id, and assigns the
     * constrained dof id.
     *
     * @param adjacent_elements The elements at every column node, see collect_adjacent_elements().
     */
    void create_boundary_conditions(const Core::FE::Discretization& discretization,
        const ReducedLungParameters& parameters, const std::map<int, std::vector<int>>& bc_nodes,
        const std::map<int, std::vector<AdjacentElement>>& adjacent_elements,
        const Core::Utils::FunctionManager& function_manager,
        BoundaryConditionContainer& boundary_conditions);

    /**
     * @brief Pressure the definition @p definition_id prescribes for an entry attached to the
     * element @p global_element_id, in the step of the last prepare_step().
     *
     * This is the value a terminal unit attached to that element would see, including a pressure
     * offset that varies in space. Available on all ranks. Throws if the definition does not
     * prescribe a pressure.
     */
    [[nodiscard]] double prescribed_pressure(const BoundaryConditionContainer& boundary_conditions,
        int definition_id, int global_element_id);

    /**
     * @brief Count the total number of boundary condition equations.
     */
    int count_boundary_conditions(const BoundaryConditionContainer& boundary_conditions);

    /**
     * @brief Append the global dof ids the boundary condition equations depend on to @p dof_ids.
     */
    void append_global_dof_ids(
        const BoundaryConditionContainer& boundary_conditions, std::vector<int>& dof_ids);

    /**
     * @brief Assign local equation ids for all boundary condition equations.
     */
    void assign_local_equation_ids(
        BoundaryConditionContainer& boundary_conditions, int& n_local_equations);

    /**
     * @brief Assign global equation ids from the row map.
     */
    void assign_global_equation_ids(
        BoundaryConditionContainer& boundary_conditions, const Core::LinAlg::Map& row_map);

    /**
     * @brief Assign local dof ids from the locally relevant dof map.
     */
    void assign_local_dof_ids(BoundaryConditionContainer& boundary_conditions,
        const Core::LinAlg::Map& locally_relevant_dof_map);

    /**
     * @brief Assemble the boundary condition residual contributions.
     */
    void evaluate_residual(const BoundaryConditionContainer& boundary_conditions,
        Core::LinAlg::Vector<double>& rhs,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs);

    /**
     * @brief Evaluate the state the boundary conditions depend on that stays constant over the
     * Newton solve of the step ending at @p time: the time itself and the total terminal unit
     * volume of the accepted state.
     *
     * Must be called once per timestep, before the Newton solve, and collectively on all ranks.
     */
    void prepare_step(BoundaryConditionContainer& boundary_conditions,
        const TerminalUnits::TerminalUnitContainer& terminal_units, double time, MPI_Comm comm);

    /**
     * @brief Define the constant linearization of all boundary condition rows in @p target: the
     * prescribed value enters only the residual, so every row is a unit entry on its dof.
     */
    void initialize_linearization(
        const BoundaryConditionContainer& boundary_conditions, LinearizationTarget& target);
  }  // namespace BoundaryConditions
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE

#endif
