// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_config.hpp"

#include "4C_reduced_lung_terminal_unit.hpp"

#include "4C_reduced_lung_helpers.hpp"
#include "4C_reduced_lung_terminal_unit_elasticity.hpp"
#include "4C_reduced_lung_terminal_unit_recruitment.hpp"
#include "4C_reduced_lung_terminal_unit_rheology.hpp"
#include "4C_reduced_lung_tree_linear_solver.hpp"

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::TerminalUnits
{
  void initialize_models(TerminalUnitContainer& terminal_units,
      const ReducedLungParameters::LungTree::TerminalUnits& parameters)
  {
    for (auto& model : terminal_units.models)
    {
      auto& data = model.data;
      const size_t n = data.number_of_elements();
      const auto v0 = gather(parameters.v0, data.global_element_id, "v0");
      Recruitment::initialize(model.recruitment_model, data, v0, parameters.recruitment_model);

      // The gas volume starts at the reference volume, which is also the initial value of the
      // cache that update_internal_state() recomputes on every dof change.
      data.volume_v.resize(n);
      data.reference_volume_context.resize(n);
      for (size_t i = 0; i < n; ++i)
      {
        data.volume_v[i] = Recruitment::reference_volume_n(model.recruitment_model, i);
        data.reference_volume_context[i] = make_reference_volume_context(data.volume_v[i], 0.0);
      }

      Rheology::initialize(model.rheological_model, data, parameters.rheological_model);
      Elasticity::initialize(model.elasticity_model, data, parameters.elasticity_model);
    }
  }

  void evaluate_residual(TerminalUnitModel& model, Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    Rheology::evaluate_residual(model.rheological_model, model.elasticity_model, model.data,
        residual, locally_relevant_dofs, dt);
  }

  void evaluate_jacobian(TerminalUnitModel& model, Core::LinAlg::SparseMatrix& jacobian,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    Rheology::evaluate_jacobian(model.rheological_model, model.elasticity_model, model.data,
        jacobian, locally_relevant_dofs, dt);
  }

  void update_internal_state(TerminalUnitModel& model,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    // Recruitment produces the reference volume that elasticity and rheology consume.
    Recruitment::update_internal_state(
        model.recruitment_model, model.data, locally_relevant_dofs, dt);
  }

  void end_of_timestep(TerminalUnitModel& model,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    auto& data = model.data;
    for (size_t i = 0; i < data.number_of_elements(); i++)
    {
      data.volume_v[i] += locally_relevant_dofs.local_values_as_span()[data.lid_q[i]] * dt;
    }
    // Sync once more at the converged solution: the last solver state sync is not guaranteed to
    // have happened at this dof vector, and both history updates below must see the reference
    // volume of the time step that just converged.
    update_internal_state(model, locally_relevant_dofs, dt);
    Rheology::end_of_timestep(model.rheological_model, data, locally_relevant_dofs, dt);
    Recruitment::end_of_timestep(model.recruitment_model, data, locally_relevant_dofs, dt);
  }

  void append_output(const TerminalUnitModel& model, RuntimeOutputCollector& collector,
      ReducedLungParameters::OutputVerbosity verbosity)
  {
    const auto& data = model.data;
    Elasticity::append_output(model.elasticity_model, data, collector, verbosity);
    Rheology::append_output(model.rheological_model, data, collector, verbosity);
    Recruitment::append_output(model.recruitment_model, data, collector, verbosity);

    if (verbosity >= ReducedLungParameters::OutputVerbosity::medium)
    {
      auto& volume_vec = collector.get_or_create_vector("volume");
      auto& reference_volume_vec = collector.get_or_create_vector("v_0");
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        volume_vec.replace_local_value(data.local_element_id[i], data.volume_v[i]);
        reference_volume_vec.replace_local_value(
            data.local_element_id[i], data.reference_volume_context[i].v0_eff);
      }
    }
  }

  void evaluate_residual(TerminalUnitContainer& terminal_units,
      Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : terminal_units.models)
    {
      evaluate_residual(model, residual, locally_relevant_dofs, dt);
    }
  }

  void evaluate_jacobian(TerminalUnitContainer& terminal_units,
      Core::LinAlg::SparseMatrix& jacobian,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : terminal_units.models)
    {
      evaluate_jacobian(model, jacobian, locally_relevant_dofs, dt);
    }
  }

  void initialize_tree_linearization(
      const TerminalUnitContainer& terminal_units, TreeLinearSolver& target)
  {
    for (const auto& model : terminal_units.models)
    {
      Rheology::initialize_tree_linearization(model.data, target);
    }
  }

  void evaluate_tree_linearization(TerminalUnitContainer& terminal_units, TreeLinearSolver& target,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : terminal_units.models)
    {
      Rheology::evaluate_tree_linearization(model.rheological_model, model.elasticity_model,
          model.data, model.scratch, target, locally_relevant_dofs, dt);
    }
  }

  void assign_local_equation_ids(TerminalUnitContainer& terminal_units, int& n_local_equations)
  {
    for (auto& model : terminal_units.models)
    {
      model.data.local_row_id.clear();
      model.data.local_row_id.reserve(model.data.number_of_elements());
      for (size_t i = 0; i < model.data.number_of_elements(); i++)
      {
        model.data.local_row_id.push_back(n_local_equations);
        n_local_equations++;
      }
    }
  }

  void assign_local_dof_ids(
      TerminalUnitContainer& terminal_units, const Core::LinAlg::Map& locally_relevant_dof_map)
  {
    for (auto& model : terminal_units.models)
    {
      model.data.lid_p1.clear();
      model.data.lid_p2.clear();
      model.data.lid_q.clear();
      model.data.lid_p1.reserve(model.data.number_of_elements());
      model.data.lid_p2.reserve(model.data.number_of_elements());
      model.data.lid_q.reserve(model.data.number_of_elements());

      for (size_t i = 0; i < model.data.number_of_elements(); i++)
      {
        model.data.lid_p1.push_back(locally_relevant_dof_map.lid(model.data.gid_p1[i]));
        model.data.lid_p2.push_back(locally_relevant_dof_map.lid(model.data.gid_p2[i]));
        model.data.lid_q.push_back(locally_relevant_dof_map.lid(model.data.gid_q[i]));
      }
    }
  }

  void update_internal_state(TerminalUnitContainer& terminal_units,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : terminal_units.models)
    {
      update_internal_state(model, locally_relevant_dofs, dt);
    }
  }

  void end_of_timestep(TerminalUnitContainer& terminal_units,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : terminal_units.models)
    {
      end_of_timestep(model, locally_relevant_dofs, dt);
    }
  }
}  // namespace ReducedLung::TerminalUnits

FOUR_C_NAMESPACE_CLOSE
