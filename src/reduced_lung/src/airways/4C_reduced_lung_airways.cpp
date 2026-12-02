// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_airways.hpp"

#include "4C_reduced_lung_airways_flow_resistance.hpp"
#include "4C_reduced_lung_airways_wall_mechanics.hpp"
#include "4C_reduced_lung_tree_linear_solver.hpp"

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::Airways
{
  void initialize_models(
      AirwayContainer& airways, const ReducedLungParameters::LungTree::Airways& parameters)
  {
    for (auto& model : airways.models)
    {
      const size_t n = model.data.number_of_elements();
      model.data.q1_n.assign(n, 0.0);
      model.data.q2_n.assign(n, 0.0);
      model.data.p1_n.assign(n, 0.0);
      model.data.p2_n.assign(n, 0.0);
      FlowResistance::initialize(model.flow_model, model.data, parameters.flow_model);
      WallMechanics::initialize(model.wall_model, model.data, parameters.wall_model);
    }
  }

  void prepare_step(AirwayContainer& airways,
      const BoundaryConditions::BoundaryConditionContainer& boundary_conditions, double time)
  {
    for (auto& model : airways.models)
    {
      WallMechanics::prepare_step(model.wall_model, model.data, boundary_conditions, time);
    }
  }

  void accept_step_inputs(AirwayContainer& airways)
  {
    for (auto& model : airways.models)
    {
      WallMechanics::accept_step_inputs(model.wall_model, model.data);
    }
  }

  void evaluate_residual(AirwayModel& model, Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    WallMechanics::evaluate_residual(model.wall_model, model.flow_model, model.data, model.scratch,
        residual, locally_relevant_dofs, dt);
  }

  void evaluate_jacobian(AirwayModel& model, Core::LinAlg::SparseMatrix& jacobian,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    WallMechanics::evaluate_jacobian(model.wall_model, model.flow_model, model.data, model.scratch,
        jacobian, locally_relevant_dofs, dt);
  }

  void update_internal_state(
      AirwayModel& model, const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    FlowResistance::update_internal_state(model.flow_model, model.data, locally_relevant_dofs);
    WallMechanics::update_internal_state(model.wall_model, model.data, locally_relevant_dofs, dt);
  }

  void end_of_timestep(
      AirwayModel& model, const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    auto& data = model.data;
    const auto dofs = locally_relevant_dofs.local_values_as_span();
    for (size_t i = 0; i < data.number_of_elements(); i++)
    {
      data.p1_n[i] = dofs[data.lid_p1[i]];
      data.p2_n[i] = dofs[data.lid_p2[i]];
      data.q1_n[i] = dofs[data.lid_q1[i]];
      if (data.n_state_equations == 2)
      {
        data.q2_n[i] = dofs[data.lid_q2[i]];
      }
    }
    WallMechanics::end_of_timestep(model.wall_model, data, locally_relevant_dofs, dt);
  }

  void append_output(const AirwayModel& model, RuntimeOutputCollector& collector,
      ReducedLungParameters::OutputVerbosity verbosity)
  {
    FlowResistance::append_output(model.flow_model, model.data, collector, verbosity);
    WallMechanics::append_output(model.wall_model, model.data, collector, verbosity);
  }

  void update_residual_vector(Core::LinAlg::Vector<double>& res_vector, AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : airways.models)
    {
      evaluate_residual(model, res_vector, locally_relevant_dofs, dt);
    }
  }

  void update_jacobian(Core::LinAlg::SparseMatrix& jac, AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : airways.models)
    {
      evaluate_jacobian(model, jac, locally_relevant_dofs, dt);
    }
  }

  void update_static_tree_linearization(TreeLinearSolver& target, AirwayContainer& airways)
  {
    for (auto& model : airways.models)
    {
      WallMechanics::initialize_tree_linearization(model.wall_model, model.data, target);
    }
  }

  void update_tree_linearization(TreeLinearSolver& target, AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : airways.models)
    {
      WallMechanics::evaluate_tree_linearization(model.wall_model, model.flow_model, model.data,
          model.scratch, target, locally_relevant_dofs, dt);
    }
  }

  void assign_local_equation_ids(AirwayContainer& airways, int& n_local_equations)
  {
    for (auto& model : airways.models)
    {
      model.data.local_row_id.clear();
      model.data.local_row_id.reserve(model.data.number_of_elements());
      for (size_t i = 0; i < model.data.number_of_elements(); i++)
      {
        model.data.local_row_id.push_back(n_local_equations);
        n_local_equations += model.data.n_state_equations;
      }
    }
  }

  void assign_local_dof_ids(
      const Core::LinAlg::Map& locally_relevant_dof_map, AirwayContainer& airways)
  {
    for (auto& model : airways.models)
    {
      model.data.lid_p1.clear();
      model.data.lid_p2.clear();
      model.data.lid_q1.clear();
      model.data.lid_q2.clear();
      model.data.lid_p1.reserve(model.data.number_of_elements());
      model.data.lid_p2.reserve(model.data.number_of_elements());
      model.data.lid_q1.reserve(model.data.number_of_elements());
      model.data.lid_q2.reserve(model.data.number_of_elements());

      for (size_t i = 0; i < model.data.number_of_elements(); i++)
      {
        model.data.lid_p1.push_back(locally_relevant_dof_map.lid(model.data.gid_p1[i]));
        model.data.lid_p2.push_back(locally_relevant_dof_map.lid(model.data.gid_p2[i]));
        model.data.lid_q1.push_back(locally_relevant_dof_map.lid(model.data.gid_q1[i]));
        if (model.data.n_state_equations == 2)
        {
          model.data.lid_q2.push_back(locally_relevant_dof_map.lid(model.data.gid_q2[i]));
        }
      }
    }
  }

  void update_internal_state_vectors(AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : airways.models)
    {
      update_internal_state(model, locally_relevant_dofs, dt);
    }
  }

  void end_of_timestep_routine(AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : airways.models)
    {
      end_of_timestep(model, locally_relevant_dofs, dt);
    }
  }
}  // namespace ReducedLung::Airways

FOUR_C_NAMESPACE_CLOSE
