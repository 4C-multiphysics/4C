// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_airways.hpp"

#include "4C_reduced_lung_airways_flow_resistance.hpp"
#include "4C_reduced_lung_airways_wall_mechanics.hpp"
#include "4C_reduced_lung_model_selection.hpp"

#include <algorithm>
#include <cmath>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::Airways
{
  AirwayModel& add_airway(AirwayContainer& airways, int global_element_id, int local_element_id,
      double ref_length,
      ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType flow_type,
      ReducedLungParameters::LungTree::Airways::WallModelType wall_type)
  {
    FlowModel flow_model = make_model<FlowModel>(flow_type);
    WallModel wall_model = make_model<WallModel>(wall_type);
    auto block = std::ranges::find_if(airways.models,
        [&](const AirwayModel& model)
        {
          return model.flow_model.index() == flow_model.index() &&
                 model.wall_model.index() == wall_model.index();
        });
    if (block == airways.models.end())
    {
      auto& new_block = airways.models.emplace_back();
      new_block.flow_model = std::move(flow_model);
      new_block.wall_model = std::move(wall_model);
      block = std::prev(airways.models.end());
    }

    block->data.global_element_id.push_back(global_element_id);
    block->data.local_element_id.push_back(local_element_id);
    block->data.ref_length.push_back(ref_length);
    return *block;
  }

  void initialize_models(AirwayContainer& airways,
      const ReducedLungParameters::LungTree::Airways& parameters,
      const ReducedLungParameters::AirProperties& air_properties)
  {
    for (auto& model : airways.models)
    {
      const size_t n = model.data.number_of_elements();
      model.data.air_properties = air_properties;
      model.data.ref_area = gather(parameters.radius, model.data.global_element_id, "radius");
      for (double& area : model.data.ref_area)
      {
        // The input gives the radius.
        area = area * area * M_PI;
      }
      model.data.q1_n.assign(n, 0.0);
      model.data.q2_n.assign(n, 0.0);
      model.data.p1_n.assign(n, 0.0);
      model.data.p2_n.assign(n, 0.0);
      FlowResistance::initialize(model.flow_model, model.data, parameters.flow_model);
      WallMechanics::initialize(model.wall_model, model.data, parameters.wall_model);
    }
  }

  void prepare_step(AirwayContainer& airways,
      const BoundaryConditions::BoundaryConditionContainer& boundary_conditions)
  {
    for (auto& model : airways.models)
    {
      WallMechanics::prepare_step(model.wall_model, model.data, boundary_conditions);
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

  void initialize_linearization(const AirwayModel& model, LinearizationTarget& target)
  {
    WallMechanics::initialize_linearization(model.wall_model, model.data, target);
  }

  void evaluate_linearization(AirwayModel& model, LinearizationTarget& target,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    WallMechanics::evaluate_linearization(model.wall_model, model.flow_model, model.data,
        model.scratch, target, locally_relevant_dofs, dt);
  }

  void update_internal_state(
      AirwayModel& model, const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    // The wall goes first: the flow model sees the area the wall has at the current dofs.
    WallMechanics::update_internal_state(model.wall_model, model.data, locally_relevant_dofs, dt);
    FlowResistance::update_internal_state(model.flow_model, model.data,
        WallMechanics::flow_state(
            model.wall_model, model.data, model.scratch, locally_relevant_dofs));
  }

  void end_of_timestep(
      AirwayModel& model, const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    // The history must see the state at the accepted dofs.
    update_internal_state(model, locally_relevant_dofs, dt);

    auto& data = model.data;
    const auto dofs = locally_relevant_dofs.local_values_as_span();
    for (size_t i = 0; i < data.number_of_elements(); i++)
    {
      data.p1_n[i] = dofs[data.lid_p1[i]];
      data.p2_n[i] = dofs[data.lid_p2[i]];
      data.q1_n[i] = dofs[data.lid_q1[i]];
    }
    // Blocks without an outflow dof have no lid_q2.
    for (size_t i = 0; i < data.lid_q2.size(); i++)
    {
      data.q2_n[i] = dofs[data.lid_q2[i]];
    }
    WallMechanics::end_of_timestep(model.wall_model, data, locally_relevant_dofs, dt);
  }

  void append_output(const AirwayModel& model, RuntimeOutputCollector& collector,
      ReducedLungParameters::OutputVerbosity verbosity)
  {
    FlowResistance::append_output(model.flow_model, model.data, collector, verbosity);
    WallMechanics::append_output(model.wall_model, model.data, collector, verbosity);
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
        n_local_equations += n_state_equations(model);
      }
    }
  }

  void assign_global_dof_ids(
      AirwayContainer& airways, const std::map<int, ElementDofs>& element_dofs)
  {
    for (auto& model : airways.models)
    {
      auto& data = model.data;
      for (const int element_id : data.global_element_id)
      {
        const ElementDofs& dofs = element_dofs.at(element_id);
        data.gid_p1.push_back(dofs.p_in());
        data.gid_p2.push_back(dofs.p_out());
        data.gid_q1.push_back(dofs.q_in());
        if (dofs.q_out() != dofs.q_in()) data.gid_q2.push_back(dofs.q_out());
      }
    }
  }

  void append_global_dof_ids(const AirwayContainer& airways, std::vector<int>& dof_ids)
  {
    for (const auto& model : airways.models)
    {
      const auto& data = model.data;
      for (const auto* ids : {&data.gid_p1, &data.gid_p2, &data.gid_q1, &data.gid_q2})
      {
        dof_ids.insert(dof_ids.end(), ids->begin(), ids->end());
      }
    }
  }

  void assign_local_dof_ids(
      AirwayContainer& airways, const Core::LinAlg::Map& locally_relevant_dof_map)
  {
    for (auto& model : airways.models)
    {
      auto& data = model.data;
      const auto local_ids = [&](const std::vector<int>& global_ids, std::vector<int>& local_ids)
      {
        local_ids.clear();
        local_ids.reserve(global_ids.size());
        for (const int gid : global_ids)
        {
          local_ids.push_back(locally_relevant_dof_map.lid(gid));
        }
      };
      local_ids(data.gid_p1, data.lid_p1);
      local_ids(data.gid_p2, data.lid_p2);
      local_ids(data.gid_q1, data.lid_q1);
      // Empty for blocks without an outflow dof.
      local_ids(data.gid_q2, data.lid_q2);
    }
  }

  void evaluate_residual(AirwayContainer& airways, Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : airways.models)
    {
      evaluate_residual(model, residual, locally_relevant_dofs, dt);
    }
  }

  void initialize_linearization(const AirwayContainer& airways, LinearizationTarget& target)
  {
    for (const auto& model : airways.models) initialize_linearization(model, target);
  }

  void evaluate_linearization(AirwayContainer& airways, LinearizationTarget& target,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : airways.models)
    {
      evaluate_linearization(model, target, locally_relevant_dofs, dt);
    }
  }

  void update_internal_state(AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : airways.models)
    {
      update_internal_state(model, locally_relevant_dofs, dt);
    }
  }

  void end_of_timestep(AirwayContainer& airways,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    for (auto& model : airways.models)
    {
      end_of_timestep(model, locally_relevant_dofs, dt);
    }
  }
}  // namespace ReducedLung::Airways

FOUR_C_NAMESPACE_CLOSE
