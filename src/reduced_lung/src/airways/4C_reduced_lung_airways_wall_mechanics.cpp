// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_airways_wall_mechanics.hpp"

#include "4C_reduced_lung_boundary_conditions.hpp"
#include "4C_reduced_lung_output.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::Airways::WallMechanics
{
  namespace
  {
    // Rigid wall: one momentum equation per airway at the reference area.

    FlowState flow_state(const RigidWall& /*wall*/, const AirwayData& data,
        AssemblyScratch& scratch, const Core::LinAlg::Vector<double>& dofs)
    {
      const auto dof_values = dofs.local_values_as_span();
      const auto q = resized(scratch.q1, data.number_of_elements());
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        q[i] = dof_values[data.lid_q1[i]];
      }
      // One flow through the whole airway.
      return {.area = data.ref_area, .q1 = q, .q2 = q};
    }

    void assemble_residual(const RigidWall& wall, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, Core::LinAlg::Vector<double>& target,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      const size_t n = data.number_of_elements();
      const FlowState state = flow_state(wall, data, scratch, dofs);
      const auto resistance = resized(scratch.resistance, n);
      const auto inertia = resized(scratch.inertia, n);
      FlowResistance::evaluate_resistance(flow_model, data, state, resistance);
      FlowResistance::evaluate_inertia(flow_model, data, state.area, inertia);

      auto residual_values = target.local_values_as_span();
      const auto dof_values = dofs.local_values_as_span();
      for (size_t i = 0; i < n; i++)
      {
        const double q1 = state.q1[i];
        residual_values[static_cast<std::size_t>(data.local_row_id[i])] =
            (dof_values[data.lid_p1[i]] - dof_values[data.lid_p2[i]] - resistance[i] * q1 -
                inertia[i] / dt * (q1 - data.q1_n[i]));
      }
    }

    void initialize_linearization(
        const RigidWall& /*wall*/, const AirwayData& data, LinearizationTarget& target)
    {
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        target.set_value(data.local_row_id[i], data.lid_p1[i], 1.0);
        target.set_value(data.local_row_id[i], data.lid_p2[i], -1.0);
        target.set_value(data.local_row_id[i], data.lid_q1[i], 0.0);
      }
    }

    /**
     * Only the derivative of the momentum equation with respect to q depends on the state.
     */
    void evaluate_linearization(const RigidWall& wall, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, LinearizationTarget& target,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      const size_t n = data.number_of_elements();
      const FlowState state = flow_state(wall, data, scratch, dofs);
      FlowResistance::evaluate_resistance_partials(flow_model, data, state,
          resized(scratch.resistance, n), resized(scratch.resistance_d_area, n),
          resized(scratch.resistance_d_q1, n), resized(scratch.resistance_d_q2, n));
      FlowResistance::evaluate_inertia(flow_model, data, state.area, resized(scratch.inertia, n));

      scratch.momentum_q1.bind(target, data.local_row_id, data.lid_q1);
      for (size_t i = 0; i < n; i++)
      {
        // The area is fixed and q2 is q1, so both flow partials act on q1.
        const double d_resistance_dq = scratch.resistance_d_q1[i] + scratch.resistance_d_q2[i];
        scratch.momentum_q1[i] =
            -(d_resistance_dq * state.q1[i] + scratch.resistance[i]) - scratch.inertia[i] / dt;
      }
    }

    void update_state(RigidWall& /*wall*/, const AirwayData& /*data*/,
        const Core::LinAlg::Vector<double>& /*dofs*/, double /*dt*/)
    {
    }

    void advance_history(RigidWall& /*wall*/, const AirwayData& /*data*/,
        const Core::LinAlg::Vector<double>& /*dofs*/, double /*dt*/)
    {
    }

    void output(const RigidWall& /*wall*/, const AirwayData& /*data*/,
        RuntimeOutputCollector& /*collector*/, ReducedLungParameters::OutputVerbosity /*verbosity*/)
    {
    }

    void initialize_model(RigidWall& /*wall*/, const AirwayData& /*data*/,
        const ReducedLungParameters::LungTree::Airways::WallModel& /*parameters*/)
    {
    }

    // Kelvin-Voigt wall: momentum equation and mass balance of a compliant airway. The area changes
    // with the net inflow, A = A_n + dt / L (q1 - q2).

    FlowState flow_state(const KelvinVoigtWall& wall, const AirwayData& data,
        AssemblyScratch& scratch, const Core::LinAlg::Vector<double>& dofs)
    {
      const auto dof_values = dofs.local_values_as_span();
      const auto q1 = resized(scratch.q1, data.number_of_elements());
      const auto q2 = resized(scratch.q2, data.number_of_elements());
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        q1[i] = dof_values[data.lid_q1[i]];
        q2[i] = dof_values[data.lid_q2[i]];
      }
      return {.area = wall.area, .q1 = q1, .q2 = q2};
    }

    void assemble_residual(const KelvinVoigtWall& wall, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, Core::LinAlg::Vector<double>& target,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      const size_t n = data.number_of_elements();
      const FlowState state = flow_state(wall, data, scratch, dofs);
      const auto resistance = resized(scratch.resistance, n);
      const auto inertia = resized(scratch.inertia, n);
      FlowResistance::evaluate_resistance(flow_model, data, state, resistance);
      FlowResistance::evaluate_inertia(flow_model, data, state.area, inertia);

      auto residual_values = target.local_values_as_span();
      const auto dof_values = dofs.local_values_as_span();
      for (size_t i = 0; i < n; i++)
      {
        const int momentum_row = data.local_row_id[i];
        const int mass_row = momentum_row + 1;
        const double p1 = dof_values[data.lid_p1[i]];
        const double p2 = dof_values[data.lid_p2[i]];
        const double q1 = state.q1[i];
        const double q2 = state.q2[i];
        const double q1_n = data.q1_n[i];
        const double q2_n = data.q2_n[i];
        const double viscous_resistance = wall.viscous_resistance_Rvisc[i];

        residual_values[static_cast<std::size_t>(momentum_row)] =
            (p1 - p2 - (resistance[i] / 2 + inertia[i] / (2 * dt)) * (q1 + q2) +
                inertia[i] / (2 * dt) * (q1_n + q2_n));
        // The wall law in rate form sees the change of the transmural pressure (p1 + p2) / 2 -
        // p_ext.
        residual_values[static_cast<std::size_t>(mass_row)] =
            (p1 + p2 - data.p1_n[i] - data.p2_n[i] -
                2 * (wall.external_pressure[i] - wall.external_pressure_n[i]) -
                2 * (viscous_resistance + dt / wall.compliance_C[i]) * (q1 - q2) +
                2 * viscous_resistance * (q1_n - q2_n));
      }
    }

    void initialize_linearization(
        const KelvinVoigtWall& /*wall*/, const AirwayData& data, LinearizationTarget& target)
    {
      // The momentum row and the mass row that directly follows it. The flow entries depend on
      // the state.
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        const int momentum_row = data.local_row_id[i];
        const int mass_row = momentum_row + 1;

        target.set_value(momentum_row, data.lid_p1[i], 1.0);
        target.set_value(momentum_row, data.lid_p2[i], -1.0);
        target.set_value(momentum_row, data.lid_q1[i], 0.0);
        target.set_value(momentum_row, data.lid_q2[i], 0.0);

        target.set_value(mass_row, data.lid_p1[i], 1.0);
        target.set_value(mass_row, data.lid_p2[i], 1.0);
        target.set_value(mass_row, data.lid_q1[i], 0.0);
        target.set_value(mass_row, data.lid_q2[i], 0.0);
      }
    }

    /**
     * Derivatives of the momentum equation and of the mass balance with respect to q1 and q2,
     * including the change of the area with the flows.
     */
    void evaluate_linearization(const KelvinVoigtWall& wall, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, LinearizationTarget& target,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      const size_t n = data.number_of_elements();
      const FlowState state = flow_state(wall, data, scratch, dofs);
      FlowResistance::evaluate_resistance_partials(flow_model, data, state,
          resized(scratch.resistance, n), resized(scratch.resistance_d_area, n),
          resized(scratch.resistance_d_q1, n), resized(scratch.resistance_d_q2, n));
      FlowResistance::evaluate_inertia_partials(flow_model, data, state.area,
          resized(scratch.inertia, n), resized(scratch.inertia_d_area, n));

      scratch.momentum_q1.bind(target, data.local_row_id, data.lid_q1);
      scratch.momentum_q2.bind(target, data.local_row_id, data.lid_q2);
      scratch.mass_q1.bind(target, data.local_row_id, data.lid_q1, 1);
      scratch.mass_q2.bind(target, data.local_row_id, data.lid_q2, 1);
      for (size_t i = 0; i < n; i++)
      {
        const double ref_length = data.ref_length[i];
        const double da_dq1 = dt / ref_length;
        const double da_dq2 = -dt / ref_length;
        const double q_sum = state.q1[i] + state.q2[i];
        const double q_sum_change = q_sum - data.q1_n[i] - data.q2_n[i];
        const double resistance = scratch.resistance[i];
        const double dR_da = scratch.resistance_d_area[i];
        const double inertia = scratch.inertia[i];
        const double dI_da = scratch.inertia_d_area[i];

        // Momentum: p1 - p2 - R (q1 + q2) / 2 - I / (2 dt) (q1 + q2 - q1_n - q2_n).
        scratch.momentum_q1[i] =
            -0.5 * ((dR_da * da_dq1 + scratch.resistance_d_q1[i]) * q_sum + resistance) -
            0.5 / dt * (dI_da * da_dq1 * q_sum_change + inertia);
        scratch.momentum_q2[i] =
            -0.5 * ((dR_da * da_dq2 + scratch.resistance_d_q2[i]) * q_sum + resistance) -
            0.5 / dt * (dI_da * da_dq2 * q_sum_change + inertia);

        // Mass balance: viscous resistance and compliance depend on the area.
        const double sqrt_area = std::sqrt(wall.area[i]);
        const double dRvisc_da = -wall.gamma_w[i] / (2.0 * wall.area[i] * sqrt_area * ref_length);
        const double dCinv_da = -wall.beta_w[i] / (4.0 * wall.area[i] * sqrt_area * ref_length);
        const double q_difference = state.q1[i] - state.q2[i];
        const double q_difference_n = data.q1_n[i] - data.q2_n[i];
        const double wall_resistance = wall.viscous_resistance_Rvisc[i] + dt / wall.compliance_C[i];
        scratch.mass_q1[i] = -2 * ((dRvisc_da * da_dq1 + dt * dCinv_da * da_dq1) * q_difference +
                                      wall_resistance - dRvisc_da * da_dq1 * q_difference_n);
        scratch.mass_q2[i] = -2 * ((dRvisc_da * da_dq2 + dt * dCinv_da * da_dq2) * q_difference -
                                      wall_resistance - dRvisc_da * da_dq2 * q_difference_n);
      }
    }

    void update_state(KelvinVoigtWall& wall, const AirwayData& data,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        wall.area[i] = wall.area_n[i] + dt / data.ref_length[i] *
                                            (dofs.local_values_as_span()[data.lid_q1[i]] -
                                                dofs.local_values_as_span()[data.lid_q2[i]]);
        wall.compliance_C[i] = 2 * std::sqrt(wall.area[i]) * data.ref_length[i] / wall.beta_w[i];
        wall.viscous_resistance_Rvisc[i] =
            wall.gamma_w[i] / (std::sqrt(wall.area[i]) * data.ref_length[i]);
      }
    }

    void advance_history(KelvinVoigtWall& wall, const AirwayData& data,
        const Core::LinAlg::Vector<double>& /*dofs*/, double /*dt*/)
    {
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        wall.external_pressure_n[i] = wall.external_pressure[i];
      }
      // The solver leaves the state updated at the accepted dofs.
      wall.area_n = wall.area;
    }

    void prepare(RigidWall& /*wall*/, const AirwayData& /*data*/,
        const BoundaryConditions::BoundaryConditionContainer& /*boundary_conditions*/)
    {
    }

    void prepare(KelvinVoigtWall& wall, const AirwayData& data,
        const BoundaryConditions::BoundaryConditionContainer& boundary_conditions)
    {
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        if (wall.external_pressure_type[i] !=
            KelvinVoigtWall::ExternalPressureType::FromBoundaryCondition)
          continue;
        // The value a terminal unit attached to the same element sees.
        wall.external_pressure[i] = BoundaryConditions::prescribed_pressure(
            boundary_conditions, wall.external_pressure_bc_id[i], data.global_element_id[i]);
      }
    }

    void accept_inputs(RigidWall& /*wall*/) {}

    void accept_inputs(KelvinVoigtWall& wall) { wall.external_pressure_n = wall.external_pressure; }

    void output(const KelvinVoigtWall& wall, const AirwayData& data,
        RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity)
    {
      if (verbosity >= ReducedLungParameters::OutputVerbosity::medium)
      {
        auto& area = collector.get_or_create_vector("area");
        for (size_t i = 0; i < data.number_of_elements(); i++)
        {
          area.replace_local_value(data.local_element_id[i], wall.area[i]);
        }

        // Only written when an external pressure is in use, so the output of existing models stays
        // the same.
        const bool has_external_pressure = std::ranges::any_of(wall.external_pressure_type,
            [](auto type) { return type != KelvinVoigtWall::ExternalPressureType::None; });
        if (has_external_pressure)
        {
          auto& external_pressure = collector.get_or_create_vector("external_pressure");
          for (size_t i = 0; i < data.number_of_elements(); i++)
          {
            external_pressure.replace_local_value(
                data.local_element_id[i], wall.external_pressure[i]);
          }
        }
      }
    }

    void initialize_model(KelvinVoigtWall& wall, const AirwayData& data,
        const ReducedLungParameters::LungTree::Airways::WallModel& parameters)
    {
      const auto& ids = data.global_element_id;
      const auto& elasticity = parameters.kelvin_voigt.elasticity;
      const auto& viscosity = parameters.kelvin_voigt.viscosity;
      const auto& external = parameters.kelvin_voigt.external_pressure;
      const size_t n = data.number_of_elements();

      wall.wall_poisson_ratio = gather(elasticity.wall_poisson_ratio, ids, "wall_poisson_ratio");
      wall.wall_elasticity = gather(elasticity.wall_elasticity, ids, "wall_elasticity");
      wall.wall_thickness = gather(elasticity.wall_thickness, ids, "wall_thickness");
      wall.viscous_time_constant =
          gather(viscosity.viscous_time_constant, ids, "viscous_time_constant");
      wall.viscous_phase_shift = gather(viscosity.viscous_phase_shift, ids, "viscous_phase_shift");

      wall.beta_w.resize(n);
      wall.gamma_w.resize(n);
      for (size_t i = 0; i < n; ++i)
      {
        wall.beta_w[i] =
            std::sqrt(M_PI) * wall.wall_thickness[i] * wall.wall_elasticity[i] /
            ((1 - wall.wall_poisson_ratio[i] * wall.wall_poisson_ratio[i]) * data.ref_area[i]);
        wall.gamma_w[i] = wall.beta_w[i] * wall.viscous_time_constant[i] *
                          std::tan(wall.viscous_phase_shift[i]) / (4.0 * M_PI);
      }

      // The wall starts at its reference area; the area-dependent quantities follow from the first
      // update_internal_state().
      wall.area_n = data.ref_area;
      wall.area = data.ref_area;
      wall.compliance_C.assign(n, 0.0);
      wall.viscous_resistance_Rvisc.assign(n, 0.0);

      wall.external_pressure_type = gather(external.type, ids, "type");
      wall.external_pressure_bc_id.assign(n, -1);
      for (size_t i = 0; i < n; ++i)
      {
        if (wall.external_pressure_type[i] ==
            KelvinVoigtWall::ExternalPressureType::FromBoundaryCondition)
        {
          wall.external_pressure_bc_id[i] = external.bc_id.at(ids[i], "bc_id");
        }
      }
      wall.external_pressure.assign(n, 0.0);
      wall.external_pressure_n.assign(n, 0.0);
    }
  }  // namespace

  void evaluate_residual(const WallModel& wall_model, const FlowModel& flow_model,
      const AirwayData& data, AssemblyScratch& scratch, Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    std::visit(
        [&](const auto& wall)
        {
          assemble_residual(wall, flow_model, data, scratch, residual, locally_relevant_dofs, dt);
        },
        wall_model);
  }

  void initialize_linearization(
      const WallModel& wall_model, const AirwayData& data, LinearizationTarget& target)
  {
    std::visit([&](const auto& wall) { initialize_linearization(wall, data, target); }, wall_model);
  }

  void evaluate_linearization(const WallModel& wall_model, const FlowModel& flow_model,
      const AirwayData& data, AssemblyScratch& scratch, LinearizationTarget& target,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    std::visit(
        [&](const auto& wall)
        {
          evaluate_linearization(
              wall, flow_model, data, scratch, target, locally_relevant_dofs, dt);
        },
        wall_model);
  }

  FlowState flow_state(const WallModel& wall_model, const AirwayData& data,
      AssemblyScratch& scratch, const Core::LinAlg::Vector<double>& locally_relevant_dofs)
  {
    return std::visit([&](const auto& wall)
        { return flow_state(wall, data, scratch, locally_relevant_dofs); }, wall_model);
  }

  void update_internal_state(WallModel& wall_model, const AirwayData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    std::visit(
        [&](auto& wall) { update_state(wall, data, locally_relevant_dofs, dt); }, wall_model);
  }

  void prepare_step(WallModel& wall_model, const AirwayData& data,
      const BoundaryConditions::BoundaryConditionContainer& boundary_conditions)
  {
    std::visit([&](auto& wall) { prepare(wall, data, boundary_conditions); }, wall_model);
  }

  void accept_step_inputs(WallModel& wall_model, const AirwayData& /*data*/)
  {
    std::visit([](auto& wall) { accept_inputs(wall); }, wall_model);
  }

  void end_of_timestep(WallModel& wall_model, const AirwayData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    std::visit(
        [&](auto& wall) { advance_history(wall, data, locally_relevant_dofs, dt); }, wall_model);
  }

  void append_output(const WallModel& wall_model, const AirwayData& data,
      RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity)
  {
    std::visit([&](const auto& wall) { output(wall, data, collector, verbosity); }, wall_model);
  }

  void initialize(WallModel& wall_model, const AirwayData& data,
      const ReducedLungParameters::LungTree::Airways::WallModel& parameters)
  {
    std::visit([&](auto& wall) { initialize_model(wall, data, parameters); }, wall_model);
  }
}  // namespace ReducedLung::Airways::WallMechanics

FOUR_C_NAMESPACE_CLOSE
