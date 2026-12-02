// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_airways_wall_mechanics.hpp"

#include "4C_reduced_lung_boundary_conditions.hpp"
#include "4C_reduced_lung_helpers.hpp"
#include "4C_reduced_lung_tree_linear_solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::Airways::WallMechanics
{
  namespace
  {
    void evaluate_rigid_wall_residual(Core::LinAlg::Vector<double>& target, const AirwayData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs,
        std::span<const double> resistance, std::span<const double> inertia, double dt)
    {
      auto residual_values = target.local_values_as_span();
      const auto dof_values = locally_relevant_dofs.local_values_as_span();
      const auto& local_row_id = data.local_row_id;
      const auto& lid_p1 = data.lid_p1;
      const auto& lid_p2 = data.lid_p2;
      const auto& lid_q1 = data.lid_q1;
      const auto& q1_n = data.q1_n;
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        const double q1 = dof_values[lid_q1[i]];
        double rigid_wall_residual = (dof_values[lid_p1[i]] - dof_values[lid_p2[i]] -
                                      resistance[i] * q1 - inertia[i] / dt * (q1 - q1_n[i]));
        residual_values[static_cast<std::size_t>(local_row_id[i])] = rigid_wall_residual;
      }
    }

    void evaluate_kelvin_voigt_wall_residual(Core::LinAlg::Vector<double>& target,
        const KelvinVoigtWall& kelvin_voigt_wall_model, const AirwayData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs,
        std::span<const double> resistance, std::span<const double> inertia, double dt)
    {
      auto residual_values = target.local_values_as_span();
      const auto dof_values = locally_relevant_dofs.local_values_as_span();
      const auto& local_row_id = data.local_row_id;
      const auto& lid_p1 = data.lid_p1;
      const auto& lid_p2 = data.lid_p2;
      const auto& lid_q1 = data.lid_q1;
      const auto& lid_q2 = data.lid_q2;
      const auto& p1_n = data.p1_n;
      const auto& p2_n = data.p2_n;
      const auto& q1_n = data.q1_n;
      const auto& q2_n = data.q2_n;
      const auto& viscous_resistance = kelvin_voigt_wall_model.viscous_resistance_Rvisc;
      const auto& compliance = kelvin_voigt_wall_model.compliance_C;
      const auto& external_pressure = kelvin_voigt_wall_model.external_pressure;
      const auto& external_pressure_n = kelvin_voigt_wall_model.external_pressure_n;
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        const int momentum_row = local_row_id[i];
        const int mass_row = local_row_id[i] + 1;
        const double p1 = dof_values[lid_p1[i]];
        const double p2 = dof_values[lid_p2[i]];
        const double q1 = dof_values[lid_q1[i]];
        const double q2 = dof_values[lid_q2[i]];

        double res_momentum = (p1 - p2 - (resistance[i] / 2 + inertia[i] / (2 * dt)) * (q1 + q2) +
                               inertia[i] / (2 * dt) * (q1_n[i] + q2_n[i]));
        // The wall law in rate form sees the change of the transmural pressure (p1 + p2) / 2 -
        // p_ext.
        double res_mass =
            (p1 + p2 - p1_n[i] - p2_n[i] - 2 * (external_pressure[i] - external_pressure_n[i]) -
                2 * (viscous_resistance[i] + dt / compliance[i]) * (q1 - q2) +
                2 * viscous_resistance[i] * (q1_n[i] - q2_n[i]));
        residual_values[static_cast<std::size_t>(momentum_row)] = res_momentum;
        residual_values[static_cast<std::size_t>(mass_row)] = res_mass;
      }
    }

    void evaluate_jacobian_rigid_wall(Core::LinAlg::SparseMatrix& target, AirwayData const& data,
        std::span<const double> resistance_derivative, std::span<const double> inertia_derivative,
        double dt)
    {
      [[maybe_unused]] int err;
      std::array<int, 3> column_indices;
      std::array<double, 3> values;
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        if (!target.filled())
        {
          column_indices = {data.lid_p1[i], data.lid_p2[i], data.lid_q1[i]};
          values = {1.0, -1.0, -resistance_derivative[i] - inertia_derivative[i]};
          target.insert_my_values(data.local_row_id[i], 3, values.data(), column_indices.data());
        }
        else
        {
          auto grad_q = -resistance_derivative[i] - inertia_derivative[i];
          target.replace_my_values(data.local_row_id[i], 1, &grad_q, &data.lid_q1[i]);
        }
      }
    }

    void evaluate_jacobian_kelvin_voigt_wall(Core::LinAlg::SparseMatrix& target,
        AirwayData const& data, const KelvinVoigtWall& kelvin_voigt_wall_model,
        std::span<const double> resistance_derivative_q1,
        std::span<const double> resistance_derivative_q2,
        std::span<const double> inertia_derivative_q1,
        std::span<const double> inertia_derivative_q2,
        std::span<const double> viscous_wall_resistance_derivative_q1,
        std::span<const double> viscous_wall_resistance_derivative_q2, double dt)
    {
      [[maybe_unused]] int err;
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        const int momentum_row = data.local_row_id[i];
        const int mass_row = data.local_row_id[i] + 1;

        if (!target.filled())
        {
          std::array<int, 4> column_indices;
          std::array<double, 4> values;
          column_indices = {data.lid_p1[i], data.lid_p2[i], data.lid_q1[i], data.lid_q2[i]};
          values = {1.0, -1.0, resistance_derivative_q1[i] + inertia_derivative_q1[i],
              resistance_derivative_q2[i] + inertia_derivative_q2[i]};
          target.insert_my_values(momentum_row, 4, values.data(), column_indices.data());
          values = {1.0, 1.0, viscous_wall_resistance_derivative_q1[i],
              viscous_wall_resistance_derivative_q2[i]};
          target.insert_my_values(mass_row, 4, values.data(), column_indices.data());
        }
        else
        {
          std::array<int, 2> q_column_indices{data.lid_q1[i], data.lid_q2[i]};
          std::array<double, 2> grad_q{resistance_derivative_q1[i] + inertia_derivative_q1[i],
              resistance_derivative_q2[i] + inertia_derivative_q2[i]};
          target.replace_my_values(momentum_row, 2, grad_q.data(), q_column_indices.data());
          grad_q = {
              viscous_wall_resistance_derivative_q1[i], viscous_wall_resistance_derivative_q2[i]};
          target.replace_my_values(mass_row, 2, grad_q.data(), q_column_indices.data());
        }
      }
    }

    void evaluate_tree_linearization_rigid_wall(TreeLinearSolver& target, AirwayData const& data,
        AssemblyScratch& scratch, std::span<const double> resistance_derivative,
        std::span<const double> inertia_derivative)
    {
      /* Static setup inserted pressure entries and a q placeholder; only q changes with state. The
       * q slots are resolved on first use and written directly afterwards. */
      FOUR_C_ASSERT_ALWAYS(resistance_derivative.size() == data.number_of_elements(),
          "Rigid airway tree coefficient buffer has {} entries but expected {}.",
          resistance_derivative.size(), data.number_of_elements());
      FOUR_C_ASSERT_ALWAYS(inertia_derivative.size() == data.number_of_elements(),
          "Rigid airway inertia derivative buffer has {} entries but expected {}.",
          inertia_derivative.size(), data.number_of_elements());
      scratch.momentum_q1.bind(target, data.local_row_id, data.lid_q1);
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        scratch.momentum_q1[i] = -resistance_derivative[i] - inertia_derivative[i];
      }
    }

    void evaluate_tree_linearization_kelvin_voigt_wall(TreeLinearSolver& target,
        AirwayData const& data, AssemblyScratch& scratch,
        std::span<const double> resistance_derivative_q1,
        std::span<const double> resistance_derivative_q2,
        std::span<const double> inertia_derivative_q1,
        std::span<const double> inertia_derivative_q2,
        std::span<const double> viscous_wall_resistance_derivative_q1,
        std::span<const double> viscous_wall_resistance_derivative_q2)
    {
      /* Combine derivative terms and write all dynamic q-coefficients of the momentum row and the
       * following mass row. The slots are resolved on first use and written directly afterwards.
       */
      const size_t element_count = data.number_of_elements();
      FOUR_C_ASSERT_ALWAYS(resistance_derivative_q1.size() == element_count &&
                               resistance_derivative_q2.size() == element_count &&
                               inertia_derivative_q1.size() == element_count &&
                               inertia_derivative_q2.size() == element_count &&
                               viscous_wall_resistance_derivative_q1.size() == element_count &&
                               viscous_wall_resistance_derivative_q2.size() == element_count,
          "Kelvin-Voigt airway tree coefficient buffers must all have {} entries.", element_count);

      scratch.momentum_q1.bind(target, data.local_row_id, data.lid_q1);
      scratch.momentum_q2.bind(target, data.local_row_id, data.lid_q2);
      // The mass row directly follows the momentum row.
      scratch.mass_q1.bind(target, data.local_row_id, data.lid_q1, 1);
      scratch.mass_q2.bind(target, data.local_row_id, data.lid_q2, 1);
      for (size_t i = 0; i < element_count; i++)
      {
        scratch.momentum_q1[i] = resistance_derivative_q1[i] + inertia_derivative_q1[i];
        scratch.momentum_q2[i] = resistance_derivative_q2[i] + inertia_derivative_q2[i];
        scratch.mass_q1[i] = viscous_wall_resistance_derivative_q1[i];
        scratch.mass_q2[i] = viscous_wall_resistance_derivative_q2[i];
      }
    }

    void initialize_rigid_wall_tree_linearization(TreeLinearSolver& target, const AirwayData& data)
    {
      /* Set the fixed rigid-airway row pattern once. */
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        target.set_value(data.local_row_id[i], data.lid_p1[i], 1.0);
        target.set_value(data.local_row_id[i], data.lid_p2[i], -1.0);
        target.set_value(data.local_row_id[i], data.lid_q1[i], 0.0);
      }
    }

    void initialize_kelvin_voigt_wall_tree_linearization(
        TreeLinearSolver& target, const AirwayData& data)
    {
      /* Kelvin-Voigt airways use two fixed rows; q entries are dynamic placeholders. */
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

    void evaluate_viscous_wall_resistance_derivative_kelvin_voigt(const KelvinVoigtWall& model,
        const AirwayData& data, const Core::LinAlg::Vector<double>& dofs, double dt,
        std::span<double> viscous_resistance_derivative_q1,
        std::span<double> viscous_resistance_derivative_q2)
    {
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        double dRvisc_da = -model.gamma_w[i] /
                           (2.0 * model.area[i] * std::sqrt(model.area[i]) * data.ref_length[i]);
        double da_dq1 = dt / data.ref_length[i];
        double da_dq2 = -dt / data.ref_length[i];
        double dCinv_da = -model.beta_w[i] /
                          (4.0 * model.area[i] * std::sqrt(model.area[i]) * data.ref_length[i]);
        viscous_resistance_derivative_q1[i] =
            -2 * ((dRvisc_da * da_dq1 + dt * dCinv_da * da_dq1) *
                         (dofs.local_values_as_span()[data.lid_q1[i]] -
                             dofs.local_values_as_span()[data.lid_q2[i]]) +
                     (model.viscous_resistance_Rvisc[i] + dt / model.compliance_C[i]) -
                     dRvisc_da * da_dq1 * (data.q1_n[i] - data.q2_n[i]));
        viscous_resistance_derivative_q2[i] =
            -2 * ((dRvisc_da * da_dq2 + dt * dCinv_da * da_dq2) *
                         (dofs.local_values_as_span()[data.lid_q1[i]] -
                             dofs.local_values_as_span()[data.lid_q2[i]]) -
                     (model.viscous_resistance_Rvisc[i] + dt / model.compliance_C[i]) -
                     dRvisc_da * da_dq2 * (data.q1_n[i] - data.q2_n[i]));
      }
    }

    // Rigid wall: one momentum equation per airway at the reference area.

    void assemble_residual(const RigidWall& /*wall*/, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, Core::LinAlg::Vector<double>& target,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      const size_t n = data.number_of_elements();
      FlowResistance::evaluate_resistance_rigid(
          flow_model, data, resized(scratch.resistance_q1, n));
      FlowResistance::evaluate_inertia(
          flow_model, data, data.ref_area, resized(scratch.inertia_q1, n));
      evaluate_rigid_wall_residual(
          target, data, dofs, scratch.resistance_q1, scratch.inertia_q1, dt);
    }

    /**
     * Derivatives of the rigid momentum equation with respect to q1: resistance and inertia over
     * dt, written to the q1 buffers of @p scratch.
     */
    void flow_derivatives(const RigidWall& /*wall*/, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, const Core::LinAlg::Vector<double>& dofs,
        double dt)
    {
      const size_t n = data.number_of_elements();
      FlowResistance::evaluate_resistance_derivative_rigid(
          flow_model, data, dofs, resized(scratch.resistance_q1, n));
      FlowResistance::evaluate_inertia(
          flow_model, data, data.ref_area, resized(scratch.inertia_q1, n));
      for (auto& value : scratch.inertia_q1)
      {
        value /= dt;
      }
    }

    void assemble_jacobian(const RigidWall& wall, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, Core::LinAlg::SparseMatrix& target,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      flow_derivatives(wall, flow_model, data, scratch, dofs, dt);
      evaluate_jacobian_rigid_wall(target, data, scratch.resistance_q1, scratch.inertia_q1, dt);
    }

    void initialize_tree(
        const RigidWall& /*wall*/, const AirwayData& data, TreeLinearSolver& target)
    {
      initialize_rigid_wall_tree_linearization(target, data);
    }

    void tree_linearization(const RigidWall& wall, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, TreeLinearSolver& target,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      flow_derivatives(wall, flow_model, data, scratch, dofs, dt);
      evaluate_tree_linearization_rigid_wall(
          target, data, scratch, scratch.resistance_q1, scratch.inertia_q1);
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

    // Kelvin-Voigt wall: momentum equation and mass balance of a compliant airway.

    void assemble_residual(const KelvinVoigtWall& wall, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, Core::LinAlg::Vector<double>& target,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      const size_t n = data.number_of_elements();
      FlowResistance::evaluate_resistance_kelvin_voigt(
          flow_model, data, dofs, wall.area, resized(scratch.resistance_q1, n));
      FlowResistance::evaluate_inertia(flow_model, data, wall.area, resized(scratch.inertia_q1, n));
      evaluate_kelvin_voigt_wall_residual(
          target, wall, data, dofs, scratch.resistance_q1, scratch.inertia_q1, dt);
    }

    /**
     * Derivatives of the momentum equation (resistance, inertia) and of the mass balance (wall)
     * with respect to q1 and q2, written to the buffers of @p scratch.
     */
    void flow_derivatives(const KelvinVoigtWall& wall, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, const Core::LinAlg::Vector<double>& dofs,
        double dt)
    {
      const size_t n = data.number_of_elements();
      FlowResistance::evaluate_resistance_derivative_kelvin_voigt(flow_model, data, dofs, wall.area,
          dt, resized(scratch.resistance_q1, n), resized(scratch.resistance_q2, n));
      FlowResistance::evaluate_inertia_derivative_kelvin_voigt(flow_model, data, dofs, wall.area,
          dt, resized(scratch.inertia_q1, n), resized(scratch.inertia_q2, n));
      evaluate_viscous_wall_resistance_derivative_kelvin_voigt(
          wall, data, dofs, dt, resized(scratch.wall_q1, n), resized(scratch.wall_q2, n));
    }

    void assemble_jacobian(const KelvinVoigtWall& wall, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, Core::LinAlg::SparseMatrix& target,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      flow_derivatives(wall, flow_model, data, scratch, dofs, dt);
      evaluate_jacobian_kelvin_voigt_wall(target, data, wall, scratch.resistance_q1,
          scratch.resistance_q2, scratch.inertia_q1, scratch.inertia_q2, scratch.wall_q1,
          scratch.wall_q2, dt);
    }

    void initialize_tree(
        const KelvinVoigtWall& /*wall*/, const AirwayData& data, TreeLinearSolver& target)
    {
      initialize_kelvin_voigt_wall_tree_linearization(target, data);
    }

    void tree_linearization(const KelvinVoigtWall& wall, const FlowModel& flow_model,
        const AirwayData& data, AssemblyScratch& scratch, TreeLinearSolver& target,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      flow_derivatives(wall, flow_model, data, scratch, dofs, dt);
      evaluate_tree_linearization_kelvin_voigt_wall(target, data, scratch, scratch.resistance_q1,
          scratch.resistance_q2, scratch.inertia_q1, scratch.inertia_q2, scratch.wall_q1,
          scratch.wall_q2);
    }

    void update_state(KelvinVoigtWall& wall, const AirwayData& data,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        wall.area[i] = wall.area_n[i] + dt / data.ref_length[i] *
                                            (dofs.local_values_as_span()[data.lid_q1[i]] -
                                                dofs.local_values_as_span()[data.lid_q2[i]]);
        wall.beta_w[i] =
            std::sqrt(M_PI) * wall.wall_thickness[i] * wall.wall_elasticity[i] /
            ((1 - wall.wall_poisson_ratio[i] * wall.wall_poisson_ratio[i]) * data.ref_area[i]);
        wall.gamma_w[i] = wall.beta_w[i] * wall.viscous_time_constant[i] *
                          std::tan(wall.viscous_phase_shift[i]) / (4.0 * M_PI);
        wall.compliance_C[i] = 2 * std::sqrt(wall.area[i]) * data.ref_length[i] / wall.beta_w[i];
        wall.viscous_resistance_Rvisc[i] =
            wall.gamma_w[i] / (std::sqrt(wall.area[i]) * data.ref_length[i]);
      }
    }

    void advance_history(KelvinVoigtWall& wall, const AirwayData& data,
        const Core::LinAlg::Vector<double>& dofs, double dt)
    {
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        wall.external_pressure_n[i] = wall.external_pressure[i];
        wall.area_n[i] = wall.area_n[i] + dt / data.ref_length[i] *
                                              (dofs.local_values_as_span()[data.lid_q1[i]] -
                                                  dofs.local_values_as_span()[data.lid_q2[i]]);
      }
    }

    void prepare(RigidWall& /*wall*/, const AirwayData& /*data*/,
        const BoundaryConditions::BoundaryConditionContainer& /*boundary_conditions*/,
        double /*time*/)
    {
    }

    void prepare(KelvinVoigtWall& wall, const AirwayData& data,
        const BoundaryConditions::BoundaryConditionContainer& boundary_conditions, double time)
    {
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        if (wall.external_pressure_type[i] !=
            KelvinVoigtWall::ExternalPressureType::FromBoundaryCondition)
          continue;
        // The value a terminal unit attached to the same element sees.
        wall.external_pressure[i] = BoundaryConditions::prescribed_pressure(
            boundary_conditions, wall.external_pressure_bc_id[i], data.global_element_id[i], time);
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

      // The wall starts at its reference area; the derived quantities follow from the first
      // update_internal_state().
      wall.area_n = data.ref_area;
      wall.area = data.ref_area;
      wall.beta_w.assign(n, 0.0);
      wall.gamma_w.assign(n, 0.0);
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

  void evaluate_jacobian(const WallModel& wall_model, const FlowModel& flow_model,
      const AirwayData& data, AssemblyScratch& scratch, Core::LinAlg::SparseMatrix& jacobian,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    std::visit(
        [&](const auto& wall)
        {
          assemble_jacobian(wall, flow_model, data, scratch, jacobian, locally_relevant_dofs, dt);
        },
        wall_model);
  }

  void initialize_tree_linearization(
      const WallModel& wall_model, const AirwayData& data, TreeLinearSolver& target)
  {
    std::visit([&](const auto& wall) { initialize_tree(wall, data, target); }, wall_model);
  }

  void evaluate_tree_linearization(const WallModel& wall_model, const FlowModel& flow_model,
      const AirwayData& data, AssemblyScratch& scratch, TreeLinearSolver& target,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    std::visit([&](const auto& wall)
        { tree_linearization(wall, flow_model, data, scratch, target, locally_relevant_dofs, dt); },
        wall_model);
  }

  void update_internal_state(WallModel& wall_model, const AirwayData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    std::visit(
        [&](auto& wall) { update_state(wall, data, locally_relevant_dofs, dt); }, wall_model);
  }

  void prepare_step(WallModel& wall_model, const AirwayData& data,
      const BoundaryConditions::BoundaryConditionContainer& boundary_conditions, double time)
  {
    std::visit([&](auto& wall) { prepare(wall, data, boundary_conditions, time); }, wall_model);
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
