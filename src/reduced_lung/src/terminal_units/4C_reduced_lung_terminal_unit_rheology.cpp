// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_config.hpp"

#include "4C_reduced_lung_terminal_unit_rheology.hpp"

#include "4C_reduced_lung_helpers.hpp"
#include "4C_reduced_lung_tree_linear_solver.hpp"

#include <array>
#include <span>
#include <utility>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::TerminalUnits::Rheology
{
  namespace
  {
    /**
     * Bind the coefficient slots of the block to @p target, once.
     */
    void bind(AssemblyScratch& scratch, TreeLinearSolver& target, const TerminalUnitData& data)
    {
      scratch.p1.bind(target, data.local_row_id, data.lid_p1);
      scratch.p2.bind(target, data.local_row_id, data.lid_p2);
      scratch.q.bind(target, data.local_row_id, data.lid_q);
    }

    /**
     * Assemble Kelvin-Voigt residual entries for one model block.
     */
    void assemble_residual(Core::LinAlg::Vector<double>& target,
        const KelvinVoigt& kelvin_voigt_model, const TerminalUnitData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs,
        const std::vector<double>& elastic_pressure_p_el, double /*dt*/)
    {
      auto residual_values = target.local_values_as_span();
      const auto dof_values = locally_relevant_dofs.local_values_as_span();
      const auto& local_row_id = data.local_row_id;
      const auto& lid_p1 = data.lid_p1;
      const auto& lid_p2 = data.lid_p2;
      const auto& lid_q = data.lid_q;
      const auto& viscosity = kelvin_voigt_model.viscosity_eta;
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        const double inv_v0 = data.reference_volume_context[i].inv_v0_eff;
        const double kelvin_voigt_residual =
            (dof_values[lid_p1[i]] - dof_values[lid_p2[i]] - elastic_pressure_p_el[i] -
                viscosity[i] * dof_values[lid_q[i]] * inv_v0);
        residual_values[static_cast<std::size_t>(local_row_id[i])] = kelvin_voigt_residual;
      }
    }

    /**
     * Assemble Four-element-Maxwell residual entries for one model block.
     */
    void assemble_residual(Core::LinAlg::Vector<double>& target,
        const FourElementMaxwell& four_element_maxwell_model, const TerminalUnitData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs,
        const std::vector<double>& elastic_pressure_p_el, double dt)
    {
      auto residual_values = target.local_values_as_span();
      const auto dof_values = locally_relevant_dofs.local_values_as_span();
      const auto& local_row_id = data.local_row_id;
      const auto& lid_p1 = data.lid_p1;
      const auto& lid_p2 = data.lid_p2;
      const auto& lid_q = data.lid_q;
      const auto& viscosity = four_element_maxwell_model.viscosity_eta;
      const auto& maxwell_elasticity = four_element_maxwell_model.elasticity_E_m;
      const auto& maxwell_viscosity = four_element_maxwell_model.viscosity_eta_m;
      const auto& maxwell_pressure = four_element_maxwell_model.maxwell_pressure_p_m;
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        const double inv_v0 = data.reference_volume_context[i].inv_v0_eff;
        const double four_element_maxwell_residual =
            (dof_values[lid_p1[i]] - dof_values[lid_p2[i]] - elastic_pressure_p_el[i] -
                (viscosity[i] + (maxwell_elasticity[i] * dt * maxwell_viscosity[i]) /
                                    (maxwell_elasticity[i] * dt + maxwell_viscosity[i])) *
                    inv_v0 * dof_values[lid_q[i]] -
                maxwell_viscosity[i] / (maxwell_elasticity[i] * dt + maxwell_viscosity[i]) *
                    maxwell_pressure[i]);
        residual_values[static_cast<std::size_t>(local_row_id[i])] = four_element_maxwell_residual;
      }
    }

    /**
     * Assemble Kelvin-Voigt Jacobian entries for one model block.
     */
    void assemble_jacobian(Core::LinAlg::SparseMatrix& target,
        const KelvinVoigt& kelvin_voigt_model, const TerminalUnitData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs,
        const Elasticity::ElasticPressurePartialsView& elastic_pressure_partials, const double dt)
    {
      if (!target.filled())
      {
        for (size_t i = 0; i < data.number_of_elements(); i++)
        {
          const auto& context = data.reference_volume_context[i];
          const double q = locally_relevant_dofs.local_values_as_span()[data.lid_q[i]];
          const double alpha = (-elastic_pressure_partials.dp_el_dv0[i] +
                                   kelvin_voigt_model.viscosity_eta[i] * q * context.inv_v0_eff *
                                       context.inv_v0_eff) *
                               context.dv0_dp;
          std::array<int, 3> column_indices{data.lid_p1[i], data.lid_p2[i], data.lid_q[i]};
          std::array<double, 3> values{1.0 + alpha, -1.0 - alpha,
              -elastic_pressure_partials.dp_el_dq[i] -
                  kelvin_voigt_model.viscosity_eta[i] * context.inv_v0_eff};
          target.insert_my_values(data.local_row_id[i], 3, values.data(), column_indices.data());
        }
      }
      else
      {
        for (size_t i = 0; i < data.number_of_elements(); i++)
        {
          const auto& context = data.reference_volume_context[i];
          const double q = locally_relevant_dofs.local_values_as_span()[data.lid_q[i]];
          const double alpha = (-elastic_pressure_partials.dp_el_dv0[i] +
                                   kelvin_voigt_model.viscosity_eta[i] * q * context.inv_v0_eff *
                                       context.inv_v0_eff) *
                               context.dv0_dp;
          const std::array<int, 3> column_indices{data.lid_p1[i], data.lid_p2[i], data.lid_q[i]};
          const std::array<double, 3> values{1.0 + alpha, -1.0 - alpha,
              -elastic_pressure_partials.dp_el_dq[i] -
                  kelvin_voigt_model.viscosity_eta[i] * context.inv_v0_eff};
          target.replace_my_values(data.local_row_id[i], 3, values.data(), column_indices.data());
        }
      }
    }

    /**
     * Assemble Four-element-Maxwell Jacobian entries for one model block.
     */
    void assemble_jacobian(Core::LinAlg::SparseMatrix& target,
        const FourElementMaxwell& four_element_maxwell_model, const TerminalUnitData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs,
        const Elasticity::ElasticPressurePartialsView& elastic_pressure_partials, double dt)
    {
      const auto damping_factor = [&](const size_t i)
      {
        return four_element_maxwell_model.viscosity_eta[i] +
               four_element_maxwell_model.elasticity_E_m[i] * dt *
                   four_element_maxwell_model.viscosity_eta_m[i] /
                   (four_element_maxwell_model.elasticity_E_m[i] * dt +
                       four_element_maxwell_model.viscosity_eta_m[i]);
      };
      if (!target.filled())
      {
        for (size_t i = 0; i < data.number_of_elements(); i++)
        {
          const auto& context = data.reference_volume_context[i];
          const double alpha =
              (-elastic_pressure_partials.dp_el_dv0[i] +
                  damping_factor(i) * locally_relevant_dofs.local_values_as_span()[data.lid_q[i]] *
                      context.inv_v0_eff * context.inv_v0_eff) *
              context.dv0_dp;
          std::array<int, 3> column_indices{data.lid_p1[i], data.lid_p2[i], data.lid_q[i]};
          std::array<double, 3> values{1.0 + alpha, -1.0 - alpha,
              -elastic_pressure_partials.dp_el_dq[i] - damping_factor(i) * context.inv_v0_eff};
          target.insert_my_values(data.local_row_id[i], 3, values.data(), column_indices.data());
        }
      }
      else
      {
        for (size_t i = 0; i < data.number_of_elements(); i++)
        {
          const auto& context = data.reference_volume_context[i];
          const double alpha =
              (-elastic_pressure_partials.dp_el_dv0[i] +
                  damping_factor(i) * locally_relevant_dofs.local_values_as_span()[data.lid_q[i]] *
                      context.inv_v0_eff * context.inv_v0_eff) *
              context.dv0_dp;
          const std::array<int, 3> column_indices{data.lid_p1[i], data.lid_p2[i], data.lid_q[i]};
          const std::array<double, 3> values{1.0 + alpha, -1.0 - alpha,
              -elastic_pressure_partials.dp_el_dq[i] - damping_factor(i) * context.inv_v0_eff};
          target.replace_my_values(data.local_row_id[i], 3, values.data(), column_indices.data());
        }
      }
    }

    void tree_linearization(TreeLinearSolver& target, AssemblyScratch& coefficients,
        const KelvinVoigt& kelvin_voigt_model, const TerminalUnitData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs,
        const Elasticity::ElasticPressurePartialsView& elastic_pressure_partials, double /*dt*/)
    {
      /* Static setup inserted the row pattern; recruitment can make every value state-dependent. */
      const size_t element_count = data.number_of_elements();
      const auto& viscosity = kelvin_voigt_model.viscosity_eta;
      bind(coefficients, target, data);
      for (size_t i = 0; i < element_count; i++)
      {
        const auto& context = data.reference_volume_context[i];
        const double q = locally_relevant_dofs.local_values_as_span()[data.lid_q[i]];
        const double damping = viscosity[i];
        const double alpha = (-elastic_pressure_partials.dp_el_dv0[i] +
                                 damping * q * context.inv_v0_eff * context.inv_v0_eff) *
                             context.dv0_dp;
        coefficients.p1[i] = 1.0 + alpha;
        coefficients.p2[i] = -1.0 - alpha;
        coefficients.q[i] = -elastic_pressure_partials.dp_el_dq[i] - damping * context.inv_v0_eff;
      }
    }

    void tree_linearization(TreeLinearSolver& target, AssemblyScratch& coefficients,
        const FourElementMaxwell& four_element_maxwell_model, const TerminalUnitData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs,
        const Elasticity::ElasticPressurePartialsView& elastic_pressure_partials, double dt)
    {
      /* Static setup inserted the row pattern; recruitment can make every value state-dependent. */
      const size_t element_count = data.number_of_elements();
      const auto& viscosity = four_element_maxwell_model.viscosity_eta;
      const auto& maxwell_elasticity = four_element_maxwell_model.elasticity_E_m;
      const auto& maxwell_viscosity = four_element_maxwell_model.viscosity_eta_m;
      bind(coefficients, target, data);
      for (size_t i = 0; i < element_count; i++)
      {
        const auto& context = data.reference_volume_context[i];
        const double q = locally_relevant_dofs.local_values_as_span()[data.lid_q[i]];
        const double maxwell_elasticity_dt = maxwell_elasticity[i] * dt;
        const double maxwell_branch_viscosity = maxwell_elasticity_dt * maxwell_viscosity[i] /
                                                (maxwell_elasticity_dt + maxwell_viscosity[i]);
        const double damping = viscosity[i] + maxwell_branch_viscosity;
        const double alpha = (-elastic_pressure_partials.dp_el_dv0[i] +
                                 damping * q * context.inv_v0_eff * context.inv_v0_eff) *
                             context.dv0_dp;
        coefficients.p1[i] = 1.0 + alpha;
        coefficients.p2[i] = -1.0 - alpha;
        coefficients.q[i] = -elastic_pressure_partials.dp_el_dq[i] - damping * context.inv_v0_eff;
      }
    }

    /**
     * Advance the Maxwell branch pressure to the accepted solution; Kelvin-Voigt has no history.
     */
    void advance_history(KelvinVoigt& /*model*/, const TerminalUnitData& /*data*/,
        const Core::LinAlg::Vector<double>& /*locally_relevant_dofs*/, double /*dt*/)
    {
    }

    void advance_history(FourElementMaxwell& model, const TerminalUnitData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
    {
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        const double inv_v0 = data.reference_volume_context[i].inv_v0_eff;
        model.maxwell_pressure_p_m[i] *=
            model.viscosity_eta_m[i] / (model.elasticity_E_m[i] * dt + model.viscosity_eta_m[i]);
        model.maxwell_pressure_p_m[i] +=
            model.elasticity_E_m[i] * dt * model.viscosity_eta_m[i] /
            (model.elasticity_E_m[i] * dt + model.viscosity_eta_m[i]) * inv_v0 *
            locally_relevant_dofs.local_values_as_span()[data.lid_q[i]];
      }
    }

    void output(const KelvinVoigt& /*model*/, const TerminalUnitData& /*data*/,
        RuntimeOutputCollector& /*collector*/, ReducedLungParameters::OutputVerbosity /*verbosity*/)
    {
    }

    void output(const FourElementMaxwell& model, const TerminalUnitData& data,
        RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity)
    {
      if (verbosity >= ReducedLungParameters::OutputVerbosity::high)
      {
        auto& maxwell_pressure_vec = collector.get_or_create_vector("maxwell_pressure");
        for (size_t i = 0; i < data.number_of_elements(); i++)
        {
          maxwell_pressure_vec.replace_local_value(
              data.local_element_id[i], model.maxwell_pressure_p_m[i]);
        }
      }
    }

    void initialize_model(KelvinVoigt& model, const TerminalUnitData& data,
        const ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel& parameters)
    {
      model.viscosity_eta = gather(parameters.kelvin_voigt.viscosity_kelvin_voigt_eta,
          data.global_element_id, "viscosity_kelvin_voigt_eta");
    }

    void initialize_model(FourElementMaxwell& model, const TerminalUnitData& data,
        const ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel& parameters)
    {
      const auto& ids = data.global_element_id;
      const auto& maxwell = parameters.four_element_maxwell;
      model.elasticity_E_m = gather(maxwell.elasticity_maxwell_e_m, ids, "elasticity_maxwell_e_m");
      model.viscosity_eta =
          gather(maxwell.viscosity_kelvin_voigt_eta, ids, "viscosity_kelvin_voigt_eta");
      model.viscosity_eta_m =
          gather(maxwell.viscosity_maxwell_eta_m, ids, "viscosity_maxwell_eta_m");
      model.maxwell_pressure_p_m.assign(ids.size(), 0.0);
    }
  }  // namespace

  void evaluate_residual(const RheologicalModel& rheological_model,
      ElasticityModel& elasticity_model, const TerminalUnitData& data,
      Core::LinAlg::Vector<double>& residual,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    const auto& elastic_pressure =
        Elasticity::evaluate_elastic_pressure(elasticity_model, data, locally_relevant_dofs, dt);
    std::visit([&](const auto& model)
        { assemble_residual(residual, model, data, locally_relevant_dofs, elastic_pressure, dt); },
        rheological_model);
  }

  void evaluate_jacobian(const RheologicalModel& rheological_model,
      ElasticityModel& elasticity_model, const TerminalUnitData& data,
      Core::LinAlg::SparseMatrix& jacobian,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    const auto partials = Elasticity::evaluate_elastic_pressure_partials(
        elasticity_model, data, locally_relevant_dofs, dt);
    std::visit([&](const auto& model)
        { assemble_jacobian(jacobian, model, data, locally_relevant_dofs, partials, dt); },
        rheological_model);
  }

  void initialize_tree_linearization(const TerminalUnitData& data, TreeLinearSolver& target)
  {
    for (size_t i = 0; i < data.number_of_elements(); ++i)
    {
      target.set_value(data.local_row_id[i], data.lid_p1[i], 1.0);
      target.set_value(data.local_row_id[i], data.lid_p2[i], -1.0);
      target.set_value(data.local_row_id[i], data.lid_q[i], 0.0);
    }
  }

  void evaluate_tree_linearization(const RheologicalModel& rheological_model,
      ElasticityModel& elasticity_model, const TerminalUnitData& data, AssemblyScratch& scratch,
      TreeLinearSolver& target, const Core::LinAlg::Vector<double>& locally_relevant_dofs,
      double dt)
  {
    const auto partials = Elasticity::evaluate_elastic_pressure_partials(
        elasticity_model, data, locally_relevant_dofs, dt);
    std::visit([&](const auto& model)
        { tree_linearization(target, scratch, model, data, locally_relevant_dofs, partials, dt); },
        rheological_model);
  }

  void end_of_timestep(RheologicalModel& rheological_model, const TerminalUnitData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, double dt)
  {
    std::visit([&](auto& model) { advance_history(model, data, locally_relevant_dofs, dt); },
        rheological_model);
  }

  void append_output(const RheologicalModel& rheological_model, const TerminalUnitData& data,
      RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity)
  {
    std::visit(
        [&](const auto& model) { output(model, data, collector, verbosity); }, rheological_model);
  }

  void initialize(RheologicalModel& rheological_model, const TerminalUnitData& data,
      const ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel& parameters)
  {
    std::visit([&](auto& model) { initialize_model(model, data, parameters); }, rheological_model);
  }
}  // namespace ReducedLung::TerminalUnits::Rheology

FOUR_C_NAMESPACE_CLOSE
