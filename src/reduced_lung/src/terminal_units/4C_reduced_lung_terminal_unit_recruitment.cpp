// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_config.hpp"

#include "4C_reduced_lung_terminal_unit_recruitment.hpp"

#include "4C_reduced_lung_helpers.hpp"
#include "4C_utils_exceptions.hpp"

#include <cmath>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::TerminalUnits::Recruitment
{
  namespace
  {
    /**
     * Quasi-static recruitment target of one element and its transpulmonary-pressure derivative.
     */
    struct TargetContext
    {
      double v0_target = 0.0;
      double dv0_target_dp = 0.0;
    };

    /**
     * Transpulmonary pressure across one terminal unit.
     */
    [[nodiscard]] double transpulmonary_pressure(const TerminalUnitData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs, const size_t element_index)
    {
      return locally_relevant_dofs.local_values_as_span()[data.lid_p1[element_index]] -
             locally_relevant_dofs.local_values_as_span()[data.lid_p2[element_index]];
    }

    /**
     * Reference volume after the time law, and its transpulmonary-pressure derivative.
     */
    struct RelaxedReferenceVolume
    {
      double v0 = 0.0;
      double dv0_dp = 0.0;
    };

    /**
     * Evaluate the piecewise-linear pressure law on the active hysteresis branch.
     */
    [[nodiscard]] TargetContext evaluate_linear_pressure_law(const LinearPressureLaw& pressure_law,
        const size_t element_index, const double transpulmonary_pressure_p_tp)
    {
      const double v0_min = pressure_law.v0_min[element_index];
      const double v0_max = pressure_law.v0_max[element_index];
      const double p_min = pressure_law.active_path_n[element_index] == HysteresisPath::Opening
                               ? pressure_law.p_opening_min[element_index]
                               : pressure_law.p_closing_min[element_index];
      const double p_max = p_min + pressure_law.delta_p_minmax[element_index];

      if (transpulmonary_pressure_p_tp <= p_min) return {.v0_target = v0_min, .dv0_target_dp = 0.0};
      if (transpulmonary_pressure_p_tp >= p_max) return {.v0_target = v0_max, .dv0_target_dp = 0.0};

      const double slope = (v0_max - v0_min) / pressure_law.delta_p_minmax[element_index];
      return {.v0_target = v0_min + (transpulmonary_pressure_p_tp - p_min) * slope,
          .dv0_target_dp = slope};
    }

    /**
     * Relax the reference volume of the last converged step towards the quasi-static target.
     *
     * Composes with any pressure law: it only sees the target and the state it relaxes from.
     */
    [[nodiscard]] RelaxedReferenceVolume apply_time_law(const TimeLaw& time_law,
        const size_t element_index, const TargetContext& target, const double v0_n, const double dt)
    {
      switch (time_law.type[element_index])
      {
        case TimeLawType::None:
          return {.v0 = target.v0_target, .dv0_dp = target.dv0_target_dp};
        case TimeLawType::ExponentialRelaxation:
        {
          const double relaxation = std::exp(-dt / time_law.tau[element_index]);
          return {.v0 = relaxation * v0_n + (1.0 - relaxation) * target.v0_target,
              .dv0_dp = (1.0 - relaxation) * target.dv0_target_dp};
        }
      }
      FOUR_C_THROW("Unknown recruitment time-law type enum value.");
    }

    /**
     * Reference volume of the new time step and its transpulmonary-pressure derivative: the
     * pressure law target, relaxed by the time law and kept inside [v0_min, v0_max].
     *
     * The derivative vanishes on the clamped branches, where the reference volume no longer
     * responds to pressure.
     */
    [[nodiscard]] ReferenceVolumeContext evaluate_recruitment_law(const TerminalUnitData& data,
        const LinearPressureRecruitment& recruitment_model,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs, const size_t element_index,
        const double dt, TargetContext& target)
    {
      target = evaluate_linear_pressure_law(recruitment_model.pressure_law, element_index,
          transpulmonary_pressure(data, locally_relevant_dofs, element_index));
      const RelaxedReferenceVolume relaxed = apply_time_law(recruitment_model.time_law,
          element_index, target, recruitment_model.v0_n[element_index], dt);

      const double v0_min = recruitment_model.pressure_law.v0_min[element_index];
      const double v0_max = recruitment_model.pressure_law.v0_max[element_index];
      if (relaxed.v0 <= v0_min) return make_reference_volume_context(v0_min, 0.0);
      if (relaxed.v0 >= v0_max) return make_reference_volume_context(v0_max, 0.0);
      return make_reference_volume_context(relaxed.v0, relaxed.dv0_dp);
    }

    /**
     * Effective reference volume of one recruiting element and its pressure derivatives.
     *
     * The frozen linearization keeps the reference volume at the last converged value and drops
     * its pressure dependence from the Jacobian; the coupled one lets Newton see the law.
     */
    [[nodiscard]] ReferenceVolumeContext evaluate_reference_volume_context(
        const TerminalUnitData& data, const LinearPressureRecruitment& recruitment_model,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs, const size_t element_index,
        const double dt)
    {
      if (recruitment_model.reference_volume_linearization[element_index] ==
          ReferenceVolumeLinearization::Frozen)
      {
        return make_reference_volume_context(recruitment_model.v0_n[element_index], 0.0);
      }

      TargetContext target;
      return evaluate_recruitment_law(
          data, recruitment_model, locally_relevant_dofs, element_index, dt, target);
    }

    /**
     * Switch the hysteresis branch once an element is almost fully recruited or derecruited.
     */
    [[nodiscard]] HysteresisPath maybe_switch_path(const HysteresisPath active_path,
        const double v0_next, const double v0_min, const double v0_max,
        const double epsilon_v0_switch)
    {
      const double v0_range = v0_max - v0_min;
      const double full_closed_threshold = v0_min + epsilon_v0_switch * v0_range;
      const double full_open_threshold = v0_max - epsilon_v0_switch * v0_range;

      if (active_path == HysteresisPath::Opening && v0_next >= full_open_threshold)
      {
        return HysteresisPath::Closing;
      }
      if (active_path == HysteresisPath::Closing && v0_next <= full_closed_threshold)
      {
        return HysteresisPath::Opening;
      }
      return active_path;
    }

    /**
     * Check the linear-pressure recruitment input parameters of one element for consistency.
     */
    void validate_linear_pressure_parameters(const TimeLawType time_law_type, const double v0_min,
        const double v0_max, const double v0, const double p_closing_min,
        const double p_opening_min, const double delta_p_minmax, const double epsilon_v0_switch,
        const double tau, const int global_element_id)
    {
      FOUR_C_ASSERT_ALWAYS(v0_min > 0.0,
          "Terminal unit {}: recruitment parameter 'v0_min' must be > 0.", global_element_id);
      FOUR_C_ASSERT_ALWAYS(v0_max > v0_min,
          "Terminal unit {}: recruitment parameter 'v0_max' must be > 'v0_min'.",
          global_element_id);
      FOUR_C_ASSERT_ALWAYS(v0 >= v0_min && v0 <= v0_max,
          "Terminal unit {}: reference volume 'v0' = {} must be in the recruitment range "
          "[v0_min, v0_max] = [{}, {}].",
          global_element_id, v0, v0_min, v0_max);
      FOUR_C_ASSERT_ALWAYS(delta_p_minmax > 0.0,
          "Terminal unit {}: recruitment parameter 'delta_p_minmax' must be > 0.",
          global_element_id);
      FOUR_C_ASSERT_ALWAYS(p_opening_min >= p_closing_min,
          "Terminal unit {}: recruitment parameter 'p_opening_min' must be >= 'p_closing_min'.",
          global_element_id);
      FOUR_C_ASSERT_ALWAYS(epsilon_v0_switch >= 0.0 && epsilon_v0_switch < 0.5,
          "Terminal unit {}: recruitment parameter 'epsilon_v0_switch' must be in [0, 0.5).",
          global_element_id);
      FOUR_C_ASSERT_ALWAYS(time_law_type != TimeLawType::ExponentialRelaxation || tau > 0.0,
          "Terminal unit {}: recruitment parameter 'tau' must be > 0 for exponential relaxation "
          "time law.",
          global_element_id);
    }

    void update_state(const NoRecruitment& model, TerminalUnitData& data,
        const Core::LinAlg::Vector<double>& /*locally_relevant_dofs*/, double /*dt*/)
    {
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        data.reference_volume_context[i] = make_reference_volume_context(model.v0[i], 0.0);
      }
    }

    void update_state(const LinearPressureRecruitment& model, TerminalUnitData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs, const double dt)
    {
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        data.reference_volume_context[i] =
            evaluate_reference_volume_context(data, model, locally_relevant_dofs, i, dt);
      }
    }

    void advance_history(NoRecruitment& /*model*/, const TerminalUnitData& /*data*/,
        const Core::LinAlg::Vector<double>& /*locally_relevant_dofs*/, double /*dt*/)
    {
      // The reference volume is constant; there is no state to advance.
    }

    void advance_history(LinearPressureRecruitment& model, const TerminalUnitData& data,
        const Core::LinAlg::Vector<double>& locally_relevant_dofs, const double dt)
    {
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        TargetContext target;
        // The state advance always follows the coupled law; the linearization mode only decides
        // whether Newton is told about the pressure dependence on the way there.
        const double v0_next =
            evaluate_recruitment_law(data, model, locally_relevant_dofs, i, dt, target).v0_eff;

        // The law reads the state of the last converged step, so overwrite it afterwards.
        model.v0_target[i] = target.v0_target;
        model.pressure_law.active_path_n[i] = maybe_switch_path(model.pressure_law.active_path_n[i],
            v0_next, model.pressure_law.v0_min[i], model.pressure_law.v0_max[i],
            model.pressure_law.epsilon_v0_switch[i]);
        model.v0_n[i] = v0_next;
      }
    }

    void output(const NoRecruitment& /*model*/, const TerminalUnitData& /*data*/,
        RuntimeOutputCollector& /*collector*/, ReducedLungParameters::OutputVerbosity /*verbosity*/)
    {
    }

    void output(const LinearPressureRecruitment& model, const TerminalUnitData& data,
        RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity)
    {
      if (verbosity < ReducedLungParameters::OutputVerbosity::high) return;

      auto& v0_target = collector.get_or_create_vector("v0_target");
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        v0_target.replace_local_value(data.local_element_id[i], model.v0_target[i]);
      }
    }

    void initialize_model(NoRecruitment& model, const TerminalUnitData& data,
        const std::vector<double>& v0,
        const ReducedLungParameters::LungTree::TerminalUnits::RecruitmentModel& parameters)
    {
      for (const int global_element_id : data.global_element_id)
      {
        if (parameters.time_law_type.at(global_element_id, "time_law_type") != TimeLawType::None)
        {
          FOUR_C_THROW("Terminal unit {}: recruitment time law requires an active pressure law.",
              global_element_id);
        }
      }
      model.v0 = v0;
    }

    void initialize_model(LinearPressureRecruitment& model, const TerminalUnitData& data,
        const std::vector<double>& v0,
        const ReducedLungParameters::LungTree::TerminalUnits::RecruitmentModel& parameters)
    {
      const auto& ids = data.global_element_id;
      const auto& linear_pressure = parameters.linear_pressure;
      auto& pressure_law = model.pressure_law;
      model.time_law.type = gather(parameters.time_law_type, ids, "time_law_type");
      model.reference_volume_linearization =
          gather(parameters.reference_volume_linearization, ids, "reference_volume_linearization");
      pressure_law.active_path_n = gather(linear_pressure.initial_path, ids, "initial_path");
      pressure_law.v0_min = gather(linear_pressure.v0_min, ids, "v0_min");
      pressure_law.v0_max = gather(linear_pressure.v0_max, ids, "v0_max");
      pressure_law.p_closing_min = gather(linear_pressure.p_closing_min, ids, "p_closing_min");
      pressure_law.p_opening_min = gather(linear_pressure.p_opening_min, ids, "p_opening_min");
      pressure_law.delta_p_minmax = gather(linear_pressure.delta_p_minmax, ids, "delta_p_minmax");
      pressure_law.epsilon_v0_switch =
          gather(linear_pressure.epsilon_v0_switch, ids, "epsilon_v0_switch");

      // tau is only required for elements on the exponential relaxation time law.
      model.time_law.tau.assign(ids.size(), 0.0);
      for (size_t i = 0; i < ids.size(); ++i)
      {
        if (model.time_law.type[i] == TimeLawType::ExponentialRelaxation)
        {
          model.time_law.tau[i] = parameters.exponential_relaxation.tau.at(ids[i], "tau");
        }
        validate_linear_pressure_parameters(model.time_law.type[i], pressure_law.v0_min[i],
            pressure_law.v0_max[i], v0[i], pressure_law.p_closing_min[i],
            pressure_law.p_opening_min[i], pressure_law.delta_p_minmax[i],
            pressure_law.epsilon_v0_switch[i], model.time_law.tau[i], ids[i]);
      }

      model.v0_n = v0;
      model.v0_target = v0;
    }
  }  // namespace

  double reference_volume_n(const RecruitmentModel& recruitment_model, const size_t element_index)
  {
    return std::visit(
        [&](const auto& model) -> double
        {
          using ModelType = std::decay_t<decltype(model)>;
          if constexpr (std::is_same_v<ModelType, NoRecruitment>)
          {
            return model.v0[element_index];
          }
          else
          {
            return model.v0_n[element_index];
          }
        },
        recruitment_model);
  }

  void update_internal_state(const RecruitmentModel& recruitment_model, TerminalUnitData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, const double dt)
  {
    std::visit([&](const auto& model) { update_state(model, data, locally_relevant_dofs, dt); },
        recruitment_model);
  }

  void end_of_timestep(RecruitmentModel& recruitment_model, const TerminalUnitData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, const double dt)
  {
    std::visit([&](auto& model) { advance_history(model, data, locally_relevant_dofs, dt); },
        recruitment_model);
  }

  void append_output(const RecruitmentModel& recruitment_model, const TerminalUnitData& data,
      RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity)
  {
    std::visit(
        [&](const auto& model) { output(model, data, collector, verbosity); }, recruitment_model);
  }

  void initialize(RecruitmentModel& recruitment_model, const TerminalUnitData& data,
      const std::vector<double>& v0,
      const ReducedLungParameters::LungTree::TerminalUnits::RecruitmentModel& parameters)
  {
    std::visit(
        [&](auto& model) { initialize_model(model, data, v0, parameters); }, recruitment_model);
  }
}  // namespace ReducedLung::TerminalUnits::Recruitment

FOUR_C_NAMESPACE_CLOSE
