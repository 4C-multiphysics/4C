// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_airways_flow_resistance.hpp"

#include "4C_reduced_lung_helpers.hpp"

#include <cmath>
#include <numbers>
#include <span>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::Airways::FlowResistance
{
  namespace
  {
    void assert_output_size(std::span<double> output, size_t expected_size, const char* name)
    {
      FOUR_C_ASSERT_ALWAYS(output.size() == expected_size,
          "{} output has {} entries but expected {}.", name, output.size(), expected_size);
    }

    void assert_state_size(const AirwayData& data, const FlowState& state)
    {
      const size_t n = data.number_of_elements();
      FOUR_C_ASSERT_ALWAYS(state.area.size() == n && state.q1.size() == n && state.q2.size() == n,
          "Airway flow state must have {} entries per field.", n);
    }

    void evaluate_poiseuille_resistance(
        const AirwayData& data, std::span<const double> area, std::span<double> result)
    {
      assert_output_size(result, data.number_of_elements(), "Poiseuille resistance");

      const double resistance_factor =
          8.0 * std::numbers::pi * data.air_properties.dynamic_viscosity;
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        const double area_i = area[i];
        result[i] = resistance_factor * data.ref_length[i] / (area_i * area_i);
      }
    }

    double poiseuille_resistance(const AirwayData& data, double area, size_t i)
    {
      return 8 * std::numbers::pi * data.air_properties.dynamic_viscosity * data.ref_length[i] /
             (area * area);
    }

    //! Which elements of the block include inertia; every flow model has this flag.
    const std::vector<bool>& inertia_flags(const FlowModel& flow_model)
    {
      return std::visit([](const auto& model) -> const std::vector<bool>&
          { return model.has_inertia; }, flow_model);
    }

    // Linear resistive: Poiseuille resistance of the current area.

    void compute_resistance(const LinearResistive& /*model*/, const AirwayData& data,
        const FlowState& state, std::span<double> resistance)
    {
      evaluate_poiseuille_resistance(data, state.area, resistance);
    }

    void compute_resistance_partials(const LinearResistive& /*model*/, const AirwayData& data,
        const FlowState& state, std::span<double> resistance, std::span<double> d_area,
        std::span<double> d_q1, std::span<double> d_q2)
    {
      const double poiseuille_area_derivative_factor =
          -16.0 * std::numbers::pi * data.air_properties.dynamic_viscosity;
      evaluate_poiseuille_resistance(data, state.area, resistance);
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        const double area = state.area[i];
        d_area[i] = poiseuille_area_derivative_factor * data.ref_length[i] / (area * area * area);
        d_q1[i] = 0.0;
        d_q2[i] = 0.0;
      }
    }

    // Nonlinear resistive: Poiseuille resistance scaled by the turbulence factor k, plus the
    // convective pressure loss of a flow that changes along the airway.

    void compute_resistance(const NonLinearResistive& model, const AirwayData& data,
        const FlowState& state, std::span<double> resistance)
    {
      assert_output_size(resistance, data.number_of_elements(), "Flow resistance");
      for (size_t i = 0; i < data.number_of_elements(); ++i)
      {
        const double area = state.area[i];
        const double alpha = 4.0 * model.k_turb[i] / (4.0 * model.k_turb[i] - 1.0);
        resistance[i] =
            poiseuille_resistance(data, area, i) * model.k_turb[i] +
            2 * data.air_properties.density * alpha / (area * area) * (state.q2[i] - state.q1[i]);
      }
    }

    void compute_resistance_partials(const NonLinearResistive& model, const AirwayData& data,
        const FlowState& state, std::span<double> resistance, std::span<double> d_area,
        std::span<double> d_q1, std::span<double> d_q2)
    {
      const double dynamic_viscosity = data.air_properties.dynamic_viscosity;
      const double density = data.air_properties.density;
      const double poiseuille_factor = 8.0 * std::numbers::pi * dynamic_viscosity;
      const double poiseuille_area_derivative_factor = -16.0 * std::numbers::pi * dynamic_viscosity;
      const double turbulence_factor_base = density / (2.0 * std::numbers::pi * dynamic_viscosity);
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        const double ref_length = data.ref_length[i];
        const double area = state.area[i];
        const double area_squared = area * area;
        const double area_cubed = area_squared * area;
        const double k_turb = model.k_turb[i];
        const double q_sum = state.q1[i] + state.q2[i];
        const double q_difference = state.q2[i] - state.q1[i];
        const double poiseuille_resistance = poiseuille_factor * ref_length / area_squared;
        const double dRp_da = poiseuille_area_derivative_factor * ref_length / area_cubed;

        // k depends on the mean flow (q1 + q2) / 2, so its derivative is the same for q1 and q2.
        double dk_dq = 0.0;
        if (k_turb > 1.0)
        {
          const double abs_q_sum = std::abs(q_sum);
          dk_dq = model.turbulence_factor_gamma[i] *
                  std::sqrt(turbulence_factor_base / ref_length) * q_sum /
                  (abs_q_sum * std::sqrt(abs_q_sum));
        }
        const double alpha_denominator = 4.0 * k_turb - 1.0;
        const double dalpha_dk = -4.0 / (alpha_denominator * alpha_denominator);
        const double alpha = 4.0 * k_turb / alpha_denominator;
        const double convective_factor = 2.0 * density * alpha / area_squared;
        const double d_convective_dk = 2.0 * density * q_difference / area_squared * dalpha_dk;

        resistance[i] = poiseuille_resistance * k_turb + convective_factor * q_difference;
        d_area[i] = dRp_da * k_turb - 4.0 * density * alpha / area_cubed * q_difference;
        d_q1[i] = (poiseuille_resistance + d_convective_dk) * dk_dq - convective_factor;
        d_q2[i] = (poiseuille_resistance + d_convective_dk) * dk_dq + convective_factor;
      }
    }

    // Model state.

    void update_state(
        const LinearResistive& /*model*/, const AirwayData& /*data*/, const FlowState& /*state*/)
    {
    }

    void update_state(NonLinearResistive& model, const AirwayData& data, const FlowState& state)
    {
      for (size_t i = 0; i < data.number_of_elements(); i++)
      {
        const double q_characteristic = 0.5 * std::abs(state.q1[i] + state.q2[i]);
        model.k_turb[i] =
            model.turbulence_factor_gamma[i] *
            std::sqrt((4 * data.air_properties.density) /
                      (M_PI * data.air_properties.dynamic_viscosity * data.ref_length[i]) *
                      q_characteristic);
        if (model.k_turb[i] < 1.0) model.k_turb[i] = 1.0;
      }
    }

    void output(const LinearResistive& /*model*/, const AirwayData& /*data*/,
        RuntimeOutputCollector& /*collector*/, ReducedLungParameters::OutputVerbosity /*verbosity*/)
    {
    }

    void output(const NonLinearResistive& model, const AirwayData& data,
        RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity)
    {
      if (verbosity >= ReducedLungParameters::OutputVerbosity::high)
      {
        auto& k_turb = collector.get_or_create_vector("flow_k_turb");
        for (size_t i = 0; i < data.number_of_elements(); ++i)
        {
          k_turb.replace_local_value(data.local_element_id[i], model.k_turb[i]);
        }
      }
    }

    void initialize_model(LinearResistive& model, const AirwayData& data,
        const ReducedLungParameters::LungTree::Airways::FlowModel& parameters)
    {
      model.has_inertia =
          gather(parameters.include_inertia, data.global_element_id, "include_inertia");
    }

    void initialize_model(NonLinearResistive& model, const AirwayData& data,
        const ReducedLungParameters::LungTree::Airways::FlowModel& parameters)
    {
      model.turbulence_factor_gamma =
          gather(parameters.resistance_model.non_linear.turbulence_factor_gamma,
              data.global_element_id, "turbulence_factor_gamma");
      model.has_inertia =
          gather(parameters.include_inertia, data.global_element_id, "include_inertia");
      model.k_turb.assign(data.number_of_elements(), 1.0);
    }
  }  // namespace

  void evaluate_resistance(const FlowModel& flow_model, const AirwayData& data,
      const FlowState& state, std::span<double> resistance)
  {
    assert_state_size(data, state);
    std::visit(
        [&](const auto& model) { compute_resistance(model, data, state, resistance); }, flow_model);
  }

  void evaluate_resistance_partials(const FlowModel& flow_model, const AirwayData& data,
      const FlowState& state, std::span<double> resistance, std::span<double> resistance_d_area,
      std::span<double> resistance_d_q1, std::span<double> resistance_d_q2)
  {
    assert_state_size(data, state);
    const size_t n = data.number_of_elements();
    assert_output_size(resistance, n, "Flow resistance");
    assert_output_size(resistance_d_area, n, "Flow-resistance area derivative");
    assert_output_size(resistance_d_q1, n, "Flow-resistance q1 derivative");
    assert_output_size(resistance_d_q2, n, "Flow-resistance q2 derivative");
    std::visit(
        [&](const auto& model)
        {
          compute_resistance_partials(
              model, data, state, resistance, resistance_d_area, resistance_d_q1, resistance_d_q2);
        },
        flow_model);
  }

  void evaluate_inertia(const FlowModel& flow_model, const AirwayData& data,
      std::span<const double> area, std::span<double> inertia)
  {
    FOUR_C_ASSERT_ALWAYS(area.size() == data.number_of_elements(),
        "Airway area has {} entries but expected {}.", area.size(), data.number_of_elements());
    assert_output_size(inertia, data.number_of_elements(), "Inertia");
    const std::vector<bool>& has_inertia = inertia_flags(flow_model);
    for (size_t i = 0; i < data.number_of_elements(); ++i)
    {
      inertia[i] = 0.0;
      if (i < has_inertia.size() && has_inertia[i])
      {
        inertia[i] = data.air_properties.density * data.ref_length[i] / area[i];
      }
    }
  }

  void evaluate_inertia_partials(const FlowModel& flow_model, const AirwayData& data,
      std::span<const double> area, std::span<double> inertia, std::span<double> inertia_d_area)
  {
    evaluate_inertia(flow_model, data, area, inertia);
    assert_output_size(inertia_d_area, data.number_of_elements(), "Inertia area derivative");
    const std::vector<bool>& has_inertia = inertia_flags(flow_model);
    for (size_t i = 0; i < data.number_of_elements(); ++i)
    {
      inertia_d_area[i] = 0.0;
      if (i < has_inertia.size() && has_inertia[i])
      {
        inertia_d_area[i] = -data.air_properties.density * data.ref_length[i] / (area[i] * area[i]);
      }
    }
  }

  void update_internal_state(FlowModel& flow_model, const AirwayData& data, const FlowState& state)
  {
    assert_state_size(data, state);
    std::visit([&](auto& model) { update_state(model, data, state); }, flow_model);
  }

  void append_output(const FlowModel& flow_model, const AirwayData& data,
      RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity)
  {
    std::visit([&](const auto& model) { output(model, data, collector, verbosity); }, flow_model);
  }

  void initialize(FlowModel& flow_model, const AirwayData& data,
      const ReducedLungParameters::LungTree::Airways::FlowModel& parameters)
  {
    std::visit([&](auto& model) { initialize_model(model, data, parameters); }, flow_model);
  }
}  // namespace ReducedLung::Airways::FlowResistance

FOUR_C_NAMESPACE_CLOSE
