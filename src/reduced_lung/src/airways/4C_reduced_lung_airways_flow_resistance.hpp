// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_AIRWAYS_FLOW_RESISTANCE_HPP
#define FOUR_C_REDUCED_LUNG_AIRWAYS_FLOW_RESISTANCE_HPP

#include "4C_config.hpp"

#include "4C_reduced_lung_airways_common.hpp"
#include "4C_reduced_lung_input.hpp"
#include "4C_utils_exceptions.hpp"

#include <span>
#include <utility>
#include <variant>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::Airways
{
  /**
   * @brief Linear resistive airway flow model data.
   */
  struct LinearResistive
  {
    //! Flow equations per airway element.
    static constexpr int n_state_equations = 1;

    std::vector<bool> has_inertia;
  };

  /**
   * @brief Nonlinear resistive airway flow model data. Model of van Ertbruggen (2004).
   */
  struct NonLinearResistive
  {
    //! Flow equations per airway element.
    static constexpr int n_state_equations = 1;

    std::vector<double> turbulence_factor_gamma;
    std::vector<bool> has_inertia;
    std::vector<double> k_turb;
  };

  /**
   * @brief Variant containing all supported airway flow resistance models.
   */
  using FlowModel = std::variant<LinearResistive, NonLinearResistive>;
}  // namespace ReducedLung::Airways

namespace ReducedLung::Airways::FlowResistance
{
  /**
   * @brief Enum type used in reduced-lung input for airway flow-model selection.
   */
  using FlowModelType = ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType;

  /**
   * @brief Readable name for airway flow-model enum values.
   */
  inline const char* flow_model_name(const FlowModelType flow_model_type)
  {
    switch (flow_model_type)
    {
      case FlowModelType::Linear:
        return "Linear";
      case FlowModelType::NonLinear:
        return "NonLinear";
    }
    FOUR_C_THROW("Unknown airway flow model type enum value.");
  }

  /**
   * @brief Dispatch a flow-model enum value to its concrete C++ model type.
   */
  template <typename Callable>
  void dispatch_flow_model_type(const FlowModelType flow_model_type, Callable&& callable)
  {
    switch (flow_model_type)
    {
      case FlowModelType::Linear:
        std::forward<Callable>(callable).template operator()<LinearResistive>();
        return;
      case FlowModelType::NonLinear:
        std::forward<Callable>(callable).template operator()<NonLinearResistive>();
        return;
    }
    FOUR_C_THROW("Unknown airway flow model type enum value.");
  }

  /*
   * The flow model provides the resistance and inertia of the momentum equation. Which form is
   * needed depends on the wall: a rigid airway has one flow q1 and its reference area, a compliant
   * airway has an inflow q1, an outflow q2 and its current area. All results are written to
   * caller-owned buffers with one entry per element of the block.
   */

  /**
   * @brief Resistance of rigid airways at their reference area.
   */
  void evaluate_resistance_rigid(
      const FlowModel& flow_model, const AirwayData& data, std::span<double> resistance);

  /**
   * @brief Derivative of resistance times flow with respect to q1 for rigid airways.
   */
  void evaluate_resistance_derivative_rigid(const FlowModel& flow_model, const AirwayData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs,
      std::span<double> resistance_derivative);

  /**
   * @brief Resistance of compliant airways at the current @p area.
   */
  void evaluate_resistance_kelvin_voigt(const FlowModel& flow_model, const AirwayData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, const std::vector<double>& area,
      std::span<double> resistance);

  /**
   * @brief Derivatives of the resistance term of the compliant momentum equation with respect to
   * q1 and q2, including the change of the area with the flow over the time step @p dt.
   */
  void evaluate_resistance_derivative_kelvin_voigt(const FlowModel& flow_model,
      const AirwayData& data, const Core::LinAlg::Vector<double>& locally_relevant_dofs,
      const std::vector<double>& area, double dt, std::span<double> resistance_derivative_q1,
      std::span<double> resistance_derivative_q2);

  /**
   * @brief Inertance at the given @p area; zero for elements without inertia.
   */
  void evaluate_inertia(const FlowModel& flow_model, const AirwayData& data,
      const std::vector<double>& area, std::span<double> inertia);

  /**
   * @brief Derivatives of the inertia term of the compliant momentum equation with respect to q1
   * and q2.
   */
  void evaluate_inertia_derivative_kelvin_voigt(const FlowModel& flow_model, const AirwayData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs, const std::vector<double>& area,
      double dt, std::span<double> inertia_derivative_q1, std::span<double> inertia_derivative_q2);

  /**
   * @brief Update flow-dependent model state, e.g. the turbulence factor, from the current dofs.
   */
  void update_internal_state(FlowModel& flow_model, const AirwayData& data,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs);

  /**
   * @brief Append the runtime output of the flow model.
   */
  void append_output(const FlowModel& flow_model, const AirwayData& data,
      RuntimeOutputCollector& collector, ReducedLungParameters::OutputVerbosity verbosity);

  /**
   * @brief Read the parameters of all elements of the block from the input and initialize the
   * model state.
   */
  void initialize(FlowModel& flow_model, const AirwayData& data,
      const ReducedLungParameters::LungTree::Airways::FlowModel& parameters);
}  // namespace ReducedLung::Airways::FlowResistance

FOUR_C_NAMESPACE_CLOSE

#endif
