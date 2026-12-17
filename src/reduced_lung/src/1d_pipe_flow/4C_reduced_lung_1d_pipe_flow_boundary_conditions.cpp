// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_1d_pipe_flow_boundary_conditions.hpp"

#include "4C_utils_exceptions.hpp"
#include "4C_utils_function_manager.hpp"
#include "4C_utils_local_newton.hpp"

#include <cmath>
#include <numbers>
#include <ranges>
#include <set>
#include <tuple>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  namespace
  {
    /// Combines several lambdas into one overload set for std::visit.
    template <typename... Ts>
    struct Overloaded : Ts...
    {
      using Ts::operator()...;
    };
  }  // namespace

  std::unordered_map<int, NodeCondition> make_node_conditions(
      const Parameters::BoundaryConditions& boundary_conditions,
      const Core::Utils::FunctionManager& function_manager, const BoundaryNodes& bc_nodes)
  {
    std::unordered_map<int, NodeCondition> node_conditions;
    std::set<int> definition_ids;

    const auto assign = [&](const int id, const NodeCondition& condition)
    {
      const bool is_new_id = definition_ids.insert(id).second;
      FOUR_C_ASSERT_ALWAYS(
          is_new_id, "Boundary condition definition id {} is defined more than once.", id);

      const auto nodes_it = bc_nodes.find(id);
      FOUR_C_ASSERT_ALWAYS(nodes_it != bc_nodes.end(),
          "Boundary condition definition {} is not used by any node of the mesh. Assign it by "
          "setting 'bc_id' to {} on the respective nodes.",
          id, id);
      for (const int node : nodes_it->second)
      {
        node_conditions.emplace(node, condition);
      }
    };

    for (const auto& [id, function_id] : boundary_conditions.flow)
    {
      assign(id, {.bc_type = BoundaryConditionType::Flow,
                     .function = &function_manager.function_by_id<Core::Utils::FunctionOfTime>(
                         function_id)});
    }
    for (const auto& [id, function_id] : boundary_conditions.pressure)
    {
      assign(id, {.bc_type = BoundaryConditionType::Pressure,
                     .function = &function_manager.function_by_id<Core::Utils::FunctionOfTime>(
                         function_id)});
    }

    for (const int bc_id : bc_nodes | std::views::keys)
    {
      FOUR_C_ASSERT_ALWAYS(definition_ids.contains(bc_id),
          "The mesh assigns the boundary condition id {} to some of its nodes, but no "
          "definition with this id exists in the input file.",
          bc_id);
    }
    return node_conditions;
  }

  OutletConditionMap make_outlet_conditions(const Parameters& parameters,
      const Core::Utils::FunctionManager& function_manager,
      const std::unordered_map<int, NodeCondition>& node_conditions,
      const std::unordered_map<int, int>& adjacent_pipe_element_of_node,
      const Core::LinAlg::Vector<double>& reference_area_0_evaluation,
      const std::vector<int>& outlet_boundary_nodes, std::vector<OutletModels::Outlet>& all_outlets,
      std::unordered_map<int, std::size_t>& outlet_model_index_by_global_nid)
  {
    using OutletType = Parameters::BoundaryConditions::Outlet::Type;
    const auto& outlet_definition = parameters.boundary_conditions.outlet;

    OutletConditionMap outlet_conditions;
    for (const int node_id : outlet_boundary_nodes)
    {
      const auto condition_it = node_conditions.find(node_id);
      if (!outlet_definition.outlet_type.has_value())
      {
        FOUR_C_ASSERT_ALWAYS(condition_it != node_conditions.end(),
            "Outlet node {} needs a boundary condition 'flow' or 'pressure' when no global "
            "'outlet' model is defined.",
            node_id);
        outlet_conditions.emplace(node_id, condition_it->second);
        continue;
      }

      FOUR_C_ASSERT_ALWAYS(condition_it == node_conditions.end(),
          "Outlet node {} cannot carry a boundary condition when a global 'outlet' model is "
          "defined.",
          node_id);

      const auto adjacent_element_it = adjacent_pipe_element_of_node.find(node_id);
      const int outlet_element_id = adjacent_element_it->second;

      if (*outlet_definition.outlet_type == OutletType::Reflection)
      {
        const double reflection_factor =
            outlet_definition.reflection.reflection_factor.at(outlet_element_id);
        FOUR_C_ASSERT_ALWAYS(reflection_factor >= -1.0 && reflection_factor <= 1.0,
            "Reflection factor {} of outlet element {} is outside [-1, 1].", reflection_factor,
            outlet_element_id);
        outlet_conditions.emplace(node_id, ReflectionOutlet{.factor = reflection_factor});
        continue;
      }

      const int reference_area_lid = reference_area_0_evaluation.get_map().lid(node_id);
      const double root_radius = std::sqrt(
          reference_area_0_evaluation.get_values()[reference_area_lid] / std::numbers::pi);

      OutletModels::Outlet outlet = OutletModels::create_outlet_model(
          function_manager, parameters, outlet_definition, node_id, outlet_element_id, root_radius);

      const std::size_t outlet_model_index = all_outlets.size();
      outlet_model_index_by_global_nid[node_id] = outlet_model_index;
      all_outlets.push_back(std::move(outlet));
      outlet_conditions.emplace(node_id, OutletModelIndex{.index = outlet_model_index});
    }

    return outlet_conditions;
  }

  std::pair<double, double> apply_node_condition(
      const NodeCondition& condition, const BoundaryConditionData& data)
  {
    double A_condition = data.boundary_A;
    double u_condition = data.boundary_u;
    const double characteristic_W_outgoing =
        data.characteristic_W_outgoing +
        data.dt * (-data.viscous_resistance_K_R * data.boundary_u / data.boundary_A);

    switch (condition.bc_type)
    {
      case BoundaryConditionType::Pressure:
      {
        const double pressure_fct = condition.function->evaluate(data.time_np, 0);
        A_condition = std::pow((pressure_fct - data.boundary_Pext) / data.beta_element +
                                   std::sqrt(data.reference_area_element),
            2);
        u_condition =
            characteristic_W_outgoing - data.normal * 4 * std::pow(A_condition, 0.25) *
                                            std::sqrt(0.5 * data.beta_element / data.density_rho);
        break;
      }
      case BoundaryConditionType::Flow:
      {
        const double flow_fct = condition.function->evaluate(data.time_np, 0);
        conditions_from_newton_raphson(data.density_rho, flow_fct, data.reference_area_element,
            characteristic_W_outgoing, data.beta_element, A_condition, u_condition);
        break;
      }
    }
    return {A_condition, u_condition};
  }

  void conditions_from_newton_raphson(const double density_rho, const double Q_condition,
      const double boundary_A0, const double characteristic_W_outgoing, const double beta,
      double& A_condition, double& u_condition)
  {
    const double rho_beta = density_rho / beta;
    const double residual_constant = rho_beta * rho_beta * 0.5 / 1024.0;

    auto residuum_and_jacobian = [&](double W_in) -> std::tuple<double, double>
    {
      double f = residual_constant * std::pow(W_in - characteristic_W_outgoing, 4) *
                     (W_in + characteristic_W_outgoing) -
                 Q_condition;
      double dfdW1 = rho_beta * rho_beta * (1.0 / 1024.0) *
                     std::pow(W_in - characteristic_W_outgoing, 3) *
                     (2.5 * W_in + 1.5 * characteristic_W_outgoing);
      return {f, dfdW1};
    };

    double W_in = Core::Utils::solve_local_newton(residuum_and_jacobian,
        2.0 * Q_condition / boundary_A0 - characteristic_W_outgoing, 1e-6, 100);

    A_condition = rho_beta * rho_beta * std::pow(W_in - characteristic_W_outgoing, 4) / 1024.0;
    u_condition = 0.5 * (W_in + characteristic_W_outgoing);
  }

  std::pair<double, double> apply_outlet_condition(const OutletCondition& outlet_condition,
      const BoundaryConditionData& data, std::vector<OutletModels::Outlet>& all_outlets,
      std::vector<OutletTrialState>& trial_outlet_states)
  {
    const double characteristic_W_outgoing = data.characteristic_W_outgoing;

    return std::visit(
        Overloaded{
            [&](const NodeCondition& node_condition) -> std::pair<double, double>
            { return apply_node_condition(node_condition, data); },
            [&](const ReflectionOutlet& reflection) -> std::pair<double, double>
            {
              const double characteristic_W_incoming =
                  -4 * data.c_0 - reflection.factor * (characteristic_W_outgoing - 4 * data.c_0);

              const double A_condition =
                  std::pow((characteristic_W_outgoing - characteristic_W_incoming) * 0.25, 4) *
                  std::pow(data.density_rho * 0.5 / data.beta_element, 2);
              const double u_condition =
                  (characteristic_W_outgoing + characteristic_W_incoming) * 0.5;
              return {A_condition, u_condition};
            },
            [&](const OutletModelIndex& outlet_model_index) -> std::pair<double, double>
            {
              OutletModels::Outlet& outlet = all_outlets[outlet_model_index.index];

              auto residuum_and_jacobian = [&](double A_eval) -> std::tuple<double, double>
              {
                return outlet.evaluate_residual_jacobian(A_eval, data.reference_area_element,
                    data.beta_element, data.boundary_Pext, data.density_rho,
                    characteristic_W_outgoing, data.dt);
              };

              const double A_condition = Core::Utils::solve_local_newton(
                  residuum_and_jacobian, data.boundary_A, 1e-8, 100);

              const double u_condition = characteristic_W_outgoing -
                                         4 * std::pow(A_condition, 0.25) *
                                             std::sqrt(0.5 * data.beta_element / data.density_rho);
              const double Q_condition = A_condition * u_condition;
              trial_outlet_states[outlet_model_index.index] = {.flow_Q = Q_condition,
                  .area_A = A_condition,
                  .beta = data.beta_element,
                  .characteristic_W_outgoing = characteristic_W_outgoing};
              return {A_condition, u_condition};
            },
        },
        outlet_condition);
  }
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE
