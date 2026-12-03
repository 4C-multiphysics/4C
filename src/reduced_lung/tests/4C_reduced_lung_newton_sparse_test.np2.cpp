// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_reduced_lung_newton_sparse.hpp"

#include "4C_fem_discretization.hpp"
#include "4C_linear_solver_method.hpp"
#include "4C_rebalance.hpp"
#include "4C_reduced_lung_boundary_conditions.hpp"
#include "4C_reduced_lung_junctions.hpp"
#include "4C_reduced_lung_mesh.hpp"
#include "4C_reduced_lung_system.hpp"
#include "4C_reduced_lung_terminal_unit.hpp"
#include "4C_solver_nonlin_nox_adapter.hpp"
#include "4C_utils_function_manager.hpp"
#include "4C_utils_function_of_time.hpp"

#include <mpi.h>
#include <Teuchos_ParameterList.hpp>

#include <any>
#include <array>
#include <map>
#include <unordered_map>
#include <vector>

// Test for the NOX solver of the reduced lung model. The test simulates a single terminal unit with
// an Ogden elasticity model and verifies that the computed volume matches the analytical solution
// V(t)=1+t for the given parameters.
namespace
{
  using namespace FourC;
  using namespace FourC::ReducedLung;

  ReducedLungParameters make_single_tu_parameters(double dt, int steps)
  {
    ReducedLungParameters params{};
    params.air_properties = {
        .density = 1.176e-06,
        .dynamic_viscosity = 1.79105e-05,
    };
    params.dynamics = {
        .time_increment = dt,
        .number_of_steps = steps,
        .restart_every = 1,
        .results_every = 1,
        .linear_solver = 1,
        .max_nonlinear_iterations = 10,
        .nonlinear_residual_tolerance = 1e-8,
        .nonlinear_increment_tolerance = 1e-10,
    };

    params.lung_tree.terminal_units.v0 =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{1, 1.0}});
    params.lung_tree.terminal_units.rheological_model.rheological_model_type = Core::IO::InputField<
        ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel::RheologicalModelType>(
        std::unordered_map<int,
            ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel::RheologicalModelType>{
            {1, ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel::
                    RheologicalModelType::KelvinVoigt},
        });
    params.lung_tree.terminal_units.rheological_model.kelvin_voigt.viscosity_kelvin_voigt_eta =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{1, 1.0}});

    params.lung_tree.terminal_units.elasticity_model.elasticity_model_type = Core::IO::InputField<
        ReducedLungParameters::LungTree::TerminalUnits::ElasticityModel::ElasticityModelType>(
        std::unordered_map<int,
            ReducedLungParameters::LungTree::TerminalUnits::ElasticityModel::ElasticityModelType>{
            {1, ReducedLungParameters::LungTree::TerminalUnits::ElasticityModel::
                    ElasticityModelType::Ogden},
        });
    params.lung_tree.terminal_units.elasticity_model.ogden.ogden_parameter_kappa =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{1, 1.0}});
    params.lung_tree.terminal_units.elasticity_model.ogden.ogden_parameter_beta =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{1, -8.0}});

    using InputBc = ReducedLungParameters::BoundaryConditions;
    const auto pressure_from_function = [](int id, int function_id)
    { return InputBc::FromFunctionDefinition{.id = id, .function_id = function_id}; };
    params.boundary_conditions.pressure = {
        pressure_from_function(1, 1), pressure_from_function(2, 2)};

    return params;
  }

  Core::Utils::FunctionManager make_function_manager()
  {
    Core::Utils::FunctionManager function_manager;
    std::vector<std::any> functions;
    auto pressure_function = std::shared_ptr<Core::Utils::FunctionOfTime>(
        std::make_shared<Core::Utils::SymbolicFunctionOfTime>(
            std::vector<std::string>{"-1/8*((1/(1+t)) - (1/(1+t))^(-7)) + 1"},
            std::vector<std::shared_ptr<Core::Utils::FunctionVariable>>{}));
    auto zero_function = std::shared_ptr<Core::Utils::FunctionOfTime>(
        std::make_shared<Core::Utils::SymbolicFunctionOfTime>(std::vector<std::string>{"0"},
            std::vector<std::shared_ptr<Core::Utils::FunctionVariable>>{}));
    functions.emplace_back(pressure_function);
    functions.emplace_back(zero_function);
    function_manager.set_functions(functions);
    return function_manager;
  }

  TEST(ReducedLungNewtonSparseTest, SingleTerminalUnitOgdenMatchesAnalyticalVolume)
  {
    const double dt = 0.4;
    const int steps = 5;
    const auto params = make_single_tu_parameters(dt, steps);

    Core::FE::Discretization discretization("reduced_lung_newton_sparse_test", MPI_COMM_WORLD, 3);
    Core::Rebalance::RebalanceParameters rebalance_parameters;
    const std::vector<std::array<double, 3>> node_coordinates{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
    const std::vector<std::array<int, 2>> element_nodes{{0, 1}};
    build_discretization_from_nodes_and_elements(
        discretization, node_coordinates, element_nodes, rebalance_parameters);
    discretization.fill_complete();

    const std::vector element_types{ReducedLungParameters::LungTree::ElementType::TerminalUnit};
    const std::map<int, std::vector<int>> bc_nodes{{1, {0}}, {2, {1}}};
    const auto function_manager = make_function_manager();
    System system = build_system(discretization, params, element_types, bc_nodes, function_manager);
    auto& terminal_units = system.terminal_units;

    Core::LinAlg::Vector<double> x(*system.row_map, true);
    Core::LinAlg::SparseMatrix sysmat(*system.row_map, *system.locally_relevant_dof_map, 3);

    TerminalUnits::update_internal_state(terminal_units, *system.locally_relevant_dofs, dt);

    Teuchos::ParameterList solver_params;
    solver_params.set("SOLVER", Core::LinearSolver::SolverType::UMFPACK);
    solver_params.set("NAME", "Reduced_lung_solver");
    const auto get_solver_params = [&](int) -> const Teuchos::ParameterList&
    { return solver_params; };

    const NewtonSparseContext newton_sparse_context{
        .comm = MPI_COMM_WORLD,
        .dynamics = params.dynamics,
        .linear_solver_parameters = solver_params,
        .solver_params_callback = get_solver_params,
        .system = system,
        .x = x,
        .jacobian = sysmat,
    };

    auto solver = NewtonSparse(newton_sparse_context);

    const int owns_terminal_unit = terminal_units.models.empty() ? 0 : 1;
    int owner_count = 0;
    MPI_Allreduce(&owns_terminal_unit, &owner_count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    ASSERT_EQ(owner_count, 1);

    TerminalUnits::TerminalUnitModel* model = nullptr;
    if (owns_terminal_unit)
    {
      ASSERT_EQ(terminal_units.models.size(), 1u);
      model = &terminal_units.models.front();
      ASSERT_EQ(model->data.volume_v.size(), 1u);
    }

    for (int n = 1; n <= steps; ++n)
    {
      const double current_time = n * dt;
      prepare_step(system, current_time, MPI_COMM_WORLD);
      solver.solve(dt);
      accept_step(system, dt);

      if (owns_terminal_unit)
      {
        const double expected_volume = 1.0 + current_time;
        EXPECT_NEAR(model->data.volume_v[0], expected_volume, 1e-6);
      }
    }
  }
}  // namespace
