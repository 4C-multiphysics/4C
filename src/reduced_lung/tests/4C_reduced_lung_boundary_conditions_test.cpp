// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_reduced_lung_boundary_conditions.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_linalg_map.hpp"
#include "4C_linalg_sparsematrix.hpp"
#include "4C_linalg_vector.hpp"
#include "4C_reduced_lung_test_utils_test.hpp"
#include "4C_unittest_utils_assertions_test.hpp"
#include "4C_utils_exceptions.hpp"
#include "4C_utils_function_manager.hpp"
#include "4C_utils_function_of_time.hpp"

#include <mpi.h>

#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace
{
  using namespace FourC;
  using namespace FourC::ReducedLung;
  using namespace FourC::ReducedLung::BoundaryConditions;

  using InputBc = ReducedLungParameters::BoundaryConditions;

  //! Boundary condition input together with the constrained nodes of the mesh it refers to.
  struct BcInput
  {
    ReducedLungParameters parameters;
    std::map<int, std::vector<int>> bc_nodes;
  };

  using PleuralPressureDefinition = InputBc::VolumeDependentPleuralPressureDefinition;

  InputBc::FromFunctionDefinition make_definition(int id, int function_id)
  {
    return InputBc::FromFunctionDefinition{.id = id, .function_id = function_id};
  }

  PleuralPressureDefinition make_pleural_pressure_definition(
      int id, double residual_volume = 1.0, double total_lung_capacity = 5.0)
  {
    return PleuralPressureDefinition{.id = id,
        .coupling = PleuralPressureDefinition::Coupling::Frozen,
        .residual_volume = residual_volume,
        .total_lung_capacity = total_lung_capacity,
        .normalized_linear_exponential = PleuralPressureDefinition::NormalizedLinearExponential{
            .pressure_offset = Core::IO::InputField<double>(0.5),
            .linear_coefficient = 2.0,
            .exponential_coefficient = 0.25,
            .exponential_rate = 0.1}};
  }

  BcInput make_single_pleural_bc_parameters(
      int node_id, double residual_volume = 1.0, double total_lung_capacity = 5.0)
  {
    BcInput input{};
    input.bc_nodes = {{1, {node_id}}};
    input.parameters.boundary_conditions.volume_dependent_pleural_pressure = {
        make_pleural_pressure_definition(1, residual_volume, total_lung_capacity)};
    return input;
  }

  //! A FunctionManager with one constant-valued SymbolicFunctionOfTime per entry of @p values,
  //! registered as function ids 1, 2, ... in order.
  Core::Utils::FunctionManager make_function_manager(const std::vector<double>& values)
  {
    Core::Utils::FunctionManager function_manager;
    std::vector<std::any> functions;
    for (const double value : values)
    {
      functions.emplace_back(std::shared_ptr<Core::Utils::FunctionOfTime>(
          std::make_shared<Core::Utils::SymbolicFunctionOfTime>(
              std::vector<std::string>{std::to_string(value)},
              std::vector<std::shared_ptr<Core::Utils::FunctionVariable>>{})));
    }
    function_manager.set_functions(functions);
    return function_manager;
  }

  BcInput make_constant_parameters()
  {
    BcInput input{};
    // Node 0 carries both a pressure and a flow condition. The mesh cannot express this
    // through its `bc_id` array, but the container API can, so the grouping is still tested here.
    // The two pressure definitions share function id 1 but stay separate models, since a model
    // holds the entries of exactly one definition.
    input.bc_nodes = {{1, {0}}, {2, {2}}, {3, {0}}};
    input.parameters.boundary_conditions.pressure = {make_definition(1, 1), make_definition(2, 1)};
    input.parameters.boundary_conditions.flow = {make_definition(3, 2)};
    return input;
  }

  //! A single function-valued condition on @p node_id, constraining @p variable.
  BcInput make_function_bc_parameters(int node_id, ConstrainedVariable variable, int function_id)
  {
    BcInput input{};
    input.bc_nodes = {{1, {node_id}}};
    auto& boundary_conditions = input.parameters.boundary_conditions;
    auto& definitions = variable == ConstrainedVariable::Pressure ? boundary_conditions.pressure
                                                                  : boundary_conditions.flow;
    definitions = {make_definition(1, function_id)};
    return input;
  }

  BcInput make_single_bc_parameters(int node_id, ConstrainedVariable variable)
  {
    return make_function_bc_parameters(node_id, variable, 1);
  }

  BcInput make_duplicate_type_parameters()
  {
    BcInput input{};
    // Two definitions claim the same node with the same condition type.
    input.bc_nodes = {{1, {0}}, {2, {0}}};
    input.parameters.boundary_conditions.pressure = {make_definition(1, 1), make_definition(2, 1)};
    return input;
  }

  //! The model holding the entries of the definition with the given id, if this rank owns any.
  BoundaryConditionModel* find_model(BoundaryConditionContainer& container, int definition_id)
  {
    for (auto& model : container.models)
    {
      if (model.definition_id == definition_id)
      {
        return &model;
      }
    }
    return nullptr;
  }

  void expect_row_entry(Core::LinAlg::SparseMatrix& mat, int row, int col, double expected_value)
  {
    int n_entries = 0;
    double* values = nullptr;
    int* cols = nullptr;
    mat.extract_my_row_view(row, n_entries, values, cols);

    ASSERT_EQ(n_entries, 1);
    EXPECT_EQ(cols[0], col);
    EXPECT_DOUBLE_EQ(values[0], expected_value);
  }

  struct BoundaryConditionFixture
  {
    std::unique_ptr<Core::FE::Discretization> discretization;
    ReducedLungParameters parameters;
    std::map<int, std::vector<int>> bc_nodes;
    std::map<int, std::vector<int>> ele_ids_per_node;
    std::map<int, int> global_dof_per_ele;
    std::map<int, int> first_global_dof_of_ele;

    void set_bc_input(BcInput&& input)
    {
      parameters = std::move(input.parameters);
      bc_nodes = std::move(input.bc_nodes);
    }
  };

  BoundaryConditionFixture make_fixture()
  {
    BoundaryConditionFixture fixture;
    fixture.discretization =
        ReducedLung::TestUtils::make_chain_discretization("boundary_conditions_test", 2);
    fixture.set_bc_input(make_constant_parameters());
    fixture.ele_ids_per_node = {{0, {0}}, {1, {0, 1}}, {2, {1}}};
    fixture.global_dof_per_ele = {{0, 3}, {1, 3}};
    fixture.first_global_dof_of_ele = {{0, 0}, {1, 3}};
    return fixture;
  }

  BoundaryConditionContainer create_boundary_conditions_from_fixture(
      const BoundaryConditionFixture& fixture, const Core::Utils::FunctionManager& function_manager)
  {
    BoundaryConditionContainer boundary_conditions;
    create_boundary_conditions(*fixture.discretization, fixture.parameters, fixture.bc_nodes,
        fixture.ele_ids_per_node, fixture.global_dof_per_ele, fixture.first_global_dof_of_ele,
        function_manager, boundary_conditions);
    return boundary_conditions;
  }

  void skip_if_parallel()
  {
    if (Core::Communication::num_mpi_ranks(MPI_COMM_WORLD) != 1)
    {
      GTEST_SKIP() << "Boundary condition creation tests require a serial communicator.";
    }
  }

  TEST(BoundaryConditionsTests, CreateBoundaryConditionsGroupsPerDefinition)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    auto function_manager = make_function_manager({2.5, -1.0});
    auto boundary_conditions = create_boundary_conditions_from_fixture(fixture, function_manager);

    // One model per definition, including the two pressure definitions sharing function id 1.
    ASSERT_EQ(boundary_conditions.models.size(), 3u);

    auto* first_pressure_model = find_model(boundary_conditions, 1);
    auto* second_pressure_model = find_model(boundary_conditions, 2);
    auto* flow_model = find_model(boundary_conditions, 3);
    ASSERT_NE(first_pressure_model, nullptr);
    ASSERT_NE(second_pressure_model, nullptr);
    ASSERT_NE(flow_model, nullptr);

    EXPECT_EQ(first_pressure_model->constrained_variable, ConstrainedVariable::Pressure);
    EXPECT_EQ(second_pressure_model->constrained_variable, ConstrainedVariable::Pressure);
    EXPECT_EQ(flow_model->constrained_variable, ConstrainedVariable::Flow);

    EXPECT_EQ(std::get<TimeFunction>(first_pressure_model->value_model).function_id, 1);
    EXPECT_EQ(std::get<TimeFunction>(second_pressure_model->value_model).function_id, 1);
    EXPECT_EQ(std::get<TimeFunction>(flow_model->value_model).function_id, 2);

    EXPECT_EQ(first_pressure_model->data.size(), 1u);
    EXPECT_EQ(first_pressure_model->data.node_id, (std::vector<int>{0}));
    EXPECT_EQ(first_pressure_model->data.global_element_id, (std::vector<int>{0}));
    EXPECT_EQ(first_pressure_model->data.global_dof_id, (std::vector<int>{0}));
    EXPECT_EQ(first_pressure_model->data.local_bc_id, (std::vector<int>{0}));

    EXPECT_EQ(second_pressure_model->data.size(), 1u);
    EXPECT_EQ(second_pressure_model->data.node_id, (std::vector<int>{2}));
    EXPECT_EQ(second_pressure_model->data.global_element_id, (std::vector<int>{1}));
    EXPECT_EQ(second_pressure_model->data.global_dof_id, (std::vector<int>{4}));
    EXPECT_EQ(second_pressure_model->data.local_bc_id, (std::vector<int>{1}));

    EXPECT_EQ(flow_model->data.size(), 1u);
    EXPECT_EQ(flow_model->data.node_id, (std::vector<int>{0}));
    EXPECT_EQ(flow_model->data.global_element_id, (std::vector<int>{0}));
    EXPECT_EQ(flow_model->data.global_dof_id, (std::vector<int>{2}));
    EXPECT_EQ(flow_model->data.local_bc_id, (std::vector<int>{2}));
  }

  TEST(BoundaryConditionsTests, ResidualAssemblyConstant)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    // A constant is expressed as a constant function, since the input has no separate constant
    // option: function 1 (pressure) is 2.5, function 2 (flow) is -1.0.
    auto function_manager = make_function_manager({2.5, -1.0});
    auto boundary_conditions = create_boundary_conditions_from_fixture(fixture, function_manager);

    int n_local_equations = 0;
    assign_local_equation_ids(boundary_conditions, n_local_equations);

    std::array<int, 3> global_dofs{0, 2, 4};
    Core::LinAlg::Map col_map(-1, global_dofs.size(), global_dofs.data(), 0, MPI_COMM_WORLD);
    assign_local_dof_ids(col_map, boundary_conditions);
    create_evaluators(boundary_conditions);

    Core::LinAlg::Map row_map(-1, n_local_equations, 0, MPI_COMM_WORLD);
    Core::LinAlg::Vector<double> rhs(row_map, true);
    Core::LinAlg::Vector<double> locally_relevant_dofs(col_map, true);

    auto dof_values = locally_relevant_dofs.get_values();
    dof_values[0] = 10.0;  // global dof 0
    dof_values[1] = 4.0;   // global dof 2
    dof_values[2] = 7.0;   // global dof 4

    update_residual_vector(rhs, boundary_conditions, locally_relevant_dofs, 0.0);

    for (const auto& model : boundary_conditions.models)
    {
      const double bc_value = std::get<TimeFunction>(model.value_model).function->evaluate(0.0);
      for (size_t i = 0; i < model.data.size(); ++i)
      {
        const int eq = model.data.local_equation_id[i];
        const int ldof = model.data.local_dof_id[i];
        const double expected = locally_relevant_dofs.local_values_as_span()[ldof] - bc_value;
        EXPECT_DOUBLE_EQ(rhs.local_values_as_span()[eq], expected);
      }
    }
  }

  TEST(BoundaryConditionsTests, JacobianAssembledOnce)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    auto function_manager = make_function_manager({2.5, -1.0});
    auto boundary_conditions = create_boundary_conditions_from_fixture(fixture, function_manager);

    int n_local_equations = 0;
    assign_local_equation_ids(boundary_conditions, n_local_equations);

    std::array<int, 3> global_dofs{0, 2, 4};
    Core::LinAlg::Map col_map(-1, global_dofs.size(), global_dofs.data(), 0, MPI_COMM_WORLD);
    assign_local_dof_ids(col_map, boundary_conditions);
    create_evaluators(boundary_conditions);

    Core::LinAlg::Map row_map(-1, n_local_equations, 0, MPI_COMM_WORLD);
    Core::LinAlg::SparseMatrix jac(row_map, col_map, 1);
    Core::LinAlg::Vector<double> locally_relevant_dofs(col_map, true);

    update_jacobian(jac, boundary_conditions, locally_relevant_dofs, 0.0);
    jac.complete();

    for (const auto& model : boundary_conditions.models)
    {
      for (size_t i = 0; i < model.data.size(); ++i)
      {
        expect_row_entry(jac, model.data.local_equation_id[i], model.data.local_dof_id[i], 1.0);
      }
    }

    update_jacobian(jac, boundary_conditions, locally_relevant_dofs, 0.0);

    for (const auto& model : boundary_conditions.models)
    {
      for (size_t i = 0; i < model.data.size(); ++i)
      {
        expect_row_entry(jac, model.data.local_equation_id[i], model.data.local_dof_id[i], 1.0);
      }
    }
  }

  TEST(BoundaryConditionsTests, CreateBoundaryConditionsMissingAdjacencyThrows)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    fixture.set_bc_input(make_single_bc_parameters(0, ConstrainedVariable::Pressure));
    fixture.ele_ids_per_node.erase(0);

    BoundaryConditionContainer boundary_conditions;
    auto function_manager = make_function_manager({1.0});
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        create_boundary_conditions(*fixture.discretization, fixture.parameters, fixture.bc_nodes,
            fixture.ele_ids_per_node, fixture.global_dof_per_ele, fixture.first_global_dof_of_ele,
            function_manager, boundary_conditions),
        Core::Exception, "is not part of the tree");
  }

  TEST(BoundaryConditionsTests, CreateBoundaryConditionsMultipleAdjacencyThrows)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    fixture.set_bc_input(make_single_bc_parameters(1, ConstrainedVariable::Pressure));

    BoundaryConditionContainer boundary_conditions;
    auto function_manager = make_function_manager({1.0});
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        create_boundary_conditions(*fixture.discretization, fixture.parameters, fixture.bc_nodes,
            fixture.ele_ids_per_node, fixture.global_dof_per_ele, fixture.first_global_dof_of_ele,
            function_manager, boundary_conditions),
        Core::Exception, "must connect to exactly one element");
  }

  TEST(BoundaryConditionsTests, ResidualAssemblyFunctionValue)
  {
    skip_if_parallel();

    Core::Utils::FunctionManager function_manager;
    std::vector<std::any> functions;
    auto function = std::shared_ptr<Core::Utils::FunctionOfTime>(
        std::make_shared<Core::Utils::SymbolicFunctionOfTime>(std::vector<std::string>{"2.0 * t"},
            std::vector<std::shared_ptr<Core::Utils::FunctionVariable>>{}));
    functions.emplace_back(function);
    function_manager.set_functions(functions);

    auto fixture = make_fixture();
    fixture.set_bc_input(make_function_bc_parameters(0, ConstrainedVariable::Pressure, 1));

    auto boundary_conditions = create_boundary_conditions_from_fixture(fixture, function_manager);

    int n_local_equations = 0;
    assign_local_equation_ids(boundary_conditions, n_local_equations);

    std::array<int, 1> global_dofs{0};
    Core::LinAlg::Map col_map(-1, global_dofs.size(), global_dofs.data(), 0, MPI_COMM_WORLD);
    assign_local_dof_ids(col_map, boundary_conditions);
    create_evaluators(boundary_conditions);

    Core::LinAlg::Map row_map(-1, n_local_equations, 0, MPI_COMM_WORLD);
    Core::LinAlg::Vector<double> rhs(row_map, true);
    Core::LinAlg::Vector<double> locally_relevant_dofs(col_map, true);
    locally_relevant_dofs.get_values()[0] = 1.0;

    const double time = 1.5;
    update_residual_vector(rhs, boundary_conditions, locally_relevant_dofs, time);

    ASSERT_EQ(boundary_conditions.models.size(), 1u);
    const auto& model = boundary_conditions.models.front();
    ASSERT_EQ(model.data.size(), 1u);
    EXPECT_DOUBLE_EQ(rhs.local_values_as_span()[model.data.local_equation_id[0]], 1.0 - 2.0 * time);
  }

  TEST(BoundaryConditionsTests, ResidualAssemblyVolumeDependentPleuralPressure)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    fixture.set_bc_input(make_single_pleural_bc_parameters(0));

    Core::Utils::FunctionManager function_manager;
    auto boundary_conditions = create_boundary_conditions_from_fixture(fixture, function_manager);

    int n_local_equations = 0;
    assign_local_equation_ids(boundary_conditions, n_local_equations);

    std::array<int, 1> global_dofs{0};
    Core::LinAlg::Map col_map(-1, global_dofs.size(), global_dofs.data(), 0, MPI_COMM_WORLD);
    assign_local_dof_ids(col_map, boundary_conditions);
    create_evaluators(boundary_conditions);

    Core::LinAlg::Map row_map(-1, n_local_equations, 0, MPI_COMM_WORLD);
    Core::LinAlg::Vector<double> rhs(row_map, true);
    Core::LinAlg::Vector<double> locally_relevant_dofs(col_map, true);
    locally_relevant_dofs.get_values()[0] = 10.0;

    const double total_terminal_unit_volume = 3.0;
    boundary_conditions.total_terminal_unit_volume = total_terminal_unit_volume;
    update_residual_vector(rhs, boundary_conditions, locally_relevant_dofs, 0.0);

    const double xi = (total_terminal_unit_volume - 1.0) / (5.0 - 1.0);
    const double expected_pressure = 0.5 + 2.0 * xi + 0.25 * (std::exp(0.1 * xi) - 1.0);

    ASSERT_EQ(boundary_conditions.models.size(), 1u);
    const auto& model = boundary_conditions.models.front();
    ASSERT_TRUE(std::holds_alternative<VolumeDependentPleuralPressure>(model.value_model));
    EXPECT_DOUBLE_EQ(
        rhs.local_values_as_span()[model.data.local_equation_id[0]], 10.0 - expected_pressure);
  }

  TEST(BoundaryConditionsTests, ResidualAssemblyVolumeDependentPleuralPressureVariesPerElement)
  {
    skip_if_parallel();

    // Node 0 is attached to element 0, node 2 to element 1 (see make_fixture()), so a
    // pressure_offset that differs by global_element_id must prescribe a different pleural
    // pressure at each of the two nodes, even though both share the same definition.
    auto fixture = make_fixture();
    auto definition = make_pleural_pressure_definition(1);
    // InputField maps constructed directly (like from_file) take 1-based indices and convert
    // them to the 0-based global_element_id internally, so element 0 is key 1 and element 1 is
    // key 2.
    definition.normalized_linear_exponential.pressure_offset =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{1, 0.5}, {2, 1.5}});
    fixture.bc_nodes = {{1, {0, 2}}};
    fixture.parameters.boundary_conditions.pressure.clear();
    fixture.parameters.boundary_conditions.flow.clear();
    fixture.parameters.boundary_conditions.volume_dependent_pleural_pressure = {definition};

    Core::Utils::FunctionManager function_manager;
    auto boundary_conditions = create_boundary_conditions_from_fixture(fixture, function_manager);

    int n_local_equations = 0;
    assign_local_equation_ids(boundary_conditions, n_local_equations);

    std::array<int, 2> global_dofs{0, 4};
    Core::LinAlg::Map col_map(-1, global_dofs.size(), global_dofs.data(), 0, MPI_COMM_WORLD);
    assign_local_dof_ids(col_map, boundary_conditions);
    create_evaluators(boundary_conditions);

    Core::LinAlg::Map row_map(-1, n_local_equations, 0, MPI_COMM_WORLD);
    Core::LinAlg::Vector<double> rhs(row_map, true);
    Core::LinAlg::Vector<double> locally_relevant_dofs(col_map, true);
    locally_relevant_dofs.get_values()[0] = 10.0;
    locally_relevant_dofs.get_values()[1] = 20.0;

    const double total_terminal_unit_volume = 3.0;
    boundary_conditions.total_terminal_unit_volume = total_terminal_unit_volume;
    update_residual_vector(rhs, boundary_conditions, locally_relevant_dofs, 0.0);

    const double xi = (total_terminal_unit_volume - 1.0) / (5.0 - 1.0);
    const auto expected_pressure = [&](double offset)
    { return offset + 2.0 * xi + 0.25 * (std::exp(0.1 * xi) - 1.0); };

    ASSERT_EQ(boundary_conditions.models.size(), 1u);
    const auto& model = boundary_conditions.models.front();
    ASSERT_EQ(model.data.size(), 2u);
    for (size_t i = 0; i < model.data.size(); ++i)
    {
      const double offset = model.data.global_element_id[i] == 0 ? 0.5 : 1.5;
      const double dof_value = model.data.node_id[i] == 0 ? 10.0 : 20.0;
      EXPECT_DOUBLE_EQ(rhs.local_values_as_span()[model.data.local_equation_id[i]],
          dof_value - expected_pressure(offset));
    }
  }

  /*!
   * An element evaluates a pressure definition to exactly the value the definition prescribes on
   * a boundary node attached to that element, so an airway sees the pleural pressure a terminal
   * unit at the same location sees.
   */
  TEST(BoundaryConditionsTests, PrescribedPressureMatchesBoundaryNodeValue)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    auto pleural = make_pleural_pressure_definition(1);
    pleural.normalized_linear_exponential.pressure_offset =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{1, 0.5}, {2, 1.5}});
    fixture.bc_nodes = {{1, {0}}, {2, {2}}};
    fixture.parameters.boundary_conditions.pressure = {make_definition(2, 1)};
    fixture.parameters.boundary_conditions.flow.clear();
    fixture.parameters.boundary_conditions.volume_dependent_pleural_pressure = {pleural};

    auto function_manager = make_function_manager({-2.5});
    auto boundary_conditions = create_boundary_conditions_from_fixture(fixture, function_manager);
    boundary_conditions.total_terminal_unit_volume = 3.0;

    // Volume-dependent pleural pressure, with the offset of each element.
    const double xi = (3.0 - 1.0) / (5.0 - 1.0);
    const auto curve = [&](double offset)
    { return offset + 2.0 * xi + 0.25 * (std::exp(0.1 * xi) - 1.0); };
    EXPECT_DOUBLE_EQ(prescribed_pressure(boundary_conditions, 1, 0, 0.7), curve(0.5));
    EXPECT_DOUBLE_EQ(prescribed_pressure(boundary_conditions, 1, 1, 0.7), curve(1.5));

    // Function of time: the same everywhere.
    EXPECT_DOUBLE_EQ(prescribed_pressure(boundary_conditions, 2, 0, 0.7), -2.5);
    EXPECT_DOUBLE_EQ(prescribed_pressure(boundary_conditions, 2, 1, 0.7), -2.5);

    // The same values the conditions impose on their boundary nodes.
    int n_local_equations = 0;
    assign_local_equation_ids(boundary_conditions, n_local_equations);
    std::array<int, 2> global_dofs{0, 4};
    Core::LinAlg::Map col_map(-1, global_dofs.size(), global_dofs.data(), 0, MPI_COMM_WORLD);
    assign_local_dof_ids(col_map, boundary_conditions);
    create_evaluators(boundary_conditions);
    Core::LinAlg::Map row_map(-1, n_local_equations, 0, MPI_COMM_WORLD);
    Core::LinAlg::Vector<double> rhs(row_map, true);
    Core::LinAlg::Vector<double> dofs(col_map, true);
    update_residual_vector(rhs, boundary_conditions, dofs, 0.7);
    for (const auto& model : boundary_conditions.models)
    {
      for (size_t i = 0; i < model.data.size(); ++i)
      {
        // The residual is dof - prescribed value, with all dofs zero.
        EXPECT_DOUBLE_EQ(-rhs.local_values_as_span()[model.data.local_equation_id[i]],
            prescribed_pressure(
                boundary_conditions, model.definition_id, model.data.global_element_id[i], 0.7));
      }
    }
  }

  TEST(BoundaryConditionsTests, PrescribedPressureRejectsFlowDefinitions)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    auto function_manager = make_function_manager({2.5, -1.0});
    const auto boundary_conditions =
        create_boundary_conditions_from_fixture(fixture, function_manager);

    // make_fixture() defines pressures 1 and 2 and the flow 3.
    EXPECT_THROW([[maybe_unused]] double p = prescribed_pressure(boundary_conditions, 3, 0, 0.0),
        Core::Exception);
  }

  TEST(BoundaryConditionsTests, PleuralPressureGroupsPerDefinition)
  {
    skip_if_parallel();

    // Unlike the function-valued types, two pleural pressure definitions never share a model:
    // they carry their own parameters and so evaluate to different values.
    auto fixture = make_fixture();
    fixture.bc_nodes = {{1, {0}}, {2, {2}}};
    fixture.parameters.boundary_conditions.pressure.clear();
    fixture.parameters.boundary_conditions.flow.clear();
    fixture.parameters.boundary_conditions.volume_dependent_pleural_pressure = {
        make_pleural_pressure_definition(1), make_pleural_pressure_definition(2, 2.0, 6.0)};

    Core::Utils::FunctionManager function_manager;
    auto boundary_conditions = create_boundary_conditions_from_fixture(fixture, function_manager);

    ASSERT_EQ(boundary_conditions.models.size(), 2u);
    for (const auto& model : boundary_conditions.models)
    {
      EXPECT_EQ(model.constrained_variable, ConstrainedVariable::Pressure);
      ASSERT_TRUE(std::holds_alternative<VolumeDependentPleuralPressure>(model.value_model));
      EXPECT_EQ(model.data.size(), 1u);
    }
    const auto residual_volume_of = [](const BoundaryConditionModel& model)
    { return std::get<VolumeDependentPleuralPressure>(model.value_model).residual_volume; };
    EXPECT_DOUBLE_EQ(residual_volume_of(boundary_conditions.models[0]), 1.0);
    EXPECT_DOUBLE_EQ(residual_volume_of(boundary_conditions.models[1]), 2.0);
  }

  TEST(BoundaryConditionsTests, PleuralPressureRequestsTerminalUnitVolume)
  {
    skip_if_parallel();

    // The global reduction computing the total volume is skipped unless a condition asks for it.
    {
      auto fixture = make_fixture();
      auto function_manager = make_function_manager({2.5, -1.0});
      auto boundary_conditions = create_boundary_conditions_from_fixture(fixture, function_manager);
      EXPECT_FALSE(boundary_conditions.requires_total_terminal_unit_volume);
    }

    {
      auto fixture = make_fixture();
      fixture.set_bc_input(make_single_pleural_bc_parameters(0));
      Core::Utils::FunctionManager function_manager;
      auto boundary_conditions = create_boundary_conditions_from_fixture(fixture, function_manager);
      EXPECT_TRUE(boundary_conditions.requires_total_terminal_unit_volume);
    }
  }

  TEST(BoundaryConditionsTests, PleuralPressureClashesWithPressureOnSameNode)
  {
    skip_if_parallel();

    // Both constrain the pressure dof of the same node, so they must be rejected even though
    // their boundary condition types differ.
    auto fixture = make_fixture();
    fixture.set_bc_input(make_single_pleural_bc_parameters(0));
    fixture.bc_nodes[2] = {0};
    fixture.parameters.boundary_conditions.pressure = {make_definition(2, 1)};

    auto function_manager = make_function_manager({1.0});
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        create_boundary_conditions_from_fixture(fixture, function_manager), Core::Exception,
        "Multiple pressure boundary conditions assigned to node 0");
  }

  TEST(BoundaryConditionsTests, PleuralPressureRejectsCapacityBelowResidualVolume)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    fixture.set_bc_input(make_single_pleural_bc_parameters(0, 5.0, 5.0));

    Core::Utils::FunctionManager function_manager;
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        create_boundary_conditions_from_fixture(fixture, function_manager), Core::Exception,
        "requires total_lung_capacity > residual_volume");
  }

  TEST(BoundaryConditionsTests, CreateBoundaryConditionsDuplicateTypeThrows)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    fixture.set_bc_input(make_duplicate_type_parameters());

    BoundaryConditionContainer boundary_conditions;
    // Both duplicate definitions share function id 1, so the first node's model can be created
    // before the duplicate-assignment check on the second definition throws.
    auto function_manager = make_function_manager({1.0});
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        create_boundary_conditions(*fixture.discretization, fixture.parameters, fixture.bc_nodes,
            fixture.ele_ids_per_node, fixture.global_dof_per_ele, fixture.first_global_dof_of_ele,
            function_manager, boundary_conditions),
        Core::Exception, "Multiple pressure boundary conditions assigned to node");
  }

  TEST(BoundaryConditionsTests, CreateBoundaryConditionsUndefinedMeshIdThrows)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    fixture.set_bc_input(make_single_bc_parameters(0, ConstrainedVariable::Pressure));
    // The mesh refers to a definition that the input file does not provide.
    fixture.bc_nodes[7] = {2};

    BoundaryConditionContainer boundary_conditions;
    Core::Utils::FunctionManager function_manager;
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        create_boundary_conditions(*fixture.discretization, fixture.parameters, fixture.bc_nodes,
            fixture.ele_ids_per_node, fixture.global_dof_per_ele, fixture.first_global_dof_of_ele,
            function_manager, boundary_conditions),
        Core::Exception, "no definition with this id exists in the input file");
  }

  TEST(BoundaryConditionsTests, CreateBoundaryConditionsUnusedDefinitionThrows)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    auto input = make_single_bc_parameters(0, ConstrainedVariable::Pressure);
    // The input file defines a condition that no node of the mesh refers to.
    input.parameters.boundary_conditions.pressure.push_back(make_definition(2, 1));
    fixture.set_bc_input(std::move(input));

    BoundaryConditionContainer boundary_conditions;
    Core::Utils::FunctionManager function_manager;
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        create_boundary_conditions(*fixture.discretization, fixture.parameters, fixture.bc_nodes,
            fixture.ele_ids_per_node, fixture.global_dof_per_ele, fixture.first_global_dof_of_ele,
            function_manager, boundary_conditions),
        Core::Exception, "is not used by any node of the mesh");
  }

  TEST(BoundaryConditionsTests, CreateBoundaryConditionsDuplicateDefinitionIdThrows)
  {
    skip_if_parallel();

    auto fixture = make_fixture();
    auto input = make_single_bc_parameters(0, ConstrainedVariable::Pressure);
    input.parameters.boundary_conditions.flow.push_back(make_definition(1, 1));
    fixture.set_bc_input(std::move(input));

    BoundaryConditionContainer boundary_conditions;
    Core::Utils::FunctionManager function_manager;
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        create_boundary_conditions(*fixture.discretization, fixture.parameters, fixture.bc_nodes,
            fixture.ele_ids_per_node, fixture.global_dof_per_ele, fixture.first_global_dof_of_ele,
            function_manager, boundary_conditions),
        Core::Exception, "is defined more than once");
  }
}  // namespace
