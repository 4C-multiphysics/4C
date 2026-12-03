// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_reduced_lung_system.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_io_input_field.hpp"
#include "4C_linalg_map.hpp"
#include "4C_rebalance.hpp"
#include "4C_reduced_lung_test_utils_test.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <numbers>
#include <unordered_map>
#include <variant>
#include <vector>

namespace
{
  using namespace FourC;
  using namespace FourC::ReducedLung;

  ReducedLungParameters make_setup_model_parameters()
  {
    ReducedLungParameters params{};
    params.air_properties = {
        .density = 1.176e-06,
        .dynamic_viscosity = 1.79105e-05,
    };

    params.lung_tree.airways.radius =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{1, 1.0}, {2, 0.9}});
    params.lung_tree.airways.flow_model.resistance_type =
        Core::IO::InputField<ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType>(
            std::unordered_map<int,
                ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType>{
                {1, ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType::Linear},
                {2, ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType::Linear},
            });
    params.lung_tree.airways.flow_model.include_inertia =
        Core::IO::InputField<bool>(std::unordered_map<int, bool>{{1, false}, {2, true}});
    params.lung_tree.airways.wall_model_type =
        Core::IO::InputField<ReducedLungParameters::LungTree::Airways::WallModelType>(
            std::unordered_map<int, ReducedLungParameters::LungTree::Airways::WallModelType>{
                {1, ReducedLungParameters::LungTree::Airways::WallModelType::Rigid},
                {2, ReducedLungParameters::LungTree::Airways::WallModelType::KelvinVoigt},
            });
    params.lung_tree.airways.wall_model.kelvin_voigt.elasticity.wall_poisson_ratio =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{2, 0.3}});
    params.lung_tree.airways.wall_model.kelvin_voigt.elasticity.wall_elasticity =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{2, 50000.0}});
    params.lung_tree.airways.wall_model.kelvin_voigt.elasticity.wall_thickness =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{2, 0.001}});
    params.lung_tree.airways.wall_model.kelvin_voigt.viscosity.viscous_time_constant =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{2, 0.01}});
    params.lung_tree.airways.wall_model.kelvin_voigt.viscosity.viscous_phase_shift =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{2, 0.0}});

    params.lung_tree.terminal_units.v0 = Core::IO::InputField<double>(
        std::unordered_map<int, double>{{3, 4.0 / 3.0 * std::numbers::pi}});
    params.lung_tree.terminal_units.rheological_model.rheological_model_type = Core::IO::InputField<
        ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel::RheologicalModelType>(
        std::unordered_map<int,
            ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel::RheologicalModelType>{
            {3, ReducedLungParameters::LungTree::TerminalUnits::RheologicalModel::
                    RheologicalModelType::KelvinVoigt}});
    params.lung_tree.terminal_units.rheological_model.kelvin_voigt.viscosity_kelvin_voigt_eta =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{3, 0.0}});
    params.lung_tree.terminal_units.elasticity_model.elasticity_model_type = Core::IO::InputField<
        ReducedLungParameters::LungTree::TerminalUnits::ElasticityModel::ElasticityModelType>(
        std::unordered_map<int,
            ReducedLungParameters::LungTree::TerminalUnits::ElasticityModel::ElasticityModelType>{
            {3, ReducedLungParameters::LungTree::TerminalUnits::ElasticityModel::
                    ElasticityModelType::Linear}});
    params.lung_tree.terminal_units.elasticity_model.linear.elasticity_e =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{3, 2.0}});

    return params;
  }

  ReducedLungParameters make_revisited_airway_model_parameters()
  {
    ReducedLungParameters params{};
    params.air_properties = {
        .density = 1.176e-06,
        .dynamic_viscosity = 1.79105e-05,
    };

    params.lung_tree.airways.radius = Core::IO::InputField<double>(
        std::unordered_map<int, double>{{1, 1.0}, {2, 0.9}, {3, 0.8}, {4, 0.7}});
    params.lung_tree.airways.flow_model.resistance_type =
        Core::IO::InputField<ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType>(
            std::unordered_map<int,
                ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType>{
                {1, ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType::Linear},
                {2, ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType::Linear},
                {3, ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType::Linear},
                {4, ReducedLungParameters::LungTree::Airways::FlowModel::ResistanceType::Linear}});
    params.lung_tree.airways.flow_model.include_inertia = Core::IO::InputField<bool>(
        std::unordered_map<int, bool>{{1, false}, {2, false}, {3, false}, {4, false}});

    params.lung_tree.airways.wall_model_type =
        Core::IO::InputField<ReducedLungParameters::LungTree::Airways::WallModelType>(
            std::unordered_map<int, ReducedLungParameters::LungTree::Airways::WallModelType>{
                {1, ReducedLungParameters::LungTree::Airways::WallModelType::Rigid},
                {2, ReducedLungParameters::LungTree::Airways::WallModelType::KelvinVoigt},
                {3, ReducedLungParameters::LungTree::Airways::WallModelType::Rigid},
                {4, ReducedLungParameters::LungTree::Airways::WallModelType::Rigid}});
    params.lung_tree.airways.wall_model.kelvin_voigt.elasticity.wall_poisson_ratio =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{2, 0.3}});
    params.lung_tree.airways.wall_model.kelvin_voigt.elasticity.wall_elasticity =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{2, 50000.0}});
    params.lung_tree.airways.wall_model.kelvin_voigt.elasticity.wall_thickness =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{2, 0.001}});
    params.lung_tree.airways.wall_model.kelvin_voigt.viscosity.viscous_time_constant =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{2, 0.01}});
    params.lung_tree.airways.wall_model.kelvin_voigt.viscosity.viscous_phase_shift =
        Core::IO::InputField<double>(std::unordered_map<int, double>{{2, 0.0}});

    return params;
  }

  TEST(ReducedLungSystemTests, NumberElementDofsInElementOrder)
  {
    auto discretization =
        ReducedLung::TestUtils::make_chain_discretization("dof_numbering_test", 3);

    const auto element_dofs = number_element_dofs(*discretization, {{0, 3}, {1, 4}, {2, 3}});

    // Every rank gets the dofs of its own elements, numbered in the order of all elements.
    const std::map<int, std::pair<int, int>> expected{{0, {0, 3}}, {1, {3, 4}}, {2, {7, 3}}};
    for (const auto& [element_id, dofs] : element_dofs)
    {
      EXPECT_EQ(std::make_pair(dofs.first, dofs.count), expected.at(element_id));
    }
    EXPECT_EQ(
        Core::Communication::sum_all(static_cast<int>(element_dofs.size()), MPI_COMM_WORLD), 3);
  }

  TEST(ReducedLungSystemTests, AssignGlobalDofIdsAssignsExpectedLayouts)
  {
    Airways::AirwayContainer airways;
    Airways::AirwayModel rigid_airway_model;
    rigid_airway_model.data.global_element_id = {10, 30};
    airways.models.push_back(rigid_airway_model);

    Airways::AirwayModel compliant_airway_model;
    compliant_airway_model.data.global_element_id = {20};
    compliant_airway_model.wall_model = Airways::KelvinVoigtWall{};
    airways.models.push_back(compliant_airway_model);

    TerminalUnits::TerminalUnitContainer terminal_units;
    TerminalUnits::TerminalUnitModel terminal_model;
    terminal_model.data.global_element_id = {40, 50};
    terminal_units.models.push_back(terminal_model);

    const std::map<int, ElementDofs> element_dofs{{10, {.first = 0, .count = 3}},
        {20, {.first = 3, .count = 4}}, {30, {.first = 7, .count = 3}},
        {40, {.first = 10, .count = 3}}, {50, {.first = 13, .count = 3}}};

    Airways::assign_global_dof_ids(airways, element_dofs);
    TerminalUnits::assign_global_dof_ids(terminal_units, element_dofs);

    const auto& rigid_data = airways.models[0].data;
    EXPECT_EQ(rigid_data.gid_p1, (std::vector<int>{0, 7}));
    EXPECT_EQ(rigid_data.gid_p2, (std::vector<int>{1, 8}));
    EXPECT_EQ(rigid_data.gid_q1, (std::vector<int>{2, 9}));
    EXPECT_TRUE(rigid_data.gid_q2.empty());

    const auto& compliant_data = airways.models[1].data;
    EXPECT_EQ(compliant_data.gid_p1, (std::vector<int>{3}));
    EXPECT_EQ(compliant_data.gid_p2, (std::vector<int>{4}));
    EXPECT_EQ(compliant_data.gid_q1, (std::vector<int>{5}));
    EXPECT_EQ(compliant_data.gid_q2, (std::vector<int>{6}));

    const auto& terminal_data = terminal_units.models[0].data;
    EXPECT_EQ(terminal_data.gid_p1, (std::vector<int>{10, 13}));
    EXPECT_EQ(terminal_data.gid_p2, (std::vector<int>{11, 14}));
    EXPECT_EQ(terminal_data.gid_q, (std::vector<int>{12, 15}));
  }

  TEST(ReducedLungSystemTests, AirwaysAssignLocalEquationAndDofIds)
  {
    Airways::AirwayContainer airways;

    Airways::AirwayModel rigid_airway_model;
    rigid_airway_model.data.global_element_id = {10, 30};
    rigid_airway_model.data.gid_p1 = {10, 30};
    rigid_airway_model.data.gid_p2 = {11, 31};
    rigid_airway_model.data.gid_q1 = {12, 32};
    airways.models.push_back(rigid_airway_model);

    Airways::AirwayModel compliant_airway_model;
    compliant_airway_model.data.global_element_id = {20};
    compliant_airway_model.wall_model = Airways::KelvinVoigtWall{};
    compliant_airway_model.data.gid_p1 = {20};
    compliant_airway_model.data.gid_p2 = {21};
    compliant_airway_model.data.gid_q1 = {22};
    compliant_airway_model.data.gid_q2 = {23};
    airways.models.push_back(compliant_airway_model);

    int n_local_equations = 5;
    Airways::assign_local_equation_ids(airways, n_local_equations);

    EXPECT_EQ(airways.models[0].data.local_row_id, (std::vector<int>{5, 6}));
    EXPECT_EQ(airways.models[1].data.local_row_id, (std::vector<int>{7}));
    EXPECT_EQ(n_local_equations, 9);

    const std::array<int, 10> global_dofs{20, 21, 22, 23, 10, 11, 12, 30, 31, 32};
    const Core::LinAlg::Map locally_relevant_dof_map(
        -1, global_dofs.size(), global_dofs.data(), 0, MPI_COMM_WORLD);
    Airways::assign_local_dof_ids(airways, locally_relevant_dof_map);

    EXPECT_EQ(airways.models[0].data.lid_p1, (std::vector<int>{4, 7}));
    EXPECT_EQ(airways.models[0].data.lid_p2, (std::vector<int>{5, 8}));
    EXPECT_EQ(airways.models[0].data.lid_q1, (std::vector<int>{6, 9}));
    EXPECT_TRUE(airways.models[0].data.lid_q2.empty());

    EXPECT_EQ(airways.models[1].data.lid_p1, (std::vector<int>{0}));
    EXPECT_EQ(airways.models[1].data.lid_p2, (std::vector<int>{1}));
    EXPECT_EQ(airways.models[1].data.lid_q1, (std::vector<int>{2}));
    EXPECT_EQ(airways.models[1].data.lid_q2, (std::vector<int>{3}));
  }

  TEST(ReducedLungSystemTests, TerminalUnitsAssignLocalEquationAndDofIds)
  {
    TerminalUnits::TerminalUnitContainer terminal_units;

    TerminalUnits::TerminalUnitModel terminal_model_a;
    terminal_model_a.data.global_element_id = {100, 200};
    terminal_model_a.data.gid_p1 = {1000, 2000};
    terminal_model_a.data.gid_p2 = {1001, 2001};
    terminal_model_a.data.gid_q = {1002, 2002};
    terminal_units.models.push_back(terminal_model_a);

    TerminalUnits::TerminalUnitModel terminal_model_b;
    terminal_model_b.data.global_element_id = {300};
    terminal_model_b.data.gid_p1 = {3000};
    terminal_model_b.data.gid_p2 = {3001};
    terminal_model_b.data.gid_q = {3002};
    terminal_units.models.push_back(terminal_model_b);

    int n_local_equations = 3;
    TerminalUnits::assign_local_equation_ids(terminal_units, n_local_equations);

    EXPECT_EQ(terminal_units.models[0].data.local_row_id, (std::vector<int>{3, 4}));
    EXPECT_EQ(terminal_units.models[1].data.local_row_id, (std::vector<int>{5}));
    EXPECT_EQ(n_local_equations, 6);

    const std::array<int, 9> global_dofs{3000, 3001, 3002, 1000, 1001, 1002, 2000, 2001, 2002};
    const Core::LinAlg::Map locally_relevant_dof_map(
        -1, global_dofs.size(), global_dofs.data(), 0, MPI_COMM_WORLD);
    TerminalUnits::assign_local_dof_ids(terminal_units, locally_relevant_dof_map);

    EXPECT_EQ(terminal_units.models[0].data.lid_p1, (std::vector<int>{3, 6}));
    EXPECT_EQ(terminal_units.models[0].data.lid_p2, (std::vector<int>{4, 7}));
    EXPECT_EQ(terminal_units.models[0].data.lid_q, (std::vector<int>{5, 8}));

    EXPECT_EQ(terminal_units.models[1].data.lid_p1, (std::vector<int>{0}));
    EXPECT_EQ(terminal_units.models[1].data.lid_p2, (std::vector<int>{1}));
    EXPECT_EQ(terminal_units.models[1].data.lid_q, (std::vector<int>{2}));
  }

  TEST(ReducedLungSystemTests, CreateLocalElementModelsBuildsModelContainers)
  {
    const auto params = make_setup_model_parameters();
    auto discretization =
        ReducedLung::TestUtils::make_chain_discretization("local_element_models_test", 3);

    Airways::AirwayContainer airways;
    TerminalUnits::TerminalUnitContainer terminal_units;

    using ElementType = ReducedLungParameters::LungTree::ElementType;
    const std::vector element_types{
        ElementType::Airway, ElementType::Airway, ElementType::TerminalUnit};
    const auto dof_per_ele = create_local_element_models(
        *discretization, params, element_types, airways, terminal_units);

    EXPECT_EQ(dof_per_ele, (std::map<int, int>{{0, 3}, {1, 4}, {2, 3}}));

    ASSERT_EQ(airways.models.size(), 2u);
    bool found_rigid_model = false;
    bool found_kelvin_voigt_model = false;
    for (const auto& model : airways.models)
    {
      ASSERT_EQ(model.data.number_of_elements(), 1u);
      if (std::holds_alternative<Airways::RigidWall>(model.wall_model))
      {
        found_rigid_model = true;
        EXPECT_EQ(Airways::n_state_equations(model), 1);
        EXPECT_EQ(model.data.global_element_id[0], 0);
      }
      if (std::holds_alternative<Airways::KelvinVoigtWall>(model.wall_model))
      {
        found_kelvin_voigt_model = true;
        EXPECT_EQ(Airways::n_state_equations(model), 2);
        EXPECT_EQ(model.data.global_element_id[0], 1);
      }
    }
    EXPECT_TRUE(found_rigid_model);
    EXPECT_TRUE(found_kelvin_voigt_model);

    ASSERT_EQ(terminal_units.models.size(), 1u);
    EXPECT_EQ(terminal_units.models[0].data.global_element_id, (std::vector<int>{2}));
  }

  TEST(ReducedLungSystemTests, CreateLocalElementModelsUsesSelectedModelStateCount)
  {
    const auto params = make_revisited_airway_model_parameters();
    auto discretization =
        ReducedLung::TestUtils::make_chain_discretization("revisited_airway_model_test", 4);

    Airways::AirwayContainer airways;
    TerminalUnits::TerminalUnitContainer terminal_units;

    using ElementType = ReducedLungParameters::LungTree::ElementType;
    const std::vector element_types(4, ElementType::Airway);
    const auto dof_per_ele = create_local_element_models(
        *discretization, params, element_types, airways, terminal_units);

    EXPECT_EQ(dof_per_ele, (std::map<int, int>{{0, 3}, {1, 4}, {2, 3}, {3, 3}}));

    ASSERT_EQ(airways.models.size(), 2u);
  }

  TEST(ReducedLungSystemTests, CollectAdjacentElementsSeesAllElementsAtANode)
  {
    auto discretization =
        ReducedLung::TestUtils::make_bifurcation_discretization("adjacent_elements_test");
    const auto adjacent_elements = collect_adjacent_elements(
        *discretization, number_element_dofs(*discretization, {{0, 3}, {1, 3}, {2, 4}}));

    // Every rank sees the nodes of its own elements.
    for (const auto& [node_id, elements] : adjacent_elements)
    {
      std::vector<int> element_ids;
      for (const auto& element : elements) element_ids.push_back(element.element_id);
      if (node_id == 1)
      {
        EXPECT_EQ(element_ids, (std::vector<int>{0, 1, 2}));
        EXPECT_FALSE(elements[0].starts_here);
        EXPECT_TRUE(elements[1].starts_here);
        EXPECT_TRUE(elements[2].starts_here);
        EXPECT_EQ(elements[2].dofs.first, 6);
        EXPECT_EQ(elements[2].dofs.q_out(), 9);
      }
      else
      {
        EXPECT_EQ(elements.size(), 1u);
      }
    }
  }
}  // namespace
