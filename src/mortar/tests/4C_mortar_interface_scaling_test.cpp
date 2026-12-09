// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_fem_discretization.hpp"
#include "4C_mortar_coupling3d.hpp"
#include "4C_mortar_element.hpp"
#include "4C_mortar_input.hpp"
#include "4C_mortar_integrator.hpp"
#include "4C_mortar_node.hpp"
#include "4C_utils_parameter_list.hpp"
#include "4C_utils_singleton_owner.hpp"

#include <array>
#include <memory>
#include <vector>

namespace
{
  using namespace FourC;

  Teuchos::ParameterList create_integrator_parameters(
      const Mortar::ShapeFcn multiplier_shape, const Mortar::LagMultQuad multiplier_interpolation)
  {
    Teuchos::ParameterList params;

    params.set("DIMENSION", 3);

    Core::Utils::add_enum_class_to_parameter_list("LM_SHAPEFCN", multiplier_shape, params);
    Core::Utils::add_enum_class_to_parameter_list("LM_QUAD", multiplier_interpolation, params);
    Core::Utils::add_enum_class_to_parameter_list(
        "LM_DUAL_CONSISTENT", Mortar::consistent_none, params);
    Core::Utils::add_enum_class_to_parameter_list("ALGORITHM", Mortar::algorithm_mortar, params);
    Core::Utils::add_enum_class_to_parameter_list("INTTYPE", Mortar::inttype_segments, params);
    Core::Utils::add_enum_class_to_parameter_list(
        "TRIANGULATION", Mortar::triangulation_center, params);

    params.set("NUMGP_PER_DIM", 0);

    return params;
  }

  void integrate_linear_interface(const Mortar::ShapeFcn multiplier_shape,
      Core::FE::Discretization& discretization, Mortar::Element& source_element,
      Mortar::Element& target_element)
  {
    Teuchos::ParameterList params =
        create_integrator_parameters(multiplier_shape, Mortar::lagmult_quad);

    // Mortar::Integrator::impl creates the integrator only once per element pair and keeps the
    // parameters of the first call, so reset it to use the parameters of the current test
    Mortar::IntegratorCalc<Core::FE::CellType::quad4, Core::FE::CellType::quad4>::instance(
        Core::Utils::SingletonAction::destruct, params);

    Mortar::Coupling3dManager(discretization, 3, false, params, &source_element, {&target_element})
        .evaluate_coupling(nullptr);
  }


  class InterfaceScalingTest : public testing::Test
  {
   protected:
    std::shared_ptr<Core::FE::Discretization> discretization_;

    std::vector<std::shared_ptr<Mortar::Node>> source_nodes_;
    std::vector<std::shared_ptr<Mortar::Node>> target_nodes_;

    std::shared_ptr<Mortar::Element> source_element_;
    std::shared_ptr<Mortar::Element> target_element_;

    void set_up_interface(const Core::FE::CellType cell_type,
        const std::vector<std::array<double, 3>>& source_coordinates,
        const std::vector<std::array<double, 3>>& target_coordinates)
    {
      discretization_ =
          std::make_shared<Core::FE::Discretization>("interface_scaling_test", MPI_COMM_WORLD, 3);

      const int number_of_nodes_per_element = static_cast<int>(source_coordinates.size());
      const int owner = 0;

      std::vector<int> source_node_ids(number_of_nodes_per_element);
      std::vector<int> target_node_ids(number_of_nodes_per_element);

      for (int i = 0; i < number_of_nodes_per_element; ++i)
      {
        const int source_node_id = i;
        const int target_node_id = number_of_nodes_per_element + i;

        source_node_ids[i] = source_node_id;
        target_node_ids[i] = target_node_id;

        const std::vector<int> source_dofs = {
            3 * source_node_id, 3 * source_node_id + 1, 3 * source_node_id + 2};
        const std::vector<int> target_dofs = {
            3 * target_node_id, 3 * target_node_id + 1, 3 * target_node_id + 2};

        source_nodes_.push_back(std::make_shared<Mortar::Node>(
            source_node_id, source_coordinates[i], owner, source_dofs, true));
        target_nodes_.push_back(std::make_shared<Mortar::Node>(
            target_node_id, target_coordinates[i], owner, target_dofs, false));

        discretization_->add_node(source_coordinates[i], source_node_id, source_nodes_[i]);
        discretization_->add_node(target_coordinates[i], target_node_id, target_nodes_[i]);
      }

      source_element_ = std::make_shared<Mortar::Element>(
          0, owner, cell_type, number_of_nodes_per_element, source_node_ids.data(), true);
      target_element_ = std::make_shared<Mortar::Element>(
          1, owner, cell_type, number_of_nodes_per_element, target_node_ids.data(), false);

      discretization_->add_element(source_element_);
      discretization_->add_element(target_element_);
      discretization_->fill_complete(Core::FE::OptionsFillComplete::none());

      for (auto& node : source_nodes_) node->initialize_data_container();
      for (auto& node : target_nodes_) node->initialize_data_container();

      source_element_->initialize_data_container();
      target_element_->initialize_data_container();

      // the segment-based coupling needs the element areas
      source_element_->mo_data().area() = source_element_->compute_area();
      target_element_->mo_data().area() = target_element_->compute_area();
    }

    void set_up_quad4_interface()
    {
      // Counter-clockwise quad4 ordering.
      const std::vector<std::array<double, 3>> source_coordinates = {
          std::array<double, 3>{0.0, 0.0, 0.0}, std::array<double, 3>{1.0, 0.0, 0.0},
          std::array<double, 3>{1.0, 1.0, 0.0}, std::array<double, 3>{0.0, 1.0, 0.0}};

      // The coupling requires opposite orientations, so the target element is clockwise.
      const std::vector<std::array<double, 3>> target_coordinates = {
          std::array<double, 3>{0.0, 0.0, 0.0}, std::array<double, 3>{0.0, 1.0, 0.0},
          std::array<double, 3>{1.0, 1.0, 0.0}, std::array<double, 3>{1.0, 0.0, 0.0}};

      set_up_interface(Core::FE::CellType::quad4, source_coordinates, target_coordinates);
    }

    void check_interface_scaling(const std::vector<std::vector<double>>& expected_d,
        const std::vector<double>& expected_nodal_weights, const bool weights_equal_d_row_sums,
        const double tolerance) const
    {
      const auto get_d_entry = [](Mortar::Node& row_node, const int column_node_id)
      {
        double entry = 0.0;
        for (const auto& [stored_column_id, value] : row_node.mo_data().get_d())
          if (stored_column_id == column_node_id) entry += value;

        return entry;
      };

      double total_interface_weight = 0.0;
      for (std::size_t row = 0; row < source_nodes_.size(); ++row)
      {
        Mortar::Node& source_node = *source_nodes_[row];
        const double interface_weight = source_node.mo_data().interface_weight();

        double d_row_sum = 0.0;
        for (std::size_t column = 0; column < source_nodes_.size(); ++column)
        {
          const double actual_d_entry = get_d_entry(source_node, source_nodes_[column]->id());
          EXPECT_NEAR(actual_d_entry, expected_d[row][column], tolerance)
              << "Unexpected D entry in row " << row << ", column " << column;
          d_row_sum += actual_d_entry;
        }

        EXPECT_NEAR(interface_weight, expected_nodal_weights[row], tolerance);
        if (weights_equal_d_row_sums)
        {
          EXPECT_NEAR(interface_weight, d_row_sum, tolerance);
        }

        total_interface_weight += interface_weight;
      }

      EXPECT_NEAR(total_interface_weight, 1.0, tolerance);
    }
  };


  TEST_F(InterfaceScalingTest, IntegratesUnitQuadWithDualMultipliers)
  {
    set_up_quad4_interface();
    integrate_linear_interface(
        Mortar::shape_dual, *discretization_, *source_element_, *target_element_);

    constexpr double tolerance = 1.0e-10;
    const std::vector<double> expected_nodal_weights(4, 1.0 / 4.0);

    const std::vector<std::vector<double>> expected_d = {
        {0.25, 0.00, 0.00, 0.00},
        {0.00, 0.25, 0.00, 0.00},
        {0.00, 0.00, 0.25, 0.00},
        {0.00, 0.00, 0.00, 0.25},
    };

    check_interface_scaling(expected_d, expected_nodal_weights, true, tolerance);
  }


  TEST_F(InterfaceScalingTest, IntegratesUnitQuadWithStandardMultipliers)
  {
    set_up_quad4_interface();
    integrate_linear_interface(
        Mortar::shape_standard, *discretization_, *source_element_, *target_element_);

    constexpr double tolerance = 1.0e-10;
    const std::vector<double> expected_nodal_weights(4, 1.0 / 4.0);

    const std::vector<std::vector<double>> expected_d = {
        {4.0 / 36.0, 2.0 / 36.0, 1.0 / 36.0, 2.0 / 36.0},
        {2.0 / 36.0, 4.0 / 36.0, 2.0 / 36.0, 1.0 / 36.0},
        {1.0 / 36.0, 2.0 / 36.0, 4.0 / 36.0, 2.0 / 36.0},
        {2.0 / 36.0, 1.0 / 36.0, 2.0 / 36.0, 4.0 / 36.0},
    };

    check_interface_scaling(expected_d, expected_nodal_weights, true, tolerance);
  }

}  // namespace
