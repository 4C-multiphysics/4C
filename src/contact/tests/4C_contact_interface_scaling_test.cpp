// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_contact_coupling3d.hpp"
#include "4C_contact_element.hpp"
#include "4C_contact_input.hpp"
#include "4C_contact_integrator.hpp"
#include "4C_contact_node.hpp"
#include "4C_contact_wear_input.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_linalg_serialdensematrix.hpp"
#include "4C_linalg_serialdensevector.hpp"
#include "4C_mortar_input.hpp"
#include "4C_utils_parameter_list.hpp"

#include <array>
#include <memory>
#include <numeric>
#include <vector>

namespace
{
  using namespace FourC;

  class TestableContactIntegrator : public CONTACT::Integrator
  {
   public:
    using CONTACT::Integrator::gp_dm;
    using CONTACT::Integrator::Integrator;
  };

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
    Core::Utils::add_enum_class_to_parameter_list(
        "STRATEGY", CONTACT::SolvingStrategy::lagmult, params);
    Core::Utils::add_enum_class_to_parameter_list("WEARLAW", Wear::wear_none, params);
    Core::Utils::add_enum_class_to_parameter_list("INTTYPE", Mortar::inttype_segments, params);
    Core::Utils::add_enum_class_to_parameter_list(
        "TRIANGULATION", Mortar::triangulation_center, params);

    params.set("GP_SLIP_INCR", false);
    params.set("CPP_NORMALS", false);
    params.set("SSWEAR", false);
    params.set("SSSLIP", 0.0);
    params.set("NONSMOOTH_CONTACT_SURFACE", false);
    params.set("NONSMOOTH_GEOMETRIES", false);
    params.set("NUMGP_PER_DIM", 0);

    return params;
  }

  void integrate_linear_interface(const Mortar::ShapeFcn multiplier_shape,
      CONTACT::Element& source_element, CONTACT::Element& target_element)
  {
    Teuchos::ParameterList params =
        create_integrator_parameters(multiplier_shape, Mortar::lagmult_quad);
    TestableContactIntegrator integrator(params, Core::FE::CellType::quad4, MPI_COMM_WORLD);

    constexpr int number_of_nodes = 4;

    Core::LinAlg::SerialDenseVector source_values(number_of_nodes);
    Core::LinAlg::SerialDenseVector target_values(number_of_nodes);
    Core::LinAlg::SerialDenseVector multiplier_values(number_of_nodes);

    Core::LinAlg::SerialDenseMatrix source_derivatives(number_of_nodes, 2);
    Core::LinAlg::SerialDenseMatrix target_derivatives(number_of_nodes, 2);
    Core::LinAlg::SerialDenseMatrix multiplier_derivatives(number_of_nodes, 2);

    bool boundary_modification = false;

    for (int gp = 0; gp < integrator.n_gp(); ++gp)
    {
      double xi[2] = {integrator.coordinate(gp, 0), integrator.coordinate(gp, 1)};

      source_element.evaluate_shape(xi, source_values, source_derivatives, number_of_nodes);
      target_element.evaluate_shape(xi, target_values, target_derivatives, number_of_nodes);
      source_element.evaluate_shape_lag_mult(
          multiplier_shape, xi, multiplier_values, multiplier_derivatives, number_of_nodes);

      double jacobian = source_element.jacobian(xi);
      double quadrature_weight = integrator.weight(gp);

      integrator.gp_dm(source_element, target_element, multiplier_values, source_values,
          target_values, jacobian, quadrature_weight, boundary_modification);
    }
  }


  void integrate_quadratic_interface(const Mortar::ShapeFcn multiplier_shape,
      const Mortar::LagMultQuad multiplier_interpolation, Core::FE::Discretization& discretization,
      CONTACT::Element& source_element, CONTACT::Element& target_element)
  {
    // linear interpolation: as in Mortar::Interface::initialize_lag_mult_lin, only the vertex
    // nodes carry Lagrange multipliers and the middle nodes are treated as target nodes
    if (multiplier_interpolation == Mortar::lagmult_lin)
    {
      for (int i = 4; i < source_element.num_node(); ++i)
      {
        auto* node = dynamic_cast<CONTACT::Node*>(source_element.nodes()[i]);
        node->set_bound() = true;
        node->set_source() = false;
      }
    }

    Teuchos::ParameterList params =
        create_integrator_parameters(multiplier_shape, multiplier_interpolation);

    CONTACT::Coupling3dQuadManager(
        discretization, 3, true, params, &source_element, {&target_element})
        .evaluate_coupling(nullptr);
  }

  class InterfaceScalingTest : public testing::Test
  {
   protected:
    std::shared_ptr<Core::FE::Discretization> discretization_;

    std::vector<std::shared_ptr<CONTACT::Node>> source_nodes_;
    std::vector<std::shared_ptr<CONTACT::Node>> target_nodes_;

    std::shared_ptr<CONTACT::Element> source_element_;
    std::shared_ptr<CONTACT::Element> target_element_;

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

        source_nodes_.push_back(std::make_shared<CONTACT::Node>(
            source_node_id, source_coordinates[i], owner, source_dofs, true, false));
        target_nodes_.push_back(std::make_shared<CONTACT::Node>(
            target_node_id, target_coordinates[i], owner, target_dofs, false, false));

        discretization_->add_node(source_coordinates[i], source_node_id, source_nodes_[i]);
        discretization_->add_node(target_coordinates[i], target_node_id, target_nodes_[i]);
      }

      source_element_ = std::make_shared<CONTACT::Element>(
          0, owner, cell_type, number_of_nodes_per_element, source_node_ids.data(), true, false);
      target_element_ = std::make_shared<CONTACT::Element>(
          1, owner, cell_type, number_of_nodes_per_element, target_node_ids.data(), false, false);

      discretization_->add_element(source_element_);
      discretization_->add_element(target_element_);
      discretization_->fill_complete(Core::FE::OptionsFillComplete::none());

      for (auto& node : source_nodes_) node->initialize_data_container();
      for (auto& node : target_nodes_) node->initialize_data_container();

      source_element_->initialize_data_container();
      target_element_->initialize_data_container();
    }

    void set_up_quad4_interface()
    {
      // Counter-clockwise quad4 ordering.
      const std::vector<std::array<double, 3>> coordinates = {std::array<double, 3>{0.0, 0.0, 0.0},
          std::array<double, 3>{1.0, 0.0, 0.0}, std::array<double, 3>{1.0, 1.0, 0.0},
          std::array<double, 3>{0.0, 1.0, 0.0}};

      set_up_interface(Core::FE::CellType::quad4, coordinates, coordinates);
    }

    void set_up_quad9_interface()
    {
      // Counter-clockwise quad9 ordering: corners, edge midpoints, center.
      const std::vector<std::array<double, 3>> source_coordinates = {{0.0, 0.0, 0.0},
          {1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}, {0.5, 0.0, 0.0}, {1.0, 0.5, 0.0},
          {0.5, 1.0, 0.0}, {0.0, 0.5, 0.0}, {0.5, 0.5, 0.0}};

      // The coupling requires opposite orientations, so the target element is clockwise.
      const std::vector<std::array<double, 3>> target_coordinates = {{0.0, 0.0, 0.0},
          {0.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.5, 0.0}, {0.5, 1.0, 0.0},
          {1.0, 0.5, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}};

      set_up_interface(Core::FE::CellType::quad9, source_coordinates, target_coordinates);

      // the segment-based coupling needs the element areas, and the contact integration evaluates
      // the gap with the nodal normals of the source side and their linearizations
      source_element_->mo_data().area() = source_element_->compute_area();
      target_element_->mo_data().area() = target_element_->compute_area();
      for (auto& node : source_nodes_) node->build_averaged_normal();
    }

    void check_interface_scaling(const std::vector<std::vector<double>>& expected_d,
        const std::vector<double>& expected_nodal_weights, const bool weights_equal_d_row_sums,
        const double tolerance) const
    {
      const auto get_d_entry = [](CONTACT::Node& row_node, const int column_node_id)
      {
        double entry = 0.0;
        for (const auto& [stored_column_id, value] : row_node.mo_data().get_d())
          if (stored_column_id == column_node_id) entry += value;

        return entry;
      };

      double total_interface_weight = 0.0;
      for (std::size_t row = 0; row < source_nodes_.size(); ++row)
      {
        CONTACT::Node& source_node = *source_nodes_[row];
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
    integrate_linear_interface(Mortar::shape_dual, *source_element_, *target_element_);

    constexpr double tolerance = 1.0e-12;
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
    integrate_linear_interface(Mortar::shape_standard, *source_element_, *target_element_);

    constexpr double tolerance = 1.0e-12;
    const std::vector<double> expected_nodal_weights(4, 1.0 / 4.0);

    const std::vector<std::vector<double>> expected_d = {
        {4.0 / 36.0, 2.0 / 36.0, 1.0 / 36.0, 2.0 / 36.0},
        {2.0 / 36.0, 4.0 / 36.0, 2.0 / 36.0, 1.0 / 36.0},
        {1.0 / 36.0, 2.0 / 36.0, 4.0 / 36.0, 2.0 / 36.0},
        {2.0 / 36.0, 1.0 / 36.0, 2.0 / 36.0, 4.0 / 36.0},
    };

    check_interface_scaling(expected_d, expected_nodal_weights, true, tolerance);
  }


  constexpr double tolerance_segments = 1.0e-10;

  // products of two biquadratic shape functions are not integrated exactly on the integration cells
  constexpr double tolerance_biquadratic_products = 1.0e-5;


  TEST_F(InterfaceScalingTest, IntegratesUnitQuad9WithDualQuadraticMultipliers)
  {
    set_up_quad9_interface();
    integrate_quadratic_interface(Mortar::shape_dual, Mortar::lagmult_quad, *discretization_,
        *source_element_, *target_element_);

    const std::vector<double> expected_nodal_weights = {1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
        1.0 / 36.0, 4.0 / 36.0, 4.0 / 36.0, 4.0 / 36.0, 4.0 / 36.0, 16.0 / 36.0};

    const std::vector<std::vector<double>> expected_d = {
        {1.0 / 36.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 1.0 / 36.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 1.0 / 36.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 1.0 / 36.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 4.0 / 36.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 4.0 / 36.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0 / 36.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0 / 36.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 16.0 / 36.0},
    };

    check_interface_scaling(expected_d, expected_nodal_weights, true, tolerance_segments);
  }


  TEST_F(InterfaceScalingTest, IntegratesUnitQuad9WithStandardQuadraticMultipliers)
  {
    set_up_quad9_interface();
    integrate_quadratic_interface(Mortar::shape_standard, Mortar::lagmult_quad, *discretization_,
        *source_element_, *target_element_);

    const std::vector<double> expected_nodal_weights = {1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
        1.0 / 36.0, 4.0 / 36.0, 4.0 / 36.0, 4.0 / 36.0, 4.0 / 36.0, 16.0 / 36.0};

    const std::vector<std::vector<double>> expected_d = {
        {16.0 / 900.0, -4.0 / 900.0, 1.0 / 900.0, -4.0 / 900.0, 8.0 / 900.0, -2.0 / 900.0,
            -2.0 / 900.0, 8.0 / 900.0, 4.0 / 900.0},
        {-4.0 / 900.0, 16.0 / 900.0, -4.0 / 900.0, 1.0 / 900.0, 8.0 / 900.0, 8.0 / 900.0,
            -2.0 / 900.0, -2.0 / 900.0, 4.0 / 900.0},
        {1.0 / 900.0, -4.0 / 900.0, 16.0 / 900.0, -4.0 / 900.0, -2.0 / 900.0, 8.0 / 900.0,
            8.0 / 900.0, -2.0 / 900.0, 4.0 / 900.0},
        {-4.0 / 900.0, 1.0 / 900.0, -4.0 / 900.0, 16.0 / 900.0, -2.0 / 900.0, -2.0 / 900.0,
            8.0 / 900.0, 8.0 / 900.0, 4.0 / 900.0},
        {8.0 / 900.0, 8.0 / 900.0, -2.0 / 900.0, -2.0 / 900.0, 64.0 / 900.0, 4.0 / 900.0,
            -16.0 / 900.0, 4.0 / 900.0, 32.0 / 900.0},
        {-2.0 / 900.0, 8.0 / 900.0, 8.0 / 900.0, -2.0 / 900.0, 4.0 / 900.0, 64.0 / 900.0,
            4.0 / 900.0, -16.0 / 900.0, 32.0 / 900.0},
        {-2.0 / 900.0, -2.0 / 900.0, 8.0 / 900.0, 8.0 / 900.0, -16.0 / 900.0, 4.0 / 900.0,
            64.0 / 900.0, 4.0 / 900.0, 32.0 / 900.0},
        {8.0 / 900.0, -2.0 / 900.0, -2.0 / 900.0, 8.0 / 900.0, 4.0 / 900.0, -16.0 / 900.0,
            4.0 / 900.0, 64.0 / 900.0, 32.0 / 900.0},
        {4.0 / 900.0, 4.0 / 900.0, 4.0 / 900.0, 4.0 / 900.0, 32.0 / 900.0, 32.0 / 900.0,
            32.0 / 900.0, 32.0 / 900.0, 256.0 / 900.0},
    };

    check_interface_scaling(
        expected_d, expected_nodal_weights, true, tolerance_biquadratic_products);
  }


  TEST_F(InterfaceScalingTest, IntegratesUnitQuad9WithStandardLinearMultipliers)
  {
    set_up_quad9_interface();
    integrate_quadratic_interface(Mortar::shape_standard, Mortar::lagmult_lin, *discretization_,
        *source_element_, *target_element_);

    const std::vector<double> expected_nodal_weights = {
        1.0 / 4.0, 1.0 / 4.0, 1.0 / 4.0, 1.0 / 4.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // the D entries of the middle nodes are moved to M, so the D row sums differ from the weights
    const std::vector<std::vector<double>> expected_d = {
        {4.0 / 180.0, 0.0, 1.0 / 180.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 4.0 / 180.0, 0.0, 1.0 / 180.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {1.0 / 180.0, 0.0, 4.0 / 180.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 1.0 / 180.0, 0.0, 4.0 / 180.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    };

    check_interface_scaling(
        expected_d, expected_nodal_weights, false, tolerance_biquadratic_products);
  }


  TEST_F(InterfaceScalingTest, IntegratesUnitQuad9WithStandardPiecewiseLinearMultipliers)
  {
    set_up_quad9_interface();
    integrate_quadratic_interface(Mortar::shape_standard, Mortar::lagmult_pwlin, *discretization_,
        *source_element_, *target_element_);

    const std::vector<double> expected_nodal_weights = {1.0 / 16.0, 1.0 / 16.0, 1.0 / 16.0,
        1.0 / 16.0, 2.0 / 16.0, 2.0 / 16.0, 2.0 / 16.0, 2.0 / 16.0, 4.0 / 16.0};

    const std::vector<std::vector<double>> expected_d = {
        {49.0 / 2304.0, -7.0 / 2304.0, 1.0 / 2304.0, -7.0 / 2304.0, 42.0 / 2304.0, -6.0 / 2304.0,
            -6.0 / 2304.0, 42.0 / 2304.0, 36.0 / 2304.0},
        {-7.0 / 2304.0, 49.0 / 2304.0, -7.0 / 2304.0, 1.0 / 2304.0, 42.0 / 2304.0, 42.0 / 2304.0,
            -6.0 / 2304.0, -6.0 / 2304.0, 36.0 / 2304.0},
        {1.0 / 2304.0, -7.0 / 2304.0, 49.0 / 2304.0, -7.0 / 2304.0, -6.0 / 2304.0, 42.0 / 2304.0,
            42.0 / 2304.0, -6.0 / 2304.0, 36.0 / 2304.0},
        {-7.0 / 2304.0, 1.0 / 2304.0, -7.0 / 2304.0, 49.0 / 2304.0, -6.0 / 2304.0, -6.0 / 2304.0,
            42.0 / 2304.0, 42.0 / 2304.0, 36.0 / 2304.0},
        {14.0 / 2304.0, 14.0 / 2304.0, -2.0 / 2304.0, -2.0 / 2304.0, 140.0 / 2304.0, 12.0 / 2304.0,
            -20.0 / 2304.0, 12.0 / 2304.0, 120.0 / 2304.0},
        {-2.0 / 2304.0, 14.0 / 2304.0, 14.0 / 2304.0, -2.0 / 2304.0, 12.0 / 2304.0, 140.0 / 2304.0,
            12.0 / 2304.0, -20.0 / 2304.0, 120.0 / 2304.0},
        {-2.0 / 2304.0, -2.0 / 2304.0, 14.0 / 2304.0, 14.0 / 2304.0, -20.0 / 2304.0, 12.0 / 2304.0,
            140.0 / 2304.0, 12.0 / 2304.0, 120.0 / 2304.0},
        {14.0 / 2304.0, -2.0 / 2304.0, -2.0 / 2304.0, 14.0 / 2304.0, 12.0 / 2304.0, -20.0 / 2304.0,
            12.0 / 2304.0, 140.0 / 2304.0, 120.0 / 2304.0},
        {4.0 / 2304.0, 4.0 / 2304.0, 4.0 / 2304.0, 4.0 / 2304.0, 40.0 / 2304.0, 40.0 / 2304.0,
            40.0 / 2304.0, 40.0 / 2304.0, 400.0 / 2304.0},
    };

    check_interface_scaling(expected_d, expected_nodal_weights, true, tolerance_segments);
  }

}  // namespace