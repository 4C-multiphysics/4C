// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_solid_ele_calc_lib.hpp"

#include "4C_fem_general_cell_type.hpp"
#include "4C_linalg_serialdensematrix.hpp"
#include "4C_linalg_tensor_generators.hpp"
#include "4C_linalg_tensor_symmetric_einstein.hpp"
#include "4C_solid_ele_calc_displacement_based.hpp"
#include "4C_solid_ele_calc_displacement_based_linear_kinematics.hpp"
#include "4C_solid_ele_calc_eas.hpp"
#include "4C_solid_ele_calc_lib_io.hpp"
#include "4C_unittest_utils_assertions_test.hpp"

#include <array>
#include <type_traits>

namespace
{
  using namespace FourC;

  TEST(EvaluateParameterCoordinateCentroid, DisTypeHex)
  {
    // only tested for hex8, but equivalent for hex18, hex27, ...
    const auto distype = Core::FE::CellType::hex8;

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> xi_centroid_ref{};

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> xi_centroid =
        Discret::Elements::evaluate_parameter_coordinate_centroid<distype>();

    FOUR_C_EXPECT_NEAR(xi_centroid, xi_centroid_ref, 1e-15);
  }

  TEST(EvaluateParameterCoordinateCentroid, DisTypeTet)
  {
    // only tested for tet4, but equivalent for tet10
    const auto distype = Core::FE::CellType::tet4;

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> xi_centroid_ref = {
        {0.25, 0.25, 0.25}};

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> xi_centroid =
        Discret::Elements::evaluate_parameter_coordinate_centroid<distype>();

    FOUR_C_EXPECT_NEAR(xi_centroid, xi_centroid_ref, 1e-15);
  }

  TEST(EvaluateParameterCoordinateCentroid, DisTypePyramid)
  {
    const auto distype = Core::FE::CellType::pyramid5;

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> xi_centroid_ref = {
        {0.0, 0.0, 0.25}};

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> xi_centroid =
        Discret::Elements::evaluate_parameter_coordinate_centroid<distype>();

    FOUR_C_EXPECT_NEAR(xi_centroid, xi_centroid_ref, 1e-15);
  }

  TEST(EvaluateParameterCoordinateCentroid, DisTypeWedge)
  {
    const auto distype = Core::FE::CellType::wedge6;

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> xi_centroid_ref = {
        {1.0 / 3.0, 1.0 / 3.0, 0.0}};


    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> xi_centroid =
        Discret::Elements::evaluate_parameter_coordinate_centroid<distype>();

    FOUR_C_EXPECT_NEAR(xi_centroid, xi_centroid_ref, 1e-15);
  }

  TEST(EvaluateReferenceCoordinateCentroid, DisTypeHex)
  {
    const auto distype = Core::FE::CellType::hex8;

    Core::LinAlg::Matrix<Discret::Elements::Internal::num_dim<distype>, 1>
        reference_coords_centroid_ref(Core::LinAlg::Initialization::zero);

    Discret::Elements::ElementNodes<distype> nodal_coordinates;

    nodal_coordinates.reference_coordinates(0, 0) = 0;
    nodal_coordinates.reference_coordinates(1, 0) = 0;
    nodal_coordinates.reference_coordinates(2, 0) = 0;

    nodal_coordinates.reference_coordinates(0, 1) = 4;
    nodal_coordinates.reference_coordinates(1, 1) = 0;
    nodal_coordinates.reference_coordinates(2, 1) = 0;

    nodal_coordinates.reference_coordinates(0, 2) = 4;
    nodal_coordinates.reference_coordinates(1, 2) = 1;
    nodal_coordinates.reference_coordinates(2, 2) = 0;

    nodal_coordinates.reference_coordinates(0, 3) = 0;
    nodal_coordinates.reference_coordinates(1, 3) = 1;
    nodal_coordinates.reference_coordinates(2, 3) = 0;

    nodal_coordinates.reference_coordinates(0, 4) = 0;
    nodal_coordinates.reference_coordinates(1, 4) = 0;
    nodal_coordinates.reference_coordinates(2, 4) = 2;

    nodal_coordinates.reference_coordinates(0, 5) = 4;
    nodal_coordinates.reference_coordinates(1, 5) = 0;
    nodal_coordinates.reference_coordinates(2, 5) = 2;

    nodal_coordinates.reference_coordinates(0, 6) = 4;
    nodal_coordinates.reference_coordinates(1, 6) = 1;
    nodal_coordinates.reference_coordinates(2, 6) = 2;

    nodal_coordinates.reference_coordinates(0, 7) = 0;
    nodal_coordinates.reference_coordinates(1, 7) = 1;
    nodal_coordinates.reference_coordinates(2, 7) = 2;


    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> x_centroid_ref = {
        {2, 0.5, 1.0}};

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> x_centroid =
        Discret::Elements::evaluate_reference_coordinate_centroid<distype>(nodal_coordinates);

    FOUR_C_EXPECT_NEAR(x_centroid, x_centroid_ref, 1e-15);
  }

  TEST(EvaluateReferenceCoordinateCentroid, DisTypeTet)
  {
    const auto distype = Core::FE::CellType::tet4;

    Core::LinAlg::Matrix<Discret::Elements::Internal::num_dim<distype>, 1>
        reference_coords_centroid_ref(Core::LinAlg::Initialization::zero);

    Discret::Elements::ElementNodes<distype> nodal_coordinates;

    nodal_coordinates.reference_coordinates(0, 0) = 0;
    nodal_coordinates.reference_coordinates(1, 0) = 0;
    nodal_coordinates.reference_coordinates(2, 0) = 0;

    nodal_coordinates.reference_coordinates(0, 1) = 1;
    nodal_coordinates.reference_coordinates(1, 1) = 0;
    nodal_coordinates.reference_coordinates(2, 1) = 0;

    nodal_coordinates.reference_coordinates(0, 2) = 0;
    nodal_coordinates.reference_coordinates(1, 2) = 2;
    nodal_coordinates.reference_coordinates(2, 2) = 0;

    nodal_coordinates.reference_coordinates(0, 3) = 0;
    nodal_coordinates.reference_coordinates(1, 3) = 0;
    nodal_coordinates.reference_coordinates(2, 3) = 4;

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> x_centroid_ref = {
        {0.25, 0.5, 1.0}};

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> x_centroid =
        Discret::Elements::evaluate_reference_coordinate_centroid<distype>(nodal_coordinates);

    FOUR_C_EXPECT_NEAR(x_centroid, x_centroid_ref, 1e-15);
  }

  TEST(EvaluateReferenceCoordinateCentroid, DisTypePyramid)
  {
    const auto distype = Core::FE::CellType::pyramid5;

    Core::LinAlg::Matrix<Discret::Elements::Internal::num_dim<distype>, 1>
        reference_coords_centroid_ref(Core::LinAlg::Initialization::zero);

    Discret::Elements::ElementNodes<distype> nodal_coordinates;

    nodal_coordinates.reference_coordinates(0, 0) = -2;
    nodal_coordinates.reference_coordinates(1, 0) = -1;
    nodal_coordinates.reference_coordinates(2, 0) = 0;

    nodal_coordinates.reference_coordinates(0, 1) = 4;
    nodal_coordinates.reference_coordinates(1, 1) = -1;
    nodal_coordinates.reference_coordinates(2, 1) = 0;

    nodal_coordinates.reference_coordinates(0, 2) = 4;
    nodal_coordinates.reference_coordinates(1, 2) = 1;
    nodal_coordinates.reference_coordinates(2, 2) = 0;

    nodal_coordinates.reference_coordinates(0, 3) = -2;
    nodal_coordinates.reference_coordinates(1, 3) = 1;
    nodal_coordinates.reference_coordinates(2, 3) = 0;

    nodal_coordinates.reference_coordinates(0, 4) = 1;
    nodal_coordinates.reference_coordinates(1, 4) = 0;
    nodal_coordinates.reference_coordinates(2, 4) = 4;


    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> x_centroid_ref = {
        {1.0, 0.0, 1.0}};

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> x_centroid =
        Discret::Elements::evaluate_reference_coordinate_centroid<distype>(nodal_coordinates);

    FOUR_C_EXPECT_NEAR(x_centroid, x_centroid_ref, 1e-15);
  }

  TEST(EvaluateReferenceCoordinateCentroid, DisTypeWedge)
  {
    const auto distype = Core::FE::CellType::wedge6;

    Core::LinAlg::Matrix<Discret::Elements::Internal::num_dim<distype>, 1>
        reference_coords_centroid_ref(Core::LinAlg::Initialization::zero);

    Discret::Elements::ElementNodes<distype> nodal_coordinates;

    nodal_coordinates.reference_coordinates(0, 0) = 0;
    nodal_coordinates.reference_coordinates(1, 0) = 0;
    nodal_coordinates.reference_coordinates(2, 0) = 0;

    nodal_coordinates.reference_coordinates(0, 1) = 3;
    nodal_coordinates.reference_coordinates(1, 1) = 0;
    nodal_coordinates.reference_coordinates(2, 1) = 0;

    nodal_coordinates.reference_coordinates(0, 2) = 0;
    nodal_coordinates.reference_coordinates(1, 2) = 6;
    nodal_coordinates.reference_coordinates(2, 2) = 0;

    nodal_coordinates.reference_coordinates(0, 3) = 0;
    nodal_coordinates.reference_coordinates(1, 3) = 0;
    nodal_coordinates.reference_coordinates(2, 3) = 1;

    nodal_coordinates.reference_coordinates(0, 4) = 3;
    nodal_coordinates.reference_coordinates(1, 4) = 0;
    nodal_coordinates.reference_coordinates(2, 4) = 1;

    nodal_coordinates.reference_coordinates(0, 5) = 0;
    nodal_coordinates.reference_coordinates(1, 5) = 6;
    nodal_coordinates.reference_coordinates(2, 5) = 1;

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> x_centroid_ref = {
        {1.0, 2.0, 0.5}};

    Core::LinAlg::Tensor<double, Discret::Elements::Internal::num_dim<distype>> x_centroid =
        Discret::Elements::evaluate_reference_coordinate_centroid<distype>(nodal_coordinates);

    FOUR_C_EXPECT_NEAR(x_centroid, x_centroid_ref, 1e-15);
  }

  namespace
  {
    template <Core::FE::CellType celltype>
    Discret::Elements::ElementNodes<celltype> get_element_nodes()
    {
      std::srand(0);
      Discret::Elements::ElementNodes<celltype> nodes;
      Core::LinAlg::SerialDenseMatrix reference_nodes =
          Core::FE::get_ele_node_numbering_nodes_paramspace(celltype);

      for (int i = 0; i < Core::FE::num_nodes(celltype); ++i)
      {
        for (int d = 0; d < Core::FE::dim<celltype>; ++d)
        {
          nodes.reference_coordinates(d, i) =
              reference_nodes(d, i) + 0.03 * ((double)std::rand()) / RAND_MAX;
          nodes.displacements(d, i) = 0.02 * ((double)std::rand()) / RAND_MAX;


          nodes.current_coordinates(d, i) =
              nodes.reference_coordinates(d, i) + nodes.displacements(d, i);
        }
      }

      return nodes;
    }

    template <Core::FE::CellType celltype>
    Discret::Elements::JacobianMapping<celltype> get_jacobian_mapping(
        const Discret::Elements::ElementNodes<celltype>& nodes)
    {
      return Discret::Elements::evaluate_jacobian_mapping(
          Discret::Elements::evaluate_shape_functions_and_derivs({{0.1, 0.2, 0.3}}, nodes), nodes);
    }

    template <Core::FE::CellType celltype>
    Discret::Elements::Stress<celltype> get_stress()
    {
      Discret::Elements::Stress<celltype> stress;
      stress.pk2_ = Core::LinAlg::assume_symmetry(Core::LinAlg::Tensor<double, 3, 3>{{
          {1.1, 1.2, 1.3},
          {1.2, 2.2, 2.3},
          {1.3, 2.3, 3.3},
      }});
      stress.cmat_ = Core::LinAlg::einsum_sym<"AC", "BD">(stress.pk2_, stress.pk2_) +
                     Core::LinAlg::einsum_sym<"AD", "BC">(stress.pk2_, stress.pk2_);
      return stress;
    }

    template <Core::FE::CellType... celltypes>
    using make_celltyped_test =
        testing::Types<std::integral_constant<Core::FE::CellType, celltypes>...>;

    /// Move the nodes of an element with the homogeneous deformation x = F X
    template <Core::FE::CellType celltype>
    void apply_homogeneous_deformation(Discret::Elements::ElementNodes<celltype>& nodes,
        const std::array<std::array<double, Core::FE::dim<celltype>>, Core::FE::dim<celltype>>&
            deformation_gradient)
    {
      for (int i = 0; i < Core::FE::num_nodes(celltype); ++i)
      {
        for (int d = 0; d < Core::FE::dim<celltype>; ++d)
        {
          nodes.current_coordinates(d, i) = 0.0;
          for (int e = 0; e < Core::FE::dim<celltype>; ++e)
            nodes.current_coordinates(d, i) +=
                deformation_gradient[d][e] * nodes.reference_coordinates(e, i);

          nodes.displacements(d, i) =
              nodes.current_coordinates(d, i) - nodes.reference_coordinates(d, i);
        }
      }
    }

    template <Core::FE::CellType celltype>
    Discret::Elements::JacobianMapping<celltype> get_jacobian_mapping_2d(
        const Discret::Elements::ElementNodes<celltype>& nodes)
    {
      return Discret::Elements::evaluate_jacobian_mapping(
          Discret::Elements::evaluate_shape_functions_and_derivs({{0.1, 0.2}}, nodes), nodes);
    }

    /// Homogeneous deformation in the plane with stretch and shear. F is upper triangular, so its
    /// determinant is the product of the diagonal entries.
    constexpr std::array<std::array<double, 2>, 2> deformation_gradient_2d = {{
        {1.2, 0.1},
        {0.0, 0.9},
    }};
    constexpr double determinant_2d = 1.2 * 0.9;
  }  // namespace

  using celltype_list = make_celltyped_test<Core::FE::CellType::hex8, Core::FE::CellType::hex18,
      Core::FE::CellType::hex20, Core::FE::CellType::hex27, Core::FE::CellType::tet4,
      Core::FE::CellType::tet10, Core::FE::CellType::pyramid5, Core::FE::CellType::wedge6,
      Core::FE::CellType::wedge15>;

  template <typename>
  struct SolidEleCalcLibTest : public testing::Test
  {
  };
  TYPED_TEST_SUITE(SolidEleCalcLibTest, celltype_list);

  TYPED_TEST(SolidEleCalcLibTest, BFreeElementStiffnessMatrix)
  {
    constexpr Core::FE::CellType celltype = TypeParam();
    constexpr int num_nodes = Core::FE::num_nodes(celltype);
    constexpr int num_dim = Core::FE::dim<celltype>;
    constexpr int num_dofs = num_nodes * num_dim;
    constexpr int num_str = num_dim * (num_dim + 1) / 2;

    const Discret::Elements::ElementNodes<celltype> nodes = get_element_nodes<celltype>();
    const FourC::Discret::Elements::JacobianMapping<celltype> jacobian_mapping =
        get_jacobian_mapping(nodes);
    const Discret::Elements::SpatialMaterialMapping<celltype> spatial_material_mapping =
        Discret::Elements::evaluate_spatial_material_mapping(jacobian_mapping, nodes);
    Discret::Elements::Stress<celltype> stress = get_stress<celltype>();
    const double integration_factor = 1.0;


    // compute stiffness matrix using the B-operator
    Core::LinAlg::Matrix<num_dofs, num_dofs> stiffness_matrix_bop{};
    Core::LinAlg::Matrix<num_str, num_dofs> Bop =
        Discret::Elements::evaluate_strain_gradient(jacobian_mapping, spatial_material_mapping);

    add_elastic_stiffness_matrix(Bop, stress, integration_factor, stiffness_matrix_bop);
    add_geometric_stiffness_matrix(
        jacobian_mapping, stress.pk2_, integration_factor, stiffness_matrix_bop);


    // compute stiffness matrix without the B-operator
    Core::LinAlg::Matrix<num_dofs, num_dofs> stiffness_matrix_bfree{};
    Discret::Elements::add_stiffness_matrix(jacobian_mapping,
        spatial_material_mapping.deformation_gradient_, stress, integration_factor,
        stiffness_matrix_bfree);

    // Compare both for equality
    FOUR_C_EXPECT_NEAR(stiffness_matrix_bop, stiffness_matrix_bfree, 1e-13);
  }

  TYPED_TEST(SolidEleCalcLibTest, CurrentGaussPointVolumeForHomogeneousDeformation)
  {
    constexpr Core::FE::CellType celltype = TypeParam();

    // Homogeneous deformation x = F X with stretch and shear. F is upper triangular, so its
    // determinant is the product of the diagonal entries.
    constexpr std::array<std::array<double, 3>, 3> deformation_gradient = {{
        {1.2, 0.1, 0.0},
        {0.0, 0.9, 0.2},
        {0.0, 0.0, 1.1},
    }};
    constexpr double determinant = 1.2 * 0.9 * 1.1;

    Discret::Elements::ElementNodes<celltype> nodes = get_element_nodes<celltype>();
    apply_homogeneous_deformation<celltype>(nodes, deformation_gradient);

    const Discret::Elements::JacobianMapping<celltype> jacobian_mapping =
        get_jacobian_mapping(nodes);

    // The shape functions represent a homogeneous deformation exactly. The volume change is
    // therefore det(F) at every point of the element.
    const double reference_volume = 0.5;
    const double current_volume = Discret::Elements::evaluate_current_gauss_point_volume(
        Discret::Elements::ElementProperties<celltype>{}, jacobian_mapping, nodes,
        Discret::Elements::Stress<celltype>{}, reference_volume);

    EXPECT_NEAR(current_volume, reference_volume * determinant, 1e-13);
  }

  TYPED_TEST(SolidEleCalcLibTest, GaussPointVolumesToMatrixRow)
  {
    constexpr Core::FE::CellType celltype = TypeParam();

    constexpr std::array<std::array<double, 3>, 3> deformation_gradient = {{
        {1.2, 0.1, 0.0},
        {0.0, 0.9, 0.2},
        {0.0, 0.0, 1.1},
    }};
    constexpr double determinant = 1.2 * 0.9 * 1.1;

    Discret::Elements::ElementNodes<celltype> nodes = get_element_nodes<celltype>();
    apply_homogeneous_deformation<celltype>(nodes, deformation_gradient);

    const Discret::Elements::JacobianMapping<celltype> jacobian_mapping =
        get_jacobian_mapping(nodes);

    const double reference_volume = 0.5;
    Core::LinAlg::SerialDenseMatrix volumes(2, 2);

    // Row 0: With nonlinear kinematics, the current volume changes with det(F).
    Discret::Elements::assemble_gauss_point_volumes_to_matrix_row<celltype,
        Discret::Elements::DisplacementBasedFormulation<celltype>>(
        Discret::Elements::ElementProperties<celltype>{}, jacobian_mapping, nodes,
        Discret::Elements::Stress<celltype>{}, reference_volume, volumes, 0);

    // Row 1: With linear kinematics, the current volume is the reference volume, although the
    // nodes are displaced.
    Discret::Elements::assemble_gauss_point_volumes_to_matrix_row<celltype,
        Discret::Elements::DisplacementBasedLinearKinematicsFormulation<celltype>>(
        Discret::Elements::ElementProperties<celltype>{}, jacobian_mapping, nodes,
        Discret::Elements::Stress<celltype>{}, reference_volume, volumes, 1);

    EXPECT_DOUBLE_EQ(volumes(0, 0), reference_volume);
    EXPECT_NEAR(volumes(0, 1), reference_volume * determinant, 1e-13);
    EXPECT_DOUBLE_EQ(volumes(1, 0), reference_volume);
    EXPECT_DOUBLE_EQ(volumes(1, 1), reference_volume);
  }

  TEST(SolidFormulationTraits, EASFormulationStatesItsKinematics)
  {
    // The EAS formulation is the only one that exists for both kinematics.
    constexpr Core::FE::CellType celltype = Core::FE::CellType::hex8;
    constexpr Discret::Elements::EasType eastype = Discret::Elements::EasType::eastype_h8_9;

    constexpr bool is_linear_for_linear_kinematics = Discret::Elements::is_linear_kinematics<
        Discret::Elements::EASFormulation<celltype, eastype, Solid::KinemType::linear>>;
    constexpr bool is_linear_for_nonlinear_kinematics = Discret::Elements::is_linear_kinematics<
        Discret::Elements::EASFormulation<celltype, eastype, Solid::KinemType::nonlinearTotLag>>;

    EXPECT_TRUE(is_linear_for_linear_kinematics);
    EXPECT_FALSE(is_linear_for_nonlinear_kinematics);
  }

  using celltype_list_2d = make_celltyped_test<Core::FE::CellType::quad4, Core::FE::CellType::quad8,
      Core::FE::CellType::quad9, Core::FE::CellType::tri3, Core::FE::CellType::tri6>;

  template <typename>
  struct SolidEleCalcLib2DTest : public testing::Test
  {
  };
  TYPED_TEST_SUITE(SolidEleCalcLib2DTest, celltype_list_2d);

  TYPED_TEST(SolidEleCalcLib2DTest, CurrentGaussPointVolumeForPlaneStrain)
  {
    constexpr Core::FE::CellType celltype = TypeParam();

    Discret::Elements::ElementNodes<celltype> nodes = get_element_nodes<celltype>();
    apply_homogeneous_deformation<celltype>(nodes, deformation_gradient_2d);

    const Discret::Elements::ElementProperties<celltype> element_properties{
        .plane_assumption = Discret::Elements::PlaneAssumption::plane_strain};

    // The thickness does not change, so the volume changes with det(F) in the plane only.
    const double reference_volume = 0.5;
    const double current_volume = Discret::Elements::evaluate_current_gauss_point_volume(
        element_properties, get_jacobian_mapping_2d(nodes), nodes,
        Discret::Elements::Stress<celltype>{}, reference_volume);

    EXPECT_NEAR(current_volume, reference_volume * determinant_2d, 1e-13);
  }

  TYPED_TEST(SolidEleCalcLib2DTest, CurrentGaussPointVolumeForPlaneStress)
  {
    constexpr Core::FE::CellType celltype = TypeParam();

    Discret::Elements::ElementNodes<celltype> nodes = get_element_nodes<celltype>();
    apply_homogeneous_deformation<celltype>(nodes, deformation_gradient_2d);

    const Discret::Elements::ElementProperties<celltype> element_properties{
        .plane_assumption = Discret::Elements::PlaneAssumption::plane_stress};

    // The element reads the change of the thickness from the 3D Green-Lagrange strain
    // E = (C - I) / 2. In the plane, C = F^T F. Out of the plane, C_33 is the square of the
    // thickness stretch.
    constexpr double thickness_stretch = 0.95;
    const auto& defgrd = deformation_gradient_2d;
    const double cauchy_green_11 = defgrd[0][0] * defgrd[0][0] + defgrd[1][0] * defgrd[1][0];
    const double cauchy_green_12 = defgrd[0][0] * defgrd[0][1] + defgrd[1][0] * defgrd[1][1];
    const double cauchy_green_22 = defgrd[0][1] * defgrd[0][1] + defgrd[1][1] * defgrd[1][1];
    const double cauchy_green_33 = thickness_stretch * thickness_stretch;

    Discret::Elements::Stress<celltype> stress{};
    stress.gl_strain_3d_ = Core::LinAlg::assume_symmetry(Core::LinAlg::Tensor<double, 3, 3>{{
        {0.5 * (cauchy_green_11 - 1.0), 0.5 * cauchy_green_12, 0.0},
        {0.5 * cauchy_green_12, 0.5 * (cauchy_green_22 - 1.0), 0.0},
        {0.0, 0.0, 0.5 * (cauchy_green_33 - 1.0)},
    }});

    // The volume changes with det(F) in the plane times the thickness stretch.
    const double reference_volume = 0.5;
    const double current_volume = Discret::Elements::evaluate_current_gauss_point_volume(
        element_properties, get_jacobian_mapping_2d(nodes), nodes, stress, reference_volume);

    EXPECT_NEAR(current_volume, reference_volume * determinant_2d * thickness_stretch, 1e-13);
  }
}  // namespace