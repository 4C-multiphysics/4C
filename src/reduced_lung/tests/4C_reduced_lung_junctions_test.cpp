// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_reduced_lung_junctions.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_linalg_map.hpp"
#include "4C_linalg_sparsematrix.hpp"
#include "4C_linalg_vector.hpp"
#include "4C_reduced_lung_dof_layout.hpp"
#include "4C_reduced_lung_linearization.hpp"
#include "4C_reduced_lung_test_utils_test.hpp"
#include "4C_unittest_utils_assertions_test.hpp"
#include "4C_utils_exceptions.hpp"

#include <mpi.h>

#include <array>
#include <map>
#include <memory>
#include <vector>

namespace
{
  using namespace FourC;
  using namespace FourC::Core::LinAlg;
  using namespace FourC::ReducedLung::Junctions;

  void skip_if_parallel()
  {
    if (Core::Communication::num_mpi_ranks(MPI_COMM_WORLD) != 1)
    {
      GTEST_SKIP() << "Junction creation tests require a serial communicator.";
    }
  }

  void expect_row_entries(Core::LinAlg::SparseMatrix& mat, int row,
      std::initializer_list<std::pair<int, double>> expected)
  {
    int n_entries = 0;
    double* values = nullptr;
    int* cols = nullptr;
    mat.extract_my_row_view(row, n_entries, values, cols);

    ASSERT_EQ(n_entries, static_cast<int>(expected.size()));
    for (const auto& [col, val] : expected)
    {
      bool found = false;
      for (int i = 0; i < n_entries; ++i)
      {
        if (cols[i] == col)
        {
          found = true;
          EXPECT_DOUBLE_EQ(values[i], val);
          break;
        }
      }
      EXPECT_TRUE(found) << "Missing column " << col << " in row " << row;
    }
  }

  void set_connection_first_row(ConnectionData& connections, size_t index, int first_row)
  {
    connections.first_local_equation_id[index] = first_row;
  }

  void set_connection_local_dofs(
      ConnectionData& connections, size_t index, const std::array<int, 4>& local_dof_ids)
  {
    connections.local_dof_ids[index] = local_dof_ids;
  }

  void set_bifurcation_first_row(BifurcationData& bifurcations, size_t index, int first_row)
  {
    bifurcations.first_local_equation_id[index] = first_row;
  }

  void set_bifurcation_local_dofs(
      BifurcationData& bifurcations, size_t index, const std::array<int, 6>& local_dof_ids)
  {
    bifurcations.local_dof_ids[index] = local_dof_ids;
  }

  TEST(JunctionsTests, ConnectionResidualAssembly)
  {
    ConnectionData connections;
    BifurcationData bifurcations;

    connections.add_connection(0, 1, {0, 1, 2, 3});
    set_connection_first_row(connections, 0, 0);
    set_connection_local_dofs(connections, 0, {0, 1, 2, 3});

    Core::LinAlg::Map row_map(-1, 2, 0, MPI_COMM_WORLD);
    Core::LinAlg::Map col_map(-1, 4, 0, MPI_COMM_WORLD);
    Core::LinAlg::Vector<double> rhs(row_map, true);
    Core::LinAlg::Vector<double> locally_relevant_dofs(col_map, true);

    locally_relevant_dofs.get_values()[0] = 10.0;
    locally_relevant_dofs.get_values()[1] = 5.0;
    locally_relevant_dofs.get_values()[2] = 3.0;
    locally_relevant_dofs.get_values()[3] = 4.0;

    evaluate_residual(connections, bifurcations, rhs, locally_relevant_dofs);

    EXPECT_DOUBLE_EQ(rhs.local_values_as_span()[0], 10.0 - 5.0);
    EXPECT_DOUBLE_EQ(rhs.local_values_as_span()[1], 3.0 - 4.0);
  }

  TEST(JunctionsTests, BifurcationResidualAssembly)
  {
    ConnectionData connections;
    BifurcationData bifurcations;

    bifurcations.add_bifurcation(0, 1, 2, {0, 1, 2, 3, 4, 5});
    set_bifurcation_first_row(bifurcations, 0, 0);
    set_bifurcation_local_dofs(bifurcations, 0, {0, 1, 2, 3, 4, 5});

    Core::LinAlg::Map row_map(-1, 3, 0, MPI_COMM_WORLD);
    Core::LinAlg::Map col_map(-1, 6, 0, MPI_COMM_WORLD);
    Core::LinAlg::Vector<double> rhs(row_map, true);
    Core::LinAlg::Vector<double> locally_relevant_dofs(col_map, true);

    locally_relevant_dofs.get_values()[0] = 10.0;
    locally_relevant_dofs.get_values()[1] = 7.0;
    locally_relevant_dofs.get_values()[2] = 6.0;
    locally_relevant_dofs.get_values()[3] = 8.0;
    locally_relevant_dofs.get_values()[4] = 3.0;
    locally_relevant_dofs.get_values()[5] = 4.0;

    evaluate_residual(connections, bifurcations, rhs, locally_relevant_dofs);

    EXPECT_DOUBLE_EQ(rhs.local_values_as_span()[0], 10.0 - 7.0);
    EXPECT_DOUBLE_EQ(rhs.local_values_as_span()[1], 10.0 - 6.0);
    EXPECT_DOUBLE_EQ(rhs.local_values_as_span()[2], 8.0 - 3.0 - 4.0);
  }

  TEST(JunctionsTests, JunctionResidualUsesLocalDofIds)
  {
    ConnectionData connections;
    BifurcationData bifurcations;

    connections.add_connection(0, 1, {0, 1, 2, 3});
    connections.add_connection(1, 2, {4, 5, 6, 7});
    bifurcations.add_bifurcation(2, 3, 4, {8, 9, 10, 11, 12, 13});
    set_connection_first_row(connections, 0, 0);
    set_connection_first_row(connections, 1, 2);
    set_bifurcation_first_row(bifurcations, 0, 4);
    set_connection_local_dofs(connections, 0, {0, 1, 2, 3});
    set_connection_local_dofs(connections, 1, {4, 5, 6, 7});
    set_bifurcation_local_dofs(bifurcations, 0, {8, 9, 10, 11, 12, 13});

    Core::LinAlg::Map row_map(-1, 7, 0, MPI_COMM_WORLD);
    Core::LinAlg::Map col_map(-1, 14, 0, MPI_COMM_WORLD);
    Core::LinAlg::Vector<double> rhs(row_map, true);
    Core::LinAlg::Vector<double> locally_relevant_dofs(col_map, true);

    for (int i = 0; i < 14; ++i)
    {
      locally_relevant_dofs.get_values()[i] = 1.5 * static_cast<double>(i) - 2.0;
    }

    evaluate_residual(connections, bifurcations, rhs, locally_relevant_dofs);

    const auto dof_values = locally_relevant_dofs.local_values_as_span();
    const auto residual_values = rhs.local_values_as_span();
    for (size_t i = 0; i < connections.size(); ++i)
    {
      const auto& local_dof_ids = connections.local_dof_ids[i];
      const int row = connections.first_local_equation_id[i];
      EXPECT_DOUBLE_EQ(
          residual_values[row], dof_values[local_dof_ids[ConnectionData::p_out_parent]] -
                                    dof_values[local_dof_ids[ConnectionData::p_in_child]]);
      EXPECT_DOUBLE_EQ(
          residual_values[row + 1], dof_values[local_dof_ids[ConnectionData::q_out_parent]] -
                                        dof_values[local_dof_ids[ConnectionData::q_in_child]]);
    }

    const auto& local_dof_ids = bifurcations.local_dof_ids[0];
    const int row = bifurcations.first_local_equation_id[0];
    EXPECT_DOUBLE_EQ(
        residual_values[row], dof_values[local_dof_ids[BifurcationData::p_out_parent]] -
                                  dof_values[local_dof_ids[BifurcationData::p_in_child_1]]);
    EXPECT_DOUBLE_EQ(
        residual_values[row + 1], dof_values[local_dof_ids[BifurcationData::p_out_parent]] -
                                      dof_values[local_dof_ids[BifurcationData::p_in_child_2]]);
    EXPECT_DOUBLE_EQ(
        residual_values[row + 2], dof_values[local_dof_ids[BifurcationData::q_out_parent]] -
                                      dof_values[local_dof_ids[BifurcationData::q_in_child_1]] -
                                      dof_values[local_dof_ids[BifurcationData::q_in_child_2]]);
  }

  TEST(JunctionsTests, ConnectionLinearization)
  {
    ConnectionData connections;
    BifurcationData bifurcations;

    connections.add_connection(0, 1, {0, 1, 2, 3});
    connections.first_local_equation_id[0] = 0;
    connections.local_dof_ids[0] = {0, 1, 2, 3};

    Core::LinAlg::Map row_map(-1, 2, 0, MPI_COMM_WORLD);
    Core::LinAlg::Map col_map(-1, 4, 0, MPI_COMM_WORLD);
    Core::LinAlg::SparseMatrix jac(row_map, col_map, 2);

    ReducedLung::SparseMatrixTarget target(jac);
    initialize_linearization(connections, bifurcations, target);
    target.complete_pattern();

    expect_row_entries(jac, 0, {{0, 1.0}, {1, -1.0}});
    expect_row_entries(jac, 1, {{2, 1.0}, {3, -1.0}});
  }

  TEST(JunctionsTests, BifurcationLinearization)
  {
    ConnectionData connections;
    BifurcationData bifurcations;

    bifurcations.add_bifurcation(0, 1, 2, {0, 1, 2, 3, 4, 5});
    bifurcations.first_local_equation_id[0] = 0;
    bifurcations.local_dof_ids[0] = {0, 1, 2, 3, 4, 5};

    Core::LinAlg::Map row_map(-1, 3, 0, MPI_COMM_WORLD);
    Core::LinAlg::Map col_map(-1, 6, 0, MPI_COMM_WORLD);
    Core::LinAlg::SparseMatrix jac(row_map, col_map, 3);

    ReducedLung::SparseMatrixTarget target(jac);
    initialize_linearization(connections, bifurcations, target);
    target.complete_pattern();

    expect_row_entries(jac, 0, {{0, 1.0}, {1, -1.0}});
    expect_row_entries(jac, 1, {{0, 1.0}, {2, -1.0}});
    expect_row_entries(jac, 2, {{3, 1.0}, {4, -1.0}, {5, -1.0}});
  }

  TEST(JunctionsTests, AssignLocalEquationIds)
  {
    ConnectionData connections;
    BifurcationData bifurcations;

    connections.add_connection(0, 1, {0, 1, 2, 3});
    connections.add_connection(1, 2, {3, 4, 5, 6});
    bifurcations.add_bifurcation(0, 1, 2, {0, 1, 2, 3, 4, 5});

    int n_local_equations = 5;
    assign_local_equation_ids(connections, bifurcations, n_local_equations);

    EXPECT_EQ(connections.first_local_equation_id[0], 5);
    EXPECT_EQ(connections.first_local_equation_id[1], 7);
    EXPECT_EQ(bifurcations.first_local_equation_id[0], 9);
    EXPECT_EQ(n_local_equations, 12);
  }

  TEST(JunctionsTests, AssignLocalDofIds)
  {
    ConnectionData connections;
    BifurcationData bifurcations;

    connections.add_connection(0, 1, {10, 11, 20, 21});
    bifurcations.add_bifurcation(0, 1, 2, {10, 11, 30, 20, 21, 31});

    std::array<int, 6> global_dofs{10, 11, 20, 21, 30, 31};
    Core::LinAlg::Map col_map(-1, global_dofs.size(), global_dofs.data(), 0, MPI_COMM_WORLD);

    assign_local_dof_ids(connections, bifurcations, col_map);

    EXPECT_EQ(connections.local_dof_ids[0], (std::array<int, 4>{0, 1, 2, 3}));
    EXPECT_EQ(bifurcations.local_dof_ids[0], (std::array<int, 6>{0, 1, 4, 2, 3, 5}));
  }

  /**
   * The elements at every node of @p dis as create_junctions() sees them, with @p dof_counts dofs
   * per element.
   */
  std::map<int, std::vector<ReducedLung::AdjacentElement>> adjacency(
      const Core::FE::Discretization& dis, const std::map<int, int>& dof_counts)
  {
    return ReducedLung::collect_adjacent_elements(
        dis, ReducedLung::number_element_dofs(dis, dof_counts));
  }

  TEST(JunctionsTests, CreateConnection)
  {
    skip_if_parallel();

    auto dis = ReducedLung::TestUtils::make_chain_discretization("junctions_test", 2);

    ConnectionData connections;
    BifurcationData bifurcations;
    create_junctions(*dis, adjacency(*dis, {{0, 3}, {1, 3}}), connections, bifurcations);

    ASSERT_EQ(connections.size(), 1u);
    ASSERT_EQ(bifurcations.size(), 0u);

    EXPECT_EQ(connections.global_parent_element_id[0], 0);
    EXPECT_EQ(connections.global_child_element_id[0], 1);
    EXPECT_EQ(connections.global_dof_ids[0], (std::array<int, 4>{1, 3, 2, 5}));
  }

  TEST(JunctionsTests, CreateBifurcation)
  {
    skip_if_parallel();

    auto dis = ReducedLung::TestUtils::make_bifurcation_discretization("junctions_test");

    ConnectionData connections;
    BifurcationData bifurcations;
    create_junctions(*dis, adjacency(*dis, {{0, 3}, {1, 3}, {2, 3}}), connections, bifurcations);

    ASSERT_EQ(connections.size(), 0u);
    ASSERT_EQ(bifurcations.size(), 1u);

    EXPECT_EQ(bifurcations.global_parent_element_id[0], 0);
    EXPECT_EQ(bifurcations.global_child_1_element_id[0], 1);
    EXPECT_EQ(bifurcations.global_child_2_element_id[0], 2);
    EXPECT_EQ(bifurcations.global_dof_ids[0], (std::array<int, 6>{1, 3, 6, 2, 5, 8}));
  }

  TEST(JunctionsTests, CreateJunctionsMissingAdjacencyThrows)
  {
    skip_if_parallel();

    auto dis = ReducedLung::TestUtils::make_chain_discretization("junctions_test", 2);
    auto adjacent_elements = adjacency(*dis, {{0, 3}, {1, 3}});
    adjacent_elements.erase(1);

    ConnectionData connections;
    BifurcationData bifurcations;

    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        create_junctions(*dis, adjacent_elements, connections, bifurcations), Core::Exception,
        "missing from element adjacency map");
  }

  TEST(JunctionsTests, CreateJunctionsConvergingElementsThrow)
  {
    skip_if_parallel();

    // Both elements end at node 1.
    auto dis = ReducedLung::TestUtils::make_line2_discretization(
        "junctions_test", {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}}, {{0, 1}, {2, 1}});

    ConnectionData connections;
    BifurcationData bifurcations;

    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        create_junctions(*dis, adjacency(*dis, {{0, 3}, {1, 3}}), connections, bifurcations),
        Core::Exception, "Elements 0 and 1 both end at node 1");
  }

  TEST(JunctionsTests, CreateJunctionsChildNumberedBeforeParent)
  {
    skip_if_parallel();

    // Element 0 is the child of element 1, i.e. the mesh numbers the child first.
    auto dis = ReducedLung::TestUtils::make_line2_discretization(
        "junctions_test", {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}}, {{1, 2}, {0, 1}});

    ConnectionData connections;
    BifurcationData bifurcations;
    create_junctions(*dis, adjacency(*dis, {{0, 3}, {1, 4}}), connections, bifurcations);

    ASSERT_EQ(connections.size(), 1u);
    EXPECT_EQ(connections.global_parent_element_id[0], 1);
    EXPECT_EQ(connections.global_child_element_id[0], 0);
    // {p_out of the parent, p_in of the child, q_out of the parent, q_in of the child}
    EXPECT_EQ(connections.global_dof_ids[0], (std::array<int, 4>{4, 0, 6, 2}));
  }

  TEST(JunctionsTests, CreateBifurcationChildNumberedBeforeParent)
  {
    skip_if_parallel();

    // Element 2 is the parent of elements 0 and 1.
    auto dis = ReducedLung::TestUtils::make_line2_discretization("junctions_test",
        {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {2.0, 1.0, 0.0}, {2.0, -1.0, 0.0}},
        {{1, 2}, {1, 3}, {0, 1}});

    ConnectionData connections;
    BifurcationData bifurcations;
    create_junctions(*dis, adjacency(*dis, {{0, 3}, {1, 3}, {2, 3}}), connections, bifurcations);

    ASSERT_EQ(bifurcations.size(), 1u);
    EXPECT_EQ(bifurcations.global_parent_element_id[0], 2);
    EXPECT_EQ(bifurcations.global_child_1_element_id[0], 0);
    EXPECT_EQ(bifurcations.global_child_2_element_id[0], 1);
    EXPECT_EQ(bifurcations.global_dof_ids[0], (std::array<int, 6>{7, 0, 3, 8, 2, 5}));
  }

  TEST(JunctionsTests, CreateJunctionsTooManyElementsThrows)
  {
    skip_if_parallel();

    auto dis = ReducedLung::TestUtils::make_chain_discretization("junctions_test", 2);
    auto adjacent_elements = adjacency(*dis, {{0, 3}, {1, 3}});
    for (const int element_id : {2, 3})
    {
      adjacent_elements[1].push_back({.element_id = element_id,
          .dofs = {.first = 3 * element_id, .count = 3},
          .starts_here = true});
    }

    ConnectionData connections;
    BifurcationData bifurcations;

    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        create_junctions(*dis, adjacent_elements, connections, bifurcations), Core::Exception,
        "Too many elements at junction");
  }
}  // namespace
