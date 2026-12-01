// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_AIRWAYS_COMMON_HPP
#define FOUR_C_REDUCED_LUNG_AIRWAYS_COMMON_HPP

#include "4C_config.hpp"

#include "4C_linalg_sparsematrix.hpp"
#include "4C_linalg_vector.hpp"
#include "4C_reduced_lung_input.hpp"
#include "4C_reduced_lung_tree_coefficient_slots.hpp"

#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  struct RuntimeOutputCollector;
}  // namespace ReducedLung
namespace ReducedLung::Airways
{
  /**
   * @brief Shared geometric, equation, and state data for one airway model block.
   *
   * One airway model block can represent multiple elements sharing the same constitutive model
   * pair (flow resistance + wall mechanics). This struct stores element-wise indices and physical
   * states required by assembly and time stepping.
   */
  struct AirwayData
  {
    ///< Global element ids.
    std::vector<int> global_element_id;
    ///< Local element ids in the reduced-lung discretization.
    std::vector<int> local_element_id;
    ///< Local row ids in the residual/Jacobian row map.
    std::vector<int> local_row_id;
    ///< Global dof ids of p1, p2, q1, q2.
    std::vector<int> gid_p1, gid_p2, gid_q1, gid_q2;
    ///< Local ids in the locally-relevant dof map for p1, p2, q1, q2.
    std::vector<int> lid_p1, lid_p2, lid_q1, lid_q2;

    ///< Reference airway lengths.
    std::vector<double> ref_length;
    ///< Reference airway cross-sectional areas.
    std::vector<double> ref_area;
    struct AirProperties
    {
      double dynamic_viscosity;
      double density;
    } air_properties;

    ///< Previous-step flow history in branch q1.
    std::vector<double> q1_n;
    ///< Previous-step flow history in branch q2.
    std::vector<double> q2_n;
    ///< Previous-step pressure history at node p1.
    std::vector<double> p1_n;
    ///< Previous-step pressure history at node p2.
    std::vector<double> p2_n;

    ///< Number of state equations contributed per airway element in this block.
    int n_state_equations;

    /**
     * @brief Number of airway elements in this model block.
     */
    [[nodiscard]] size_t number_of_elements() const { return global_element_id.size(); }
  };

  /**
   * @brief Buffers and cached tree-solver slots of one airway model block, reused in every Newton
   * iteration so the assembly does not allocate.
   *
   * The buffers are overwritten by every evaluation. Rigid walls only use the momentum-row slots.
   */
  struct AssemblyScratch
  {
    std::vector<double> resistance_q1;
    std::vector<double> resistance_q2;
    std::vector<double> inertia_q1;
    std::vector<double> inertia_q2;
    std::vector<double> wall_q1;
    std::vector<double> wall_q2;
    TreeCoefficientSlots momentum_q1;
    TreeCoefficientSlots momentum_q2;
    TreeCoefficientSlots mass_q1;
    TreeCoefficientSlots mass_q2;
  };

  /**
   * @brief Resize @p buffer to @p size and return it as a span.
   */
  inline std::span<double> resized(std::vector<double>& buffer, std::size_t size)
  {
    buffer.resize(size);
    return {buffer.data(), buffer.size()};
  }

  /**
   * @brief Values of the input @p field for all @p global_element_ids, in the same order.
   */
  template <typename T>
  std::vector<T> gather(const Core::IO::InputField<T>& field,
      const std::vector<int>& global_element_ids, std::string_view field_name)
  {
    std::vector<T> values;
    values.reserve(global_element_ids.size());
    for (const int id : global_element_ids) values.push_back(field.at(id, field_name));
    return values;
  }
}  // namespace ReducedLung::Airways

FOUR_C_NAMESPACE_CLOSE

#endif
