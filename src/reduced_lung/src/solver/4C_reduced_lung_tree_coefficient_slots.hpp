// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_TREE_COEFFICIENT_SLOTS_HPP
#define FOUR_C_REDUCED_LUNG_TREE_COEFFICIENT_SLOTS_HPP

#include "4C_config.hpp"

#include "4C_utils_exceptions.hpp"

#include <cstddef>
#include <span>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  class TreeLinearSolver;

  /**
   * @brief Cached storage locations for a fixed set of tree-solver coefficients.
   *
   * Dynamic tree-linearization kernels write the same (row, dof) pairs in every Newton iteration.
   * bind() resolves these pairs once on first use; afterwards values are written directly to the
   * coefficient storage without repeating the row/dof lookup of
   * TreeLinearSolver::set_value().
   *
   * The slots stay bound to the solver of the first bind() call. Each model block, and thus every
   * TreeCoefficientSlots it holds, must be used with a single TreeLinearSolver and always with the
   * same (row, dof) pairs.
   */
  class TreeCoefficientSlots
  {
   public:
    /**
     * @brief Bind the pairs (local_row_ids[i] + row_offset, local_dof_ids[i]) to @p target on the
     * first call; later calls only check (with assertions enabled) that the binding matches.
     */
    void bind(TreeLinearSolver& target, std::span<const int> local_row_ids,
        std::span<const int> local_dof_ids, int row_offset = 0);

    [[nodiscard]] std::size_t size() const { return slots_.size(); }

    double& operator[](std::size_t i) const
    {
      FOUR_C_ASSERT(i < slots_.size(), "TreeCoefficientSlots index {} is out of range [0, {}).", i,
          slots_.size());
      return *slots_[i];
    }

   private:
    std::vector<double*> slots_;
    const TreeLinearSolver* bound_solver_ = nullptr;  ///< nullptr while unbound.
  };
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE

#endif
