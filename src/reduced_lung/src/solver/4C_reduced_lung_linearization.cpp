// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_linearization.hpp"

#include "4C_linalg_sparsematrix.hpp"

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  void SparseMatrixTarget::set_value(int local_row, int local_dof, double value)
  {
    FOUR_C_ASSERT(!matrix_.filled(),
        "The pattern of the sparse Jacobian is already complete; row {} dof {} cannot be added.",
        local_row, local_dof);
    matrix_.insert_my_values(local_row, 1, &value, &local_dof);
  }

  double* SparseMatrixTarget::resolve_slot(int local_row, int local_dof)
  {
    FOUR_C_ASSERT(matrix_.filled(),
        "The pattern of the sparse Jacobian must be complete before slots are resolved.");
    int n_entries = 0;
    double* values = nullptr;
    int* local_dofs = nullptr;
    matrix_.extract_my_row_view(local_row, n_entries, values, local_dofs);
    for (int k = 0; k < n_entries; ++k)
    {
      if (local_dofs[k] == local_dof) return &values[k];
    }
    FOUR_C_THROW(
        "Row {} of the sparse Jacobian has no entry for dof {}. It was not part of the pattern.",
        local_row, local_dof);
  }

  void SparseMatrixTarget::complete_pattern() { matrix_.complete(); }

  void CoefficientSlots::bind(LinearizationTarget& target, std::span<const int> local_row_ids,
      std::span<const int> local_dof_ids, int row_offset)
  {
    FOUR_C_ASSERT(local_row_ids.size() == local_dof_ids.size(),
        "CoefficientSlots bind size mismatch: rows {}, dofs {}.", local_row_ids.size(),
        local_dof_ids.size());
    if (bound_target_ != nullptr)
    {
      FOUR_C_ASSERT(bound_target_ == &target,
          "CoefficientSlots are bound to a different linearization target. A model block must be "
          "used with a single target.");
      FOUR_C_ASSERT(slots_.size() == local_row_ids.size(),
          "CoefficientSlots are bound to {} coefficients but {} were requested.", slots_.size(),
          local_row_ids.size());
      return;
    }

    slots_.resize(local_row_ids.size());
    for (std::size_t i = 0; i < local_row_ids.size(); ++i)
    {
      slots_[i] = target.resolve_slot(local_row_ids[i] + row_offset, local_dof_ids[i]);
    }
    bound_target_ = &target;
  }
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE
