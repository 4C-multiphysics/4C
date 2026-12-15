// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_LINEARIZATION_HPP
#define FOUR_C_REDUCED_LUNG_LINEARIZATION_HPP

#include "4C_config.hpp"

#include "4C_utils_exceptions.hpp"

#include <cstddef>
#include <span>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace Core::LinAlg
{
  class SparseMatrix;
}

namespace ReducedLung
{
  /**
   * @brief Where the equations write their linearization: the sparse Jacobian of NewtonSparse or
   * the structured storage of the tree solver of NewtonTree.
   *
   * The linearization is written in two phases. First, initialize_linearization() of every part of
   * the system defines the fixed pattern with set_value(): every (row, dof) entry it will ever
   * write, with the final value of entries that do not depend on the state and a placeholder for
   * all others. Afterwards, evaluate_linearization() overwrites the state-dependent entries in
   * every Newton iteration, through storage obtained once from resolve_slot().
   */
  class LinearizationTarget
  {
   public:
    virtual ~LinearizationTarget() = default;

    /**
     * @brief Add the entry (@p local_row, @p local_dof) to the pattern with the value @p value.
     */
    virtual void set_value(int local_row, int local_dof, double value) = 0;

    /**
     * @brief Storage of the entry (@p local_row, @p local_dof) of the complete pattern. It stays
     * valid for the lifetime of the target.
     */
    [[nodiscard]] virtual double* resolve_slot(int local_row, int local_dof) = 0;
  };

  /**
   * @brief Linearization target writing into a sparse matrix.
   *
   * The pattern is inserted into the unfilled matrix; complete_pattern() then fills it, after
   * which the slots point into the value storage of the matrix.
   */
  class SparseMatrixTarget final : public LinearizationTarget
  {
   public:
    explicit SparseMatrixTarget(Core::LinAlg::SparseMatrix& matrix) : matrix_(matrix) {}

    void set_value(int local_row, int local_dof, double value) override;

    [[nodiscard]] double* resolve_slot(int local_row, int local_dof) override;

    /**
     * @brief Fill the matrix once the pattern is complete.
     */
    void complete_pattern();

   private:
    Core::LinAlg::SparseMatrix& matrix_;
  };

  /**
   * @brief Cached storage of a fixed set of state-dependent linearization entries.
   *
   * A model block writes the same (row, dof) entries in every Newton iteration. bind() resolves
   * them once on the first call; afterwards the values are written directly into the storage of
   * the target.
   *
   * The slots stay bound to the target of the first bind() call. Each model block, and thus every
   * CoefficientSlots it holds, must be used with a single target and always with the same entries.
   */
  class CoefficientSlots
  {
   public:
    /**
     * @brief Bind the entries (local_row_ids[i] + row_offset, local_dof_ids[i]) of @p target on
     * the first call; later calls only check (with assertions enabled) that the binding matches.
     */
    void bind(LinearizationTarget& target, std::span<const int> local_row_ids,
        std::span<const int> local_dof_ids, int row_offset = 0);

    [[nodiscard]] std::size_t size() const { return slots_.size(); }

    double& operator[](std::size_t i) const
    {
      FOUR_C_ASSERT(i < slots_.size(), "CoefficientSlots index {} is out of range [0, {}).", i,
          slots_.size());
      return *slots_[i];
    }

   private:
    std::vector<double*> slots_;
    const LinearizationTarget* bound_target_ = nullptr;  ///< nullptr while unbound.
  };
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE

#endif
