// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_LINEAR_SOLVER_THYRA_UTILS_HPP
#define FOUR_C_LINEAR_SOLVER_THYRA_UTILS_HPP

#include "4C_config.hpp"

#include "4C_linalg.hpp"
#include "4C_linalg_blocksparsematrix.hpp"
#include "4C_linalg_sparsematrix.hpp"

#include <Teuchos_RCP.hpp>
#include <Thyra_DefaultBlockedLinearOp_decl.hpp>
#include <Thyra_EpetraThyraWrappers.hpp>

#include <memory>

FOUR_C_NAMESPACE_OPEN

namespace Core::LinearSolver::Utils
{
  /// Create a Thyra vector space that owns a copy of the Epetra map.
  Teuchos::RCP<const Thyra::VectorSpaceBase<double>> create_thyra_map(const LinAlg::Map& map);

  /**
   * Wrap a 4C operator for use in a Thyra linear solve.
   *
   * A flat solve uses the full matrix maps. A block sparse matrix can expose its native
   * blocks. A monolithic matrix can expose supplied product spaces while applying its
   * original sparse multiply.
   *
   * @param matrix Operator to wrap.
   * @param access Whether to copy the matrix data or retain the shared matrix.
   * @param domain_space Input product space for a monolithic matrix.
   * @param range_space Output product space for a monolithic matrix.
   */
  Teuchos::RCP<const Thyra::LinearOpBase<double>> create_thyra_linear_op(
      std::shared_ptr<LinAlg::SparseOperator> matrix, LinAlg::DataAccess access,
      const Teuchos::RCP<const Thyra::VectorSpaceBase<double>>& domain_space = Teuchos::null,
      const Teuchos::RCP<const Thyra::VectorSpaceBase<double>>& range_space = Teuchos::null);

  /**
   * Wrap the Epetra CRS matrix as a Thyra operator on its domain and range maps.
   *
   * With DataAccess::Copy, the operator owns a copy of the Epetra matrix. With
   * DataAccess::Share, the caller keeps the source matrix alive while the operator is used.
   */
  Teuchos::RCP<const Thyra::LinearOpBase<double>> create_thyra_linear_op(
      const LinAlg::SparseMatrix& matrix, LinAlg::DataAccess access);

  /**
   * Wrap the submatrices as a Thyra blocked operator in block row and column order.
   *
   * Each block is copied or shared according to @p access. With DataAccess::Share,
   * the caller keeps the source matrix alive while the operator is used.
   */
  Teuchos::RCP<const Thyra::LinearOpBase<double>> create_thyra_linear_op(
      const LinAlg::BlockSparseMatrixBase& matrix, LinAlg::DataAccess access);

  /**
   * Create a flat Thyra view of the multivector on @p map.
   *
   * The map must describe the same distributed DOFs in the same local order as the
   * multivector. Keep the source multivector alive while the view is used. Writing through the
   * view requires a writable source.
   */
  Teuchos::RCP<Thyra::MultiVectorBase<double>> create_thyra_multi_vector(
      const LinAlg::MultiVector<double>& multi_vector, const LinAlg::Map& map);

  /**
   * Create a Thyra multivector with the requested row space and all columns of @p multi_vector.
   *
   * A flat space produces a view with the same map and lifetime requirements as the map
   * overload. A product space produces an owning multivector and imports each leaf by GID.
   * The Epetra maps of the product leaves must form a disjoint partition of the full 4C map.
   */
  Teuchos::RCP<Thyra::MultiVectorBase<double>> create_thyra_multi_vector(
      const LinAlg::MultiVector<double>& multi_vector,
      Teuchos::RCP<const Thyra::VectorSpaceBase<double>> space);

  /// Adapt a writable Thyra vector to Epetra on the compatible map.
  Teuchos::RCP<Epetra_Vector> get_epetra_vector_from_thyra(
      const LinAlg::Map& map, const Teuchos::RCP<Thyra::VectorBase<double>>& thyra_vector);

  /// Adapt a read-only Thyra vector to Epetra on the compatible map.
  Teuchos::RCP<const Epetra_Vector> get_epetra_vector_from_thyra(
      const LinAlg::Map& map, const Teuchos::RCP<const Thyra::VectorBase<double>>& thyra_vector);

  /**
   * Copy a Thyra multivector to an owning 4C multivector on @p map.
   *
   * For a flat source, @p map is the source map. For a product source, every Epetra leaf
   * is exported by GID into @p map. The leaf maps must form a disjoint partition of @p map.
   */
  Teuchos::RCP<LinAlg::MultiVector<double>> get_linalg_multi_vector_from_thyra(
      const LinAlg::Map& map,
      const Teuchos::RCP<const Thyra::MultiVectorBase<double>>& thyra_vector);
}  // namespace Core::LinearSolver::Utils

FOUR_C_NAMESPACE_CLOSE

#endif