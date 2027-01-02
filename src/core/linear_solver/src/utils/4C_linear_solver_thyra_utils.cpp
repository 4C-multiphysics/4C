// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_linear_solver_thyra_utils.hpp"

#include "4C_linalg_multi_vector.hpp"
#include "4C_linalg_transfer.hpp"
#include "4C_utils_exceptions.hpp"

#include <Epetra_CrsMatrix.h>
#include <Epetra_Map.h>
#include <Epetra_MultiVector.h>
#include <Teuchos_Tuple.hpp>
#include <Thyra_EpetraLinearOp.hpp>
#include <Thyra_LinearOpDefaultBase.hpp>
#include <Thyra_MultiVectorBase.hpp>
#include <Thyra_PhysicallyBlockedLinearOpBase.hpp>
#include <Thyra_ProductMultiVectorBase.hpp>
#include <Thyra_ProductVectorSpaceBase.hpp>
#include <Thyra_VectorSpaceBase.hpp>

#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace Core::LinearSolver::Utils
{
  namespace
  {
    using BlockImporters = std::vector<std::unique_ptr<LinAlg::Import>>;

    BlockImporters create_block_importers(
        const Teuchos::RCP<const Thyra::VectorSpaceBase<double>>& space,
        const LinAlg::Map& full_map);

    Teuchos::RCP<Thyra::MultiVectorBase<double>> create_thyra_product_multi_vector(
        const LinAlg::MultiVector<double>& multi_vector,
        const Teuchos::RCP<const Thyra::VectorSpaceBase<double>>& space,
        const BlockImporters& importers);

    Teuchos::RCP<LinAlg::MultiVector<double>> get_linalg_multi_vector_from_thyra_product(
        const LinAlg::Map& map,
        const Teuchos::RCP<const Thyra::MultiVectorBase<double>>& thyra_vector,
        const BlockImporters& importers);

    class SparseOperatorThyraWrapper final : public Thyra::LinearOpDefaultBase<double>
    {
     public:
      explicit SparseOperatorThyraWrapper(std::shared_ptr<const LinAlg::SparseOperator> matrix,
          Teuchos::RCP<const Thyra::VectorSpaceBase<double>> domain_space = Teuchos::null,
          Teuchos::RCP<const Thyra::VectorSpaceBase<double>> range_space = Teuchos::null)
          : matrix_(std::move(matrix)),
            domain_space_(domain_space.is_null() ? create_thyra_map(matrix_->domain_map())
                                                 : std::move(domain_space)),
            range_space_(range_space.is_null() ? create_thyra_map(matrix_->range_map())
                                               : std::move(range_space))
      {
        if (dynamic_cast<const Thyra::ProductVectorSpaceBase<double>*>(range_space_.getRawPtr()))
        {
          domain_importers_ = create_block_importers(domain_space_, matrix_->domain_map());
          range_importers_ = create_block_importers(range_space_, matrix_->range_map());
        }
      }

      Teuchos::RCP<const Thyra::VectorSpaceBase<double>> domain() const override
      {
        return domain_space_;
      }

      Teuchos::RCP<const Thyra::VectorSpaceBase<double>> range() const override
      {
        return range_space_;
      }

     protected:
      bool opSupportedImpl(const Thyra::EOpTransp transpose) const override
      {
        return transpose == Thyra::NOTRANS;
      }

      void applyImpl(const Thyra::EOpTransp transpose, const Thyra::MultiVectorBase<double>& x,
          const Teuchos::Ptr<Thyra::MultiVectorBase<double>>& y, const double alpha,
          const double beta) const override
      {
        FOUR_C_ASSERT_ALWAYS(transpose == Thyra::NOTRANS,
            "The sparse Thyra wrapper supports non-transposed application only.");
        FOUR_C_ASSERT_ALWAYS(!y.is_null(), "The Thyra operator requires an output multivector.");

        if (dynamic_cast<const Thyra::ProductVectorSpaceBase<double>*>(range_space_.getRawPtr()) !=
            nullptr)
        {
          const auto flat_x = get_linalg_multi_vector_from_thyra_product(
              matrix_->domain_map(), Teuchos::rcpFromRef(x), domain_importers_);
          LinAlg::MultiVector<double> result(matrix_->range_map(), flat_x->num_vectors(), true);
          matrix_->multiply(false, *flat_x, result);

          const Teuchos::RCP<const Thyra::MultiVectorBase<double>> product_result =
              create_thyra_product_multi_vector(result, range_space_, range_importers_);
          y->linear_combination(
              Teuchos::tuple(alpha)(), Teuchos::tuple(product_result.ptr())(), beta);
          return;
        }

        const auto epetra_x = Thyra::get_Epetra_MultiVector(
            matrix_->domain_map().get_epetra_map(), Teuchos::rcpFromRef(x));
        const auto epetra_y = Thyra::get_Epetra_MultiVector(
            matrix_->range_map().get_epetra_map(), Teuchos::rcpFromRef(*y));
        const auto x_view = LinAlg::MultiVector<double>::create_view(*epetra_x);
        const auto y_view = LinAlg::MultiVector<double>::create_view(*epetra_y);

        LinAlg::MultiVector<double> result(matrix_->range_map(), epetra_x->NumVectors(), true);
        matrix_->multiply(false, *x_view, result);
        y_view->update(alpha, result, beta);
      }

     private:
      std::shared_ptr<const LinAlg::SparseOperator> matrix_;
      Teuchos::RCP<const Thyra::VectorSpaceBase<double>> domain_space_;
      Teuchos::RCP<const Thyra::VectorSpaceBase<double>> range_space_;
      BlockImporters domain_importers_;
      BlockImporters range_importers_;
    };

    void collect_block_importers(const Teuchos::RCP<const Thyra::VectorSpaceBase<double>>& space,
        const LinAlg::Map& full_map, BlockImporters& importers)
    {
      const auto product_space =
          Teuchos::rcp_dynamic_cast<const Thyra::ProductVectorSpaceBase<double>>(space, false);
      if (product_space.is_null())
      {
        const auto epetra_map = Thyra::get_Epetra_Map(space);
        FOUR_C_ASSERT_ALWAYS(!epetra_map.is_null(), "Each Thyra product leaf needs an Epetra map.");
        importers.push_back(std::make_unique<LinAlg::Import>(LinAlg::Map(*epetra_map), full_map));
        return;
      }

      for (int block = 0; block < product_space->numBlocks(); ++block)
      {
        collect_block_importers(product_space->getBlock(block), full_map, importers);
      }
    }

    BlockImporters create_block_importers(
        const Teuchos::RCP<const Thyra::VectorSpaceBase<double>>& space,
        const LinAlg::Map& full_map)
    {
      FOUR_C_ASSERT_ALWAYS(space->dim() == full_map.num_global_elements(),
          "The Thyra product space and full 4C map have different global dimensions.");

      BlockImporters importers;
      collect_block_importers(space, full_map, importers);
      return importers;
    }

    template <typename MultiVector>
    void collect_product_blocks(const Teuchos::RCP<MultiVector>& multi_vector,
        const Teuchos::RCP<const Thyra::VectorSpaceBase<double>>& space,
        std::vector<Teuchos::RCP<MultiVector>>& blocks)
    {
      const auto product_space =
          Teuchos::rcp_dynamic_cast<const Thyra::ProductVectorSpaceBase<double>>(space, false);

      if (product_space.is_null())
      {
        blocks.push_back(multi_vector);
        return;
      }

      using ProductMultiVector = std::conditional_t<std::is_const_v<MultiVector>,
          const Thyra::ProductMultiVectorBase<double>, Thyra::ProductMultiVectorBase<double>>;
      const auto product = Teuchos::rcp_dynamic_cast<ProductMultiVector>(multi_vector, true);
      FOUR_C_ASSERT_ALWAYS(product->productSpace()->numBlocks() == product_space->numBlocks(),
          "The Thyra multivector and vector space have different block counts.");

      for (int block = 0; block < product_space->numBlocks(); ++block)
      {
        const auto block_space = product_space->getBlock(block);
        if constexpr (std::is_const_v<MultiVector>)
        {
          collect_product_blocks(product->getMultiVectorBlock(block), block_space, blocks);
        }
        else
        {
          collect_product_blocks(product->getNonconstMultiVectorBlock(block), block_space, blocks);
        }
      }
    }

    Teuchos::RCP<Thyra::MultiVectorBase<double>> create_thyra_product_multi_vector(
        const LinAlg::MultiVector<double>& multi_vector,
        const Teuchos::RCP<const Thyra::VectorSpaceBase<double>>& space,
        const BlockImporters& importers)
    {
      auto thyra_vector = Thyra::createMembers(space, multi_vector.num_vectors());
      std::vector<Teuchos::RCP<Thyra::MultiVectorBase<double>>> blocks;
      collect_product_blocks(thyra_vector, space, blocks);
      FOUR_C_ASSERT_ALWAYS(blocks.size() == importers.size(),
          "The Thyra multivector and block importers have different leaf counts.");

      for (std::size_t block = 0; block < blocks.size(); ++block)
      {
        const auto& importer = *importers[block];
        const auto epetra_block =
            Thyra::get_Epetra_MultiVector(importer.target_map().get_epetra_map(), blocks[block]);
        const auto block_view = LinAlg::MultiVector<double>::create_view(*epetra_block);
        block_view->import(multi_vector, importer, LinAlg::CombineMode::insert);
      }
      return thyra_vector;
    }

    Teuchos::RCP<LinAlg::MultiVector<double>> get_linalg_multi_vector_from_thyra_product(
        const LinAlg::Map& map,
        const Teuchos::RCP<const Thyra::MultiVectorBase<double>>& thyra_vector,
        const BlockImporters& importers)
    {
      std::vector<Teuchos::RCP<const Thyra::MultiVectorBase<double>>> blocks;
      collect_product_blocks(thyra_vector, thyra_vector->range().create_strong(), blocks);
      FOUR_C_ASSERT_ALWAYS(blocks.size() == importers.size(),
          "The Thyra multivector and block importers have different leaf counts.");

      auto multi_vector = Teuchos::make_rcp<LinAlg::MultiVector<double>>(
          map, static_cast<int>(thyra_vector->domain()->dim()));
      for (std::size_t block = 0; block < blocks.size(); ++block)
      {
        const auto& importer = *importers[block];
        const auto epetra_block =
            Thyra::get_Epetra_MultiVector(importer.target_map().get_epetra_map(), blocks[block]);
        const auto block_view = LinAlg::MultiVector<double>::create_view(*epetra_block);
        multi_vector->export_to(*block_view, importer, LinAlg::CombineMode::insert);
      }
      return multi_vector;
    }
  }  // namespace

  Teuchos::RCP<const Thyra::VectorSpaceBase<double>> create_thyra_map(const LinAlg::Map& map)
  {
    return Thyra::create_VectorSpace(Teuchos::make_rcp<Epetra_Map>(map.get_epetra_map()));
  }

  Teuchos::RCP<const Thyra::LinearOpBase<double>> create_thyra_linear_op(
      std::shared_ptr<LinAlg::SparseOperator> matrix, LinAlg::DataAccess access,
      const Teuchos::RCP<const Thyra::VectorSpaceBase<double>>& domain_space,
      const Teuchos::RCP<const Thyra::VectorSpaceBase<double>>& range_space)
  {
    FOUR_C_ASSERT_ALWAYS(
        matrix != nullptr, "Cannot create a Thyra operator from a null sparse operator.");
    FOUR_C_ASSERT_ALWAYS(
        domain_space.is_null() == range_space.is_null(), "Supply both Thyra spaces or neither.");

    if (access == LinAlg::DataAccess::Copy)
    {
      if (const auto block_matrix =
              std::dynamic_pointer_cast<LinAlg::BlockSparseMatrixBase>(matrix))
      {
        auto copy = block_matrix->clone(access);
        copy->complete();
        matrix = std::move(copy);
      }
      else
      {
        const auto sparse_matrix = std::dynamic_pointer_cast<const LinAlg::SparseMatrix>(matrix);
        FOUR_C_ASSERT_ALWAYS(sparse_matrix != nullptr,
            "Copying a sparse operator requires a SparseMatrix or BlockSparseMatrixBase.");
        matrix = std::make_shared<LinAlg::SparseMatrix>(*sparse_matrix, access);
      }
    }

    const auto product_range =
        Teuchos::rcp_dynamic_cast<const Thyra::ProductVectorSpaceBase<double>>(range_space, false);
    if (product_range.is_null())
    {
      return Teuchos::make_rcp<SparseOperatorThyraWrapper>(std::move(matrix));
    }

    return Teuchos::make_rcp<SparseOperatorThyraWrapper>(
        std::move(matrix), domain_space.create_strong(), range_space.create_strong());
  }

  Teuchos::RCP<const Thyra::LinearOpBase<double>> create_thyra_linear_op(
      const LinAlg::SparseMatrix& matrix, LinAlg::DataAccess access)
  {
    if (access == LinAlg::DataAccess::Copy)
    {
      return Thyra::epetraLinearOp(Teuchos::make_rcp<Epetra_CrsMatrix>(matrix.epetra_matrix()));
    }

    return Thyra::epetraLinearOp(Teuchos::rcpFromRef(matrix.epetra_matrix()));
  }

  Teuchos::RCP<const Thyra::LinearOpBase<double>> create_thyra_linear_op(
      const LinAlg::BlockSparseMatrixBase& matrix, LinAlg::DataAccess access)
  {
    auto thyra_matrix = Thyra::defaultBlockedLinearOp<double>();
    thyra_matrix->beginBlockFill(matrix.rows(), matrix.cols());

    for (int row = 0; row < matrix.rows(); ++row)
    {
      for (int column = 0; column < matrix.cols(); ++column)
      {
        thyra_matrix->setBlock(row, column, create_thyra_linear_op(matrix(row, column), access));
      }
    }

    thyra_matrix->endBlockFill();
    return thyra_matrix;
  }

  Teuchos::RCP<Thyra::MultiVectorBase<double>> create_thyra_multi_vector(
      const LinAlg::MultiVector<double>& multi_vector, const LinAlg::Map& map)
  {
    return create_thyra_multi_vector(multi_vector, create_thyra_map(map));
  }

  Teuchos::RCP<Thyra::MultiVectorBase<double>> create_thyra_multi_vector(
      const LinAlg::MultiVector<double>& multi_vector,
      Teuchos::RCP<const Thyra::VectorSpaceBase<double>> space)
  {
    FOUR_C_ASSERT_ALWAYS(!space.is_null(), "Cannot create a multivector on a null Thyra space.");
    space = space.create_strong();

    const auto product_space =
        Teuchos::rcp_dynamic_cast<const Thyra::ProductVectorSpaceBase<double>>(space, false);
    if (product_space.is_null())
    {
      const auto view = Thyra::create_MultiVector(
          Teuchos::rcpFromRef(multi_vector.get_epetra_multi_vector()), space);
      return Teuchos::rcp_const_cast<Thyra::MultiVectorBase<double>>(view);
    }

    const auto importers = create_block_importers(space, multi_vector.get_map());
    return create_thyra_product_multi_vector(multi_vector, space, importers);
  }

  Teuchos::RCP<Epetra_Vector> get_epetra_vector_from_thyra(
      const LinAlg::Map& map, const Teuchos::RCP<Thyra::VectorBase<double>>& thyra_vector)
  {
    return Thyra::get_Epetra_Vector(map.get_epetra_map(), thyra_vector);
  }

  Teuchos::RCP<const Epetra_Vector> get_epetra_vector_from_thyra(
      const LinAlg::Map& map, const Teuchos::RCP<const Thyra::VectorBase<double>>& thyra_vector)
  {
    return Thyra::get_Epetra_Vector(map.get_epetra_map(), thyra_vector);
  }

  Teuchos::RCP<LinAlg::MultiVector<double>> get_linalg_multi_vector_from_thyra(
      const LinAlg::Map& map,
      const Teuchos::RCP<const Thyra::MultiVectorBase<double>>& thyra_vector)
  {
    FOUR_C_ASSERT_ALWAYS(!thyra_vector.is_null(), "Cannot copy a null Thyra multivector.");
    const auto space = thyra_vector->range().create_strong();

    const auto product_space =
        Teuchos::rcp_dynamic_cast<const Thyra::ProductVectorSpaceBase<double>>(space, false);
    if (product_space.is_null())
    {
      const auto epetra_vector = Thyra::get_Epetra_MultiVector(map.get_epetra_map(), thyra_vector);
      FOUR_C_ASSERT_ALWAYS(map.same_as(epetra_vector->Map()),
          "The flat Thyra multivector uses a different map than the requested 4C map.");
      return Teuchos::make_rcp<LinAlg::MultiVector<double>>(*epetra_vector);
    }

    const auto importers = create_block_importers(space, map);
    return get_linalg_multi_vector_from_thyra_product(map, thyra_vector, importers);
  }
}  // namespace Core::LinearSolver::Utils

FOUR_C_NAMESPACE_CLOSE
