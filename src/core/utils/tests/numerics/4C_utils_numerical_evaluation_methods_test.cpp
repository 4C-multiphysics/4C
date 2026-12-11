// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_utils_numerical_evaluation_methods.hpp"

#include "4C_linalg_symmetric_tensor.hpp"
#include "4C_linalg_tensor.hpp"
#include "4C_linalg_tensor_einstein.hpp"
#include "4C_linalg_tensor_generators.hpp"
#include "4C_unittest_utils_assertions_test.hpp"
#include "4C_utils_exceptions.hpp"

#include <complex>
#include <limits>

FOUR_C_NAMESPACE_OPEN

namespace
{
  TEST(CoreUtilsTest, Bisection)
  {
    std::function<double(double)> function = [](double x) { return std::pow(x, 2) - 1; };

    double root = Core::Utils::bisection(function, 0.0, 5.0, 1e-12, 200);

    EXPECT_NEAR(root, 1.0, 1e-12);
  }

  // non-symmetric, such that a mix-up of the indices of the result is detected
  const Core::LinAlg::Tensor<double, 3, 3> A = {
      {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 10.0}}};
  const Core::LinAlg::Tensor<double, 3, 3> I =
      Core::LinAlg::get_full(Core::LinAlg::TensorGenerators::identity<double, 3, 3>);
  const Core::LinAlg::Tensor<double, 3, 3> defgrad = {
      {{1.1, 0.2, 0.3}, {0.4, 1.2, 0.5}, {0.6, 0.7, 1.3}}};

  TEST(CoreUtilsTest, EvaluateDerivativeCentralDifferencesOfScalarFunctionOfScalar)
  {
    const auto f = [](const double x) { return x * x * x; };

    // the truncation error is h^2/6 f'''(x) = h^2
    EXPECT_NEAR(Core::Utils::evaluate_derivative_central_differences(f, 2.0, 1.0e-4), 12.0, 1.0e-7);
  }

  TEST(CoreUtilsTest, EvaluateDerivativeCentralDifferencesOfScalarFunctionOfTensor)
  {
    // f = A : F, df/dF = A
    const auto f = [](const Core::LinAlg::Tensor<double, 3, 3>& F)
    { return Core::LinAlg::ddot(A, F); };

    FOUR_C_EXPECT_NEAR(
        Core::Utils::evaluate_derivative_central_differences(f, defgrad, 1.0e-6), A, 1.0e-8);
  }

  TEST(CoreUtilsTest, EvaluateDerivativeCentralDifferencesOfTensorFunctionOfTensor)
  {
    // f = A F, df_ij/dF_kl = A_ik delta_jl
    const auto f = [](const Core::LinAlg::Tensor<double, 3, 3>& F)
    { return Core::LinAlg::dot(A, F); };

    const Core::LinAlg::Tensor<double, 3, 3, 3, 3> dfdF = Core::LinAlg::einsum<"ik", "jl">(A, I);

    FOUR_C_EXPECT_NEAR(
        Core::Utils::evaluate_derivative_central_differences(f, defgrad, 1.0e-6), dfdF, 1.0e-8);
  }

  TEST(CoreUtilsTest, EvaluateDerivativeCentralDifferencesOfSymmetricTensorFunctionOfTensor)
  {
    // f = A F + (A F)^T, df_ij/dF_kl = A_ik delta_jl + A_jk delta_il
    const auto f = [](const Core::LinAlg::Tensor<double, 3, 3>& F)
    {
      const Core::LinAlg::Tensor<double, 3, 3> AF = Core::LinAlg::dot(A, F);
      return Core::LinAlg::assume_symmetry(AF + Core::LinAlg::transpose(AF));
    };

    const Core::LinAlg::Tensor<double, 3, 3, 3, 3> dfdF =
        Core::LinAlg::einsum<"ik", "jl">(A, I) + Core::LinAlg::einsum<"jk", "il">(A, I);

    FOUR_C_EXPECT_NEAR(
        Core::Utils::evaluate_derivative_central_differences(f, defgrad, 1.0e-6), dfdF, 1.0e-8);
  }

  const Core::LinAlg::SymmetricTensor<double, 3, 3> A_sym =
      Core::LinAlg::assume_symmetry(A + Core::LinAlg::transpose(A));
  const Core::LinAlg::SymmetricTensor<double, 3, 3> x_sym = Core::LinAlg::assume_symmetry(
      Core::LinAlg::Tensor<double, 3, 3>{{{1.1, 0.2, 0.3}, {0.2, 1.2, 0.5}, {0.3, 0.5, 1.3}}});

  TEST(CoreUtilsTest, EvaluateDerivativeCentralDifferencesOfScalarFunctionOfSymmetricTensor)
  {
    // f = A : x, df/dx = A. Central differences are exact for f being at most quadratic, so the
    // step size only affects round-off.
    const auto f = [](const Core::LinAlg::SymmetricTensor<double, 3, 3>& x)
    { return Core::LinAlg::ddot(A_sym, x); };

    FOUR_C_EXPECT_NEAR(
        Core::Utils::evaluate_derivative_central_differences(f, x_sym, 1.0e-4), A_sym, 1.0e-8);
  }

  TEST(
      CoreUtilsTest, EvaluateDerivativeCentralDifferencesOfSymmetricTensorFunctionOfSymmetricTensor)
  {
    // f = tr(x) x, df/dx = x dyadic I + tr(x) II_sym (exact, see above)
    const auto f = [](const Core::LinAlg::SymmetricTensor<double, 3, 3>& x)
    { return Core::LinAlg::trace(x) * x; };

    const Core::LinAlg::SymmetricTensor<double, 3, 3, 3, 3> dfdx =
        Core::LinAlg::dyadic(x_sym, Core::LinAlg::TensorGenerators::identity<double, 3, 3>) +
        Core::LinAlg::trace(x_sym) *
            Core::LinAlg::TensorGenerators::symmetric_identity<double, 3, 3, 3, 3>;

    FOUR_C_EXPECT_NEAR(
        Core::Utils::evaluate_derivative_central_differences(f, x_sym, 1.0e-4), dfdx, 1.0e-8);
  }

  TEST(CoreUtilsTest, EvaluateDerivativeCentralDifferencesAtTensorView)
  {
    // f = A : F, df/dF = A
    const auto f = [](const Core::LinAlg::TensorView<const double, 3, 3>& F)
    { return Core::LinAlg::ddot(A, F); };

    const Core::LinAlg::TensorView<const double, 3, 3> defgrad_view = defgrad;

    FOUR_C_EXPECT_NEAR(
        Core::Utils::evaluate_derivative_central_differences(f, defgrad_view, 1.0e-6), A, 1.0e-8);
  }

  TEST(CoreUtilsTest, EvaluateDerivativeCentralDifferencesOfComplexFunctionOfTensor)
  {
    // f = A : F + i tr(F), df/dF = A + i I
    const auto f = [](const Core::LinAlg::Tensor<double, 3, 3>& F)
    { return std::complex<double>(Core::LinAlg::ddot(A, F), Core::LinAlg::trace(F)); };

    const Core::LinAlg::Tensor<std::complex<double>, 3, 3> dfdF =
        Core::Utils::evaluate_derivative_central_differences(f, defgrad, 1.0e-6);

    for (std::size_t i = 0; i < 3; ++i)
    {
      for (std::size_t j = 0; j < 3; ++j)
      {
        EXPECT_NEAR(dfdF(i, j).real(), A(i, j), 1.0e-8);
        EXPECT_NEAR(dfdF(i, j).imag(), I(i, j), 1.0e-8);
      }
    }
  }

  TEST(CoreUtilsTest, EvaluateDerivativeCentralDifferencesOfScalarFunctionOfFloatSymmetricTensor)
  {
    // f = A : x, df/dx = A. The tolerance accounts for the perturbation being rounded to float.
    const auto f = [](const Core::LinAlg::SymmetricTensor<float, 3, 3>& x)
    { return Core::LinAlg::ddot(A_sym, x); };

    const Core::LinAlg::SymmetricTensor<float, 3, 3> x_sym_float =
        Core::LinAlg::assume_symmetry(Core::LinAlg::Tensor<float, 3, 3>{
            {{1.1f, 0.2f, 0.3f}, {0.2f, 1.2f, 0.5f}, {0.3f, 0.5f, 1.3f}}});

    FOUR_C_EXPECT_NEAR(Core::Utils::evaluate_derivative_central_differences(f, x_sym_float, 1.0e-2),
        A_sym, 1.0e-4);
  }

  TEST(CoreUtilsTest, EvaluateFunctionAndDerivativesCentralDifferences)
  {
    // f = x^2 + 1, df/dx = 2x, d^2f/dx^2 = 2
    const auto f = [](const double x) { return x * x + 1.0; };

    const Core::Utils::ValuesFunctAndFunctDerivs f_df_ddf =
        Core::Utils::evaluate_function_and_derivatives_central_differences(f, 1.5, 1.0e-3);

    EXPECT_DOUBLE_EQ(f_df_ddf.val_funct, 3.25);
    EXPECT_NEAR(f_df_ddf.val_deriv_funct, 3.0, 1.0e-10);
    EXPECT_NEAR(f_df_ddf.val_deriv_deriv_funct, 2.0, 1.0e-6);
  }

  TEST(CoreUtilsTest, SignedLogSumExp)
  {
    const double max_double = std::numeric_limits<double>::max();

    // consistency tests on vector sizes
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(std::ignore = Core::Utils::signed_log_sum_exp({}, {}),
        Core::Exception, "No values were given for this computation");
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        std::ignore = Core::Utils::signed_log_sum_exp({1.0, 2.0}, {1.0}), Core::Exception,
        "The number of values must match the number of prefactors: currently 2 versus 1, "
        "respectively");

    // single double test
    const auto lse_single_double = Core::Utils::signed_log_sum_exp({std::log(2.0)}, {1.0});
    EXPECT_EQ(lse_single_double.eval_status, Core::Utils::SignedLogSumExpStatus::success);
    EXPECT_DOUBLE_EQ(lse_single_double.log_abs, std::log(2.0));
    EXPECT_EQ(lse_single_double.sign, 1.0);

    const auto lse_single_negative_double =
        Core::Utils::signed_log_sum_exp({std::log(2.0)}, {-1.0});
    EXPECT_EQ(lse_single_negative_double.eval_status, Core::Utils::SignedLogSumExpStatus::success);
    EXPECT_DOUBLE_EQ(lse_single_negative_double.log_abs, std::log(2.0));
    EXPECT_EQ(lse_single_negative_double.sign, -1.0);

    // different tests for two doubles
    const auto lse_diff_two_doubles =
        Core::Utils::signed_log_sum_exp({std::log(2.0), std::log(1.0)}, {1.0, -1.0});
    EXPECT_EQ(lse_diff_two_doubles.eval_status, Core::Utils::SignedLogSumExpStatus::success);
    EXPECT_DOUBLE_EQ(lse_diff_two_doubles.log_abs, 0.0);
    EXPECT_EQ(lse_diff_two_doubles.sign, 1.0);

    const auto lse_sum_two_negative_doubles =
        Core::Utils::signed_log_sum_exp({std::log(2.0), std::log(1.0)}, {-1.0, -1.0});
    EXPECT_EQ(
        lse_sum_two_negative_doubles.eval_status, Core::Utils::SignedLogSumExpStatus::success);
    EXPECT_DOUBLE_EQ(lse_sum_two_negative_doubles.log_abs, std::log(3.0));
    EXPECT_EQ(lse_sum_two_negative_doubles.sign, -1.0);

    const auto lse_sum_negative_exponents =
        Core::Utils::signed_log_sum_exp({-2.0, -1.0}, {-1.0, -1.0});
    EXPECT_EQ(lse_sum_negative_exponents.eval_status, Core::Utils::SignedLogSumExpStatus::success);
    EXPECT_DOUBLE_EQ(lse_sum_negative_exponents.log_abs, std::log(std::exp(-2.0) + std::exp(-1.0)));
    EXPECT_EQ(lse_sum_negative_exponents.sign, -1.0);

    const auto lse_sum_high_doubles = Core::Utils::signed_log_sum_exp({1000.0, 999.0}, {1.0, 1.0});
    EXPECT_EQ(lse_sum_high_doubles.eval_status, Core::Utils::SignedLogSumExpStatus::success);
    EXPECT_DOUBLE_EQ(lse_sum_high_doubles.log_abs, 1000.0 + std::log(1 + std::exp(-1.0)));
    EXPECT_EQ(lse_sum_high_doubles.sign, 1.0);

    const auto lse_sum_low_doubles = Core::Utils::signed_log_sum_exp({-1000.0, -999.0}, {1.0, 1.0});
    EXPECT_EQ(lse_sum_low_doubles.eval_status, Core::Utils::SignedLogSumExpStatus::success);
    EXPECT_DOUBLE_EQ(lse_sum_low_doubles.log_abs, -999.0 + std::log(1 + std::exp(-1.0)));
    EXPECT_EQ(lse_sum_low_doubles.sign, 1.0);
    // verification: naive summation gives 0.0, which would mean that computing the logarithm this
    // way instead of using log-sum-exp would result in \f$ - \infty \f$
    EXPECT_DOUBLE_EQ(std::exp(-1000.0) + std::exp(-999.0), 0.0);

    // tests for three and four doubles
    const auto lse_mixed_sum_of_three_doubles = Core::Utils::signed_log_sum_exp(
        {std::log(2.0), std::log(1.0), std::log(1.0)}, {1.0, 1.0, -1.0});
    EXPECT_EQ(
        lse_mixed_sum_of_three_doubles.eval_status, Core::Utils::SignedLogSumExpStatus::success);
    EXPECT_DOUBLE_EQ(lse_mixed_sum_of_three_doubles.log_abs, std::log(2.0));
    EXPECT_EQ(lse_mixed_sum_of_three_doubles.sign, 1.0);

    const auto lse_mixed_sum_of_four_doubles_negative = Core::Utils::signed_log_sum_exp(
        {std::log(2.0), std::log(1.0), std::log(1.0), 2.0 * std::log(2.0)}, {1.0, 1.0, -1.0, -1.0});
    EXPECT_EQ(lse_mixed_sum_of_four_doubles_negative.eval_status,
        Core::Utils::SignedLogSumExpStatus::success);
    EXPECT_DOUBLE_EQ(lse_mixed_sum_of_four_doubles_negative.log_abs, std::log(2.0));
    EXPECT_EQ(lse_mixed_sum_of_four_doubles_negative.sign, -1.0);

    const auto lse_stable_even_for_max_prefactors = Core::Utils::signed_log_sum_exp(
        {std::log(1.0), std::log(1.0), std::log(1.0)}, {max_double, max_double, -max_double});
    EXPECT_EQ(lse_stable_even_for_max_prefactors.eval_status,
        Core::Utils::SignedLogSumExpStatus::success);
    EXPECT_DOUBLE_EQ(lse_stable_even_for_max_prefactors.log_abs, std::log(max_double));
    EXPECT_EQ(lse_stable_even_for_max_prefactors.sign, 1.0);

    // --> trigger different error / zero_argument / overflow cases

    // provided arguments must be evaluable
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        std::ignore = Core::Utils::signed_log_sum_exp({max_double * 2}, {1.0}), Core::Exception,
        "Given log_value inf with index 0 is non-finite! The calling procedure must deal with such "
        "cases itself!");
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        std::ignore = Core::Utils::signed_log_sum_exp({0.0, -1000.0}, {0.0, 1.0}), Core::Exception,
        "Given prefactor 0 with index 0 has an absolute value smaller than precision epsilon");
    FOUR_C_EXPECT_THROW_WITH_MESSAGE(
        std::ignore = Core::Utils::signed_log_sum_exp({1.0}, {max_double * 2}), Core::Exception,
        "Given prefactor inf with index 0 is non-finite! The calling procedure must deal with such "
        "cases itself!");

    // zero_argument happening due to cancellation of the terms (reduced sum = 0)
    EXPECT_EQ(Core::Utils::signed_log_sum_exp({0.0, 0.0}, {1.0, -1.0}).eval_status,
        Core::Utils::SignedLogSumExpStatus::zero_argument);
    EXPECT_EQ(Core::Utils::signed_log_sum_exp({1.0, 1.0, 1.0}, {1.0, 1.0, -2.0}).eval_status,
        Core::Utils::SignedLogSumExpStatus::zero_argument);  // also exercises prefactors
                                                             // different than 1.0 / -1.0
    EXPECT_EQ(Core::Utils::signed_log_sum_exp({1.0, 1.0 - 1.0e-15}, {1.0, -1.0}).eval_status,
        Core::Utils::SignedLogSumExpStatus::success);  // no complete cancellation!

    // overflow occurring through very high values
    EXPECT_EQ(Core::Utils::signed_log_sum_exp({max_double, max_double}, {max_double, max_double})
                  .eval_status,
        Core::Utils::SignedLogSumExpStatus::overflow);
  }

}  // namespace
FOUR_C_NAMESPACE_CLOSE
