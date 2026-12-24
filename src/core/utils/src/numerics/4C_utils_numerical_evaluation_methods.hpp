// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_UTILS_NUMERICAL_EVALUATION_METHODS_HPP
#define FOUR_C_UTILS_NUMERICAL_EVALUATION_METHODS_HPP

#include "4C_config.hpp"

#include "4C_linalg_symmetric_tensor.hpp"
#include "4C_linalg_tensor.hpp"
#include "4C_linalg_tensor_internals.hpp"

#include <concepts>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <span>
#include <type_traits>

FOUR_C_NAMESPACE_OPEN

namespace Core::Utils
{
  /*!
   * @brief Structure holding the values of a function f(x) and its first derivative dfdx(x) and
   * second derivative ddfddx(x) at x
   */
  struct ValuesFunctAndFunctDerivs
  {
    double val_funct;
    double val_deriv_funct;
    double val_deriv_deriv_funct;
  };

  /*!
   * @brief Find a zero of a continuous function using the bisection method
   *
   * Find a zero of the scalar-valued continuous function func defined on an interval [a, b]
   * given the starting endpoints of the interval a_init and b_init. Note that f(a) and f(b)
   * need to have opposite signs.
   *
   * The input function needs to be defined as a function that accepts the argument x and that
   * returns a double holding f(x)
   *
   * @param[in]     func Scalar function f(x) whose zero should be found
   * @param[in]     a_init Starting point of a for the interval [a,b]
   * @param[in]     b_init Starting point of b for the interval [a,b]
   * @param[in]     tol Tolerance for the zero value f(c)
   * @param[in]     maxiter Maximal number of iterations
   * @return        c Midpoint c where f(c) is zero
   */
  double bisection(const std::function<double(double)>& func, const double a_init,
      const double b_init, const double tol, const int maxiter);

  /*!
   * @brief Evaluate a function f(x) and the first and second derivatives w.r.t. x using central
   * differences
   *
   * @param[in]     func Scalar function f(x) to be evaluated
   * @param[in]     x Point x where f(x) and derivatives should be evaluated
   * @param[in]     delta_x Step size x_{i+1}-x_i
   */
  ValuesFunctAndFunctDerivs evaluate_function_and_derivatives_central_differences(
      const std::function<double(double)>& func, const double x, const double delta_x);

  /*!
   * @brief Evaluate the first derivative of a function f(x) w.r.t. x at @p x using central
   * differences
   *
   * For a scalar \f$ x \f$, the derivative is
   * \f$ \frac{\partial f}{\partial x} \approx \frac{f(x + \Delta x) - f(x - \Delta x)}{2 \Delta x}
   * \f$. For a tensor \f$ \boldsymbol{x} \f$, f is perturbed along each basis tensor
   * \f$ \boldsymbol{e}_i \f$ of the shape of \f$ \boldsymbol{x} \f$, e.g.,
   * \f$ \boldsymbol{e}_k \otimes \boldsymbol{e}_l \f$ for a 2-tensor:
   * \f$ \frac{\partial f}{\partial \boldsymbol{x}} \approx \sum_i
   * \frac{f(\boldsymbol{x} + \Delta x \boldsymbol{e}_i) - f(\boldsymbol{x} - \Delta x
   * \boldsymbol{e}_i)}{2 \Delta x} \otimes \boldsymbol{e}_i \f$.
   *
   * For a symmetric 2-tensor \f$ \boldsymbol{x} \f$, f is evaluated at the symmetric part of the
   * perturbed full tensor, which yields the derivative with minor symmetry.
   *
   * @param[in]     func Function f(x) that returns a scalar, a tensor or a symmetric tensor
   * @param[in]     x Scalar, tensor (or tensor view) or symmetric 2-tensor at which the derivative
   * is evaluated
   * @param[in]     delta_x Step size
   * @return Derivative with the indices of f followed by those of x
   */
  template <typename Function, typename X>
    requires(std::invocable<const Function&, const X&> &&
             (std::is_arithmetic_v<X> ||
                 (Core::LinAlg::is_tensor<X> && !Core::LinAlg::is_compressed_tensor<X>) ||
                 (Core::LinAlg::is_symmetric_tensor<X> && X::rank() == 2)))
  auto evaluate_derivative_central_differences(
      const Function& func, const X& x, const double delta_x)
  {
    if constexpr (std::is_arithmetic_v<X>)
    {
      return (func(x + delta_x) - func(x - delta_x)) / (2.0 * delta_x);
    }
    else if constexpr (Core::LinAlg::is_symmetric_tensor<X>)
    {
      using NumberType = std::remove_cv_t<typename X::value_type>;
      const auto func_of_full_tensor = [&](const auto& x_full)
      {
        return func(Core::LinAlg::assume_symmetry(
            NumberType(0.5) * (x_full + Core::LinAlg::transpose(x_full))));
      };
      return evaluate_derivative_central_differences(
          func_of_full_tensor, Core::LinAlg::get_full(x), delta_x);
    }
    else
    {
      using NumberType = std::remove_cv_t<typename X::value_type>;
      // owning type, such that tensor views can be used as well
      using OwningTensorTypeX = Core::LinAlg::OwningTensorType<X>;

      // df/dx_i dyadic e_i
      const auto dyadic = [](const auto& df_dx_i, const OwningTensorTypeX& e_i)
      {
        using Y = std::remove_cvref_t<decltype(df_dx_i)>;
        if constexpr (Core::LinAlg::is_scalar<Y>)
          return df_dx_i * e_i;
        else if constexpr (Core::LinAlg::is_compressed_tensor<Y>)
          return Core::LinAlg::dyadic(Core::LinAlg::get_full(df_dx_i), e_i);
        else
          return Core::LinAlg::dyadic(df_dx_i, e_i);
      };

      // the result has the same type as the dyadic product of the function value and the input
      // tensor
      decltype(dyadic(func(x), OwningTensorTypeX{})) dfdx{};
      for (std::size_t i = 0; i < X::size(); ++i)
      {
        OwningTensorTypeX e_i{};
        e_i.data()[i] = 1.0;

        const OwningTensorTypeX x_plus = x + NumberType(delta_x) * e_i;
        const OwningTensorTypeX x_minus = x - NumberType(delta_x) * e_i;
        dfdx += dyadic((func(x_plus) - func(x_minus)) / (2.0 * delta_x), e_i);
      }
      return dfdx;
    }
  }

  /// Status for the computation of the general, signed log-sum-exp operation \f$ \log(y) =
  /// \log\left[\sum_{i=1}^{N} p_i \exp( x_i )\right] \f$
  enum class SignedLogSumExpStatus
  {
    success,        ///< successful computation
    zero_argument,  ///< argument \f$ \left[\sum_{i=1}^{N} p_i \exp( x_i )\right]\f$ is numerically
                    ///< too close to 0.0 such that evaluating its logarithm leads to \f$ - \infty
                    ///< \f$
    overflow,       ///< computation leads to overflow due to high input prefactors
  };

  /// Result struct for the general, signed log-sum-exp operation \f$ \log(y) =
  /// \log\left[\sum_{i=1}^{N} p_i \exp( x_i )\right] \f$
  struct SignedLogSumExpResult
  {
    /// logarithm of the absolute value \f$ \log(\left| y \right|) \f$
    double log_abs;

    /// sign \f$ \mathrm{sign} (y) \f$; either -1.0 or 1.0
    double sign;

    /// status of the evaluation
    SignedLogSumExpStatus eval_status;
  };

  /// Compute the general, signed log-sum-exp operation \f$ \log(y) =  \log\left[\sum_{i = 1}^{N}
  /// p_i  \exp( x_i )\right] \f$ for given \p log_values \f$ x_i \f$ and \p prefactors \f$ p_i \f$.
  /// Note that the function internally asserts that the given \p log_values and \p prefactors are
  /// finite doubles; the calling procedure must ensure this requirement. Precision will be lost for
  /// extremely high magnitude inputs. Also, the prefactors are not allowed to be under machine
  /// precision in the current implementation.
  SignedLogSumExpResult signed_log_sum_exp(
      std::span<const double> log_values, std::span<const double> prefactors);

  /// \overload Convenience function with initializer lists
  SignedLogSumExpResult signed_log_sum_exp(
      std::initializer_list<double> log_values, std::initializer_list<double> prefactors);

}  // namespace Core::Utils

FOUR_C_NAMESPACE_CLOSE

#endif
