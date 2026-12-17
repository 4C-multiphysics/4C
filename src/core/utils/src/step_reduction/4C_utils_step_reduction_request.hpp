// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_UTILS_STEP_REDUCTION_REQUEST_HPP
#define FOUR_C_UTILS_STEP_REDUCTION_REQUEST_HPP

#include "4C_config.hpp"

#include <mpi.h>

#include <functional>
#include <optional>
#include <string>

FOUR_C_NAMESPACE_OPEN

namespace Core::Utils::StepReduction
{

  /*!
   * \brief Request a retry of the current step with a smaller step size.
   *
   * This can be called by any rank which cannot evaluate the current state reliably, but a
   * smaller step may make the next attempt valid. This function always throws and does not return.
   *
   * A valid request is only made inside a \ref run_and_synchronize_requests() call nested in an
   * enabled \ref run_and_detect_synchronized_request() call. If called outside such a context, this
   * function throws a regular \ref Core::Exception instead, including the provided \p reason.
   *
   * @param reason Short diagnostic text explaining why a smaller step is requested.
   * @param detailed_reason Optionally, a longer diagnostic error message that is printed instead of
   * \p reason in case the time-step request is invalid. If not given, \p reason is used.
   */
  [[noreturn]] void request_or_throw_error(
      const std::string& reason, const std::optional<std::string>& detailed_reason = std::nullopt);

  /*!
   * \brief Run \p evaluation and synchronize rank-local step-reduction requests.
   *
   * If called inside an enabled \ref run_and_detect_synchronized_request(), this function allows
   * ranks to make valid \ref request_or_throw_error() calls inside \p evaluation.
   * If at least one rank does so, the request is synchronized over \p comm and signaled to the
   * enclosing \ref run_and_detect_synchronized_request() call.
   *
   * Calling this function outside an enabled \ref run_and_detect_synchronized_request() call is
   * valid but does not enable valid \ref request_or_throw_error() calls and will not enter a
   * collective.
   *
   * @note Use this around the smallest evaluation region that may request a step reduction and is
   * entered by every rank in \p comm.
   *
   * @note Only step-reduction requests are synchronized here. Other exceptions
   * propagate unchanged.
   *
   * @warning Inside an enabled \ref run_and_detect_synchronized_request(), this function ends with
   * an MPI collective. A rank that calls \ref request_or_throw_error() leaves \p evaluation early
   * and continues directly with that collective. To avoid deadlocks:
   * - \p evaluation must not contain an MPI collective itself, since
   *   requesting ranks might skip it.
   * - Unrelated exceptions that leave \p evaluation on only some ranks must
   *   terminate the program. Catching them further up and continuing leads to a deadlock.
   *
   * @param comm Communicator over which rank-local requests are synchronized.
   * @param evaluation Evaluation function that may request a step reduction on a single rank.
   */
  void run_and_synchronize_requests(MPI_Comm comm, const std::function<void()>& evaluation);

  /*!
   * \brief Run \p operation and detect synchronized step-reduction requests.
   *
   * The \p operation may contain calls to \ref run_and_synchronize_requests(). If a step
   * reduction is requested in any such call, the synchronized request is detected here and
   * this function returns \c true. If no step reduction is requested, the operation
   * completes normally and this function returns \c false. If \p enable_requests is
   * \c false, requests produce a diagnostic error instead. Exceptions unrelated to step reduction
   * propagate unchanged.
   *
   * @note Use this function around algorithmic steps that may request a step reduction, at a level
   * that can decide that the current step is reduced and retried.
   *
   * @param enable_requests Whether the calling algorithm is configured to allow
   * step-reduction requests. This should be an input parameter of that algorithm.
   * @param operation Algorithmic operation in which synchronized requests should be detected.
   * @return \c true if step reduction was requested, otherwise \c false.
   */
  [[nodiscard]] bool run_and_detect_synchronized_request(
      bool enable_requests, const std::function<void()>& operation);

}  // namespace Core::Utils::StepReduction

FOUR_C_NAMESPACE_CLOSE

#endif
