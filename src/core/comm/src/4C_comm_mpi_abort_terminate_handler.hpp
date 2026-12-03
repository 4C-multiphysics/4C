// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_COMM_MPI_ABORT_TERMINATE_HANDLER_HPP
#define FOUR_C_COMM_MPI_ABORT_TERMINATE_HANDLER_HPP

#include "4C_config.hpp"

FOUR_C_NAMESPACE_OPEN

namespace Core::Communication
{
  /**
   * Set a std::terminate handler that prints an uncaught exception and aborts all MPI ranks. The
   * stack is not unwound, so destructors that communicate (e.g. MUMPS) cannot hang if only some
   * ranks throw.
   *
   * With FOUR_C_ENABLE_CORE_DUMP, std::abort() is called instead to write a core file.
   */
  void set_mpi_abort_terminate_handler();
}  // namespace Core::Communication

FOUR_C_NAMESPACE_CLOSE

#endif
