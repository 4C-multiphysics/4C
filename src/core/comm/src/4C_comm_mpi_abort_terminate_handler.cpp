// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_comm_mpi_abort_terminate_handler.hpp"

#include "4C_utils_exceptions.hpp"

#include <mpi.h>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string_view>

FOUR_C_NAMESPACE_OPEN

void Core::Communication::set_mpi_abort_terminate_handler()
{
  std::set_terminate(
      []()
      {
        constexpr std::string_view line =
            "\n=========================================================================\n";
        std::cout << std::flush;
        std::cerr << "\n" << line;
        try
        {
          if (std::exception_ptr exception = std::current_exception())
            std::rethrow_exception(exception);
          std::cerr << "std::terminate() was called without an exception.";
        }
        catch (const Core::Exception& err)
        {
          std::cerr << err.what_with_stacktrace();
        }
        catch (const std::exception& err)
        {
          std::cerr << err.what();
        }
        catch (...)
        {
          std::cerr << "Unknown exception.";
        }
        std::cerr << line << "\n" << std::flush;

#ifdef FOUR_C_ENABLE_CORE_DUMP
        std::abort();
#else
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
      });
}

FOUR_C_NAMESPACE_CLOSE
