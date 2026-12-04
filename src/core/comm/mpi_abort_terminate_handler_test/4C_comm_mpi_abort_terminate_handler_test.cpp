// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_comm_mpi_abort_terminate_handler.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_utils_exceptions.hpp"

#include <mpi.h>

// Two ranks: rank 0 throws, the run must abort instead of hanging in a communicating destructor.

using namespace FourC;

namespace
{
  struct CommunicatesOnDestruction
  {
    MPI_Comm comm;
    ~CommunicatesOnDestruction() { MPI_Barrier(comm); }
  };
}  // namespace

int main(int argc, char* argv[])
{
  MPI_Init(&argc, &argv);
  Core::Communication::set_mpi_abort_terminate_handler();

  {
    MPI_Comm solver_comm;
    MPI_Comm_dup(MPI_COMM_WORLD, &solver_comm);
    CommunicatesOnDestruction solver{solver_comm};

    if (Core::Communication::my_mpi_rank(MPI_COMM_WORLD) == 0)
      FOUR_C_THROW("Error on rank 0 only.");

    MPI_Barrier(MPI_COMM_WORLD);
  }

  MPI_Finalize();
  return 0;
}
