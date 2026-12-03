# This file is part of 4C multiphysics licensed under the
# GNU Lesser General Public License v3.0 or later.
#
# See the LICENSE.md file in the top-level for license information.
#
# SPDX-License-Identifier: LGPL-3.0-or-later

if(NOT FOUR_C_WITH_GOOGLETEST)
  return()
endif()

# Set up manually: four_c_auto_define_tests() expects a GoogleTest that exits normally, but this run
# must abort all ranks.
set(_target unittests_core_mpi_abort_terminate_handler)
add_executable(${_target} 4C_comm_mpi_abort_terminate_handler_test.cpp)
set_target_properties(${_target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/tests)
target_link_libraries(${_target} PRIVATE four_c_private_compile_interface core_module)
add_dependencies(unittests ${_target})

separate_arguments(_mpiexec_args UNIX_COMMAND ${_mpiexec_all_args_for_testing})
add_test(
  NAME ${_target} COMMAND ${MPIEXEC_EXECUTABLE} ${_mpiexec_args} -np 2 $<TARGET_FILE:${_target}>
  )
set_tests_properties(
  ${_target}
  PROPERTIES PASS_REGULAR_EXPRESSION
             "Error on rank 0 only"
             TIMEOUT
             ${UNITTEST_TIMEOUT}
             LABELS
             minimal
             PROCESSORS
             2
  )
