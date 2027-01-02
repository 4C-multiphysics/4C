# This file is part of 4C multiphysics licensed under the
# GNU Lesser General Public License v3.0 or later.
#
# See the LICENSE.md file in the top-level for license information.
#
# SPDX-License-Identifier: LGPL-3.0-or-later

four_c_auto_define_tests()

if(TARGET unittests_core.np2)
  separate_arguments(_static_crs_mpi_args UNIX_COMMAND ${_mpiexec_all_args_for_testing})
  add_test(
    NAME unittests_core_runtime_profile_static
    COMMAND
      ${MPIEXEC_EXECUTABLE} ${_static_crs_mpi_args} -np 2 $<TARGET_FILE:unittests_core.np2>
      --gtest_filter=SparseAlgebraStaticProfileTest.RuntimeDefaultAndExplicitProfiles:SparseAlgebraStaticProfileTest.DISABLED_RequireStaticRuntimeProfile
      --gtest_also_run_disabled_tests
    )
  set_tests_properties(
    unittests_core_runtime_profile_static
    PROPERTIES ENVIRONMENT
               "FOUR_C_CRS_STORAGE_PROFILE=static"
               PROCESSORS
               2
               LABELS
               static_crs
    )
endif()

file(GLOB_RECURSE SUPPORT_FILES test_matrices/*.mm)
four_c_add_support_files_to_test(${AUTO_DEFINED_TEST_NAME} SUPPORT_FILES ${SUPPORT_FILES})
