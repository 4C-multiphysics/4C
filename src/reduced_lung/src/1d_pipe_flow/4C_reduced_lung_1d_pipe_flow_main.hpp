// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_MAIN_HPP
#define FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_MAIN_HPP

#include "4C_config.hpp"

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  /**
   * @brief Run the 1D pipe flow simulation for the global 4C problem instance.
   */
  void pipe_flow_1d_main();
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE

#endif
