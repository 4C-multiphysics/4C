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
   * Calculate flow velocity and vessel area as primary variables in a pipe over time. Pressure
   * and flux can be determined from these two variables. For calculation, the governing
   * equations are solved on each element and then assembled for the whole geometry. (I) : (par
   * A / par t) + (par (A * u) / par x) = 0 (II) : (par u / par t) + 1/rho (par p / par x) +
   * viscosity * u / A = 0
   */
  void pipe_flow_1d_main();
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE

#endif
