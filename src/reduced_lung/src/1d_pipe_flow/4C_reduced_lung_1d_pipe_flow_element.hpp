// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_ELEMENT_HPP
#define FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_ELEMENT_HPP

#include "4C_config.hpp"

#include "4C_fem_general_element.hpp"
#include "4C_linalg_fixedsizematrix.hpp"
#include "4C_linalg_serialdensematrix.hpp"
#include "4C_linalg_serialdensevector.hpp"

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  struct System;

  /**
   * Computes and returns element length.
   */
  double compute_length(const Core::Elements::Element& element);

  /**
   * Computes the matrix of shape functions according to SUPG.
   * The SUPG shape functions are defined as Psi = N + delta * H^T * dNdxi * dxidx.
   * Since the problem has two unknowns, A and u, a matrix of shape functions needs to be defined.
   *
   * The result is stored in @param Psi_matrix .
   * The normal shape functions N are passed in matrix form in @param N_matrix .
   * The associated derivative matrix in @param dNdxi_matrix .
   * The @param flux_jacobian is defined by H = [u A, c^2/ A u] and @param delta is defined by L /
   * (2*lambda_max).
   * The derivative dxidx is defined by 2 / @param L
   */
  void compute_psi_matrix(Core::LinAlg::Matrix<2, 4>& Psi_matrix,
      const Core::LinAlg::Matrix<2, 4>& N_matrix, const Core::LinAlg::Matrix<2, 4>& dNdxi_matrix,
      const Core::LinAlg::Matrix<2, 2>& flux_jacobian, const double L, const double delta);

  /**
   * Evaluate the contributions of one element to the mass matrix and the right hand side.
   * Boundary conditions are not applied here, but collected in System::boundary_node_states.
   */
  void evaluate_element(System& system, Core::Elements::Element& element,
      Core::Elements::LocationArray& la, Core::LinAlg::SerialDenseMatrix& element_matrix,
      Core::LinAlg::SerialDenseVector& element_rhs, const double time_n, const double dt);
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE

#endif
