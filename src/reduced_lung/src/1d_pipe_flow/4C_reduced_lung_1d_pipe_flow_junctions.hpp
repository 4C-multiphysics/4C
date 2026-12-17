// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_JUNCTIONS_HPP
#define FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_JUNCTIONS_HPP

#include "4C_config.hpp"

#include "4C_linalg_serialdensematrix.hpp"
#include "4C_linalg_serialdensevector.hpp"
#include "4C_linalg_vector.hpp"

#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  /**
   * Nodes of a junction with their owner and the global dof ids of A and u.
   */
  struct JunctionInfo
  {
    std::vector<int> node_ids;
    std::vector<int> node_owners;
    std::vector<int> dof_ids_A;
    std::vector<int> dof_ids_u;
  };

  /**
   * ID, owner, global dof ids of A and u, coordinates of a node
   */
  struct NodeInfo
  {
    int id;
    int owner;
    int dof_id_A;
    int dof_id_u;
    double x, y, z;
  };

  /**
   * Calculate residual vector for Newton-Raphson iterations.
   * @param f residual vector to be computed
   * @param x solution vector
   * Further information needed for the computation of characteristics are the number of connected
   * nodes at a junction @param N_connected_nodes and the geometry or material properties at the
   * respective nodes.
   * The first N rows in f refer to characteristic speed information, N+1 to mass conservation, and
   * the remaining to pressure conservation.
   */
  void compute_residual(Core::LinAlg::SerialDenseVector& f, const int N_connected_nodes,
      const Core::LinAlg::SerialDenseVector& x, const std::vector<double>& junction_normal,
      const std::vector<double>& junction_ref_area_A0,
      const std::vector<double>& junction_characteristic_out,
      const std::vector<double>& junction_beta, const double density_rho);

  /**
   * Jacobian computation for Newton-Raphson iterations.
   * The Jacobian is defined as follows: J = (par f)/(par x), with residual f and @param x the
   * solution vector.
   * The first N (@param N_connected_nodes) rows in f refer to characteristic speed information, N+1
   * to mass conservation, and the remaining to pressure conservation.
   */
  void compute_jacobian(Core::LinAlg::SerialDenseMatrix& jacobian, const int N_connected_nodes,
      const Core::LinAlg::SerialDenseVector& x, const std::vector<double>& junction_normal,
      const std::vector<double>& junction_beta, const double density_rho);

  /**
   * Compute the values for A_np and u_np for all nodes at the junctions.
   * Information of all nodes being part of the junction need to be stored locally
   * (vectors_junction) so that conditions A and u can be computed for all nodes on the process they
   * belong to.
   * @param all_junctions contains the information of nodes of all junctions on the rank
   * @param dof_update is the vector where the conditions for the primary variables are stored so
   * that they can be applied to the rhs vector
   */
  void get_conditions_at_junctions(const double density_rho,
      const Core::LinAlg::Vector<double>& characteristics_for_junction,
      Core::LinAlg::Vector<double>& solution_for_junction,
      const Core::LinAlg::Vector<double>& normals_for_junction,
      const Core::LinAlg::Vector<double>& area0_for_junction,
      const Core::LinAlg::Vector<double>& beta_for_junction,
      const std::vector<JunctionInfo>& all_junctions, Core::LinAlg::Vector<double>& dof_update);

  /**
   * Compute the contribution of the junctions to the rhs vector with +=(F_h - F).
   */
  void update_rhs_with_junction_properties(const double density_rho,
      Core::LinAlg::Vector<double>& rhs_junction,
      const Core::LinAlg::Vector<double>& solution_update_junction,
      const Core::LinAlg::Vector<double>& beta, const Core::LinAlg::Vector<double>& reference_area,
      const Core::LinAlg::Vector<double>& normals, const Core::LinAlg::Vector<double>& solution,
      const std::vector<JunctionInfo>& all_junctions);
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE

#endif
