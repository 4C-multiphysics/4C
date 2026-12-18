// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_beaminteraction_contact_beam_to_solid_volume_meshtying_pair_2d-3d_gpts.hpp"

#include "4C_beaminteraction_calc_utils.hpp"
#include "4C_beaminteraction_contact_beam_to_solid_utils.hpp"
#include "4C_beaminteraction_contact_beam_to_solid_volume_meshtying_pair_2d-3d_gpts_potential.hpp"
#include "4C_linalg_fevector.hpp"

FOUR_C_NAMESPACE_OPEN


/**
 *
 */
template <typename Beam, typename Solid>
void BeamInteraction::BeamToSolidVolumeMeshtyingPair2D3DGPTS<Beam, Solid>::pre_evaluate()
{
  // Call pre_evaluate on the geometry Pair.
  if (!this->meshtying_is_evaluated_)
  {
    this->cast_geometry_pair()->pre_evaluate(this->ele1posref_, this->ele2posref_,
        this->line_to_3D_segments_, &this->triad_interpolation_scheme_ref_);
  }
}

/**
 *
 */
template <typename Beam, typename Solid>
void BeamInteraction::BeamToSolidVolumeMeshtyingPair2D3DGPTS<Beam, Solid>::evaluate_and_assemble(
    const std::shared_ptr<const Core::FE::Discretization>& discret,
    const std::shared_ptr<Core::LinAlg::FEVector<double>>& force_vector,
    const std::shared_ptr<Core::LinAlg::SparseMatrix>& stiffness_matrix,
    const std::shared_ptr<const Core::LinAlg::Vector<double>>& displacement_vector)
{
  // Call Evaluate on the geometry Pair. Only do this once for mesh tying.
  if (!this->meshtying_is_evaluated_)
  {
    this->cast_geometry_pair()->evaluate(
        this->ele1posref_, this->ele2posref_, this->line_to_3D_segments_);
    this->meshtying_is_evaluated_ = true;
  }

  // Perform the actual evaluation and assembly.
  evaluate_surface_coupled_potential(
      this, discret, force_vector, stiffness_matrix, displacement_vector);
}

/**
 * Explicit template initialization of template class.
 */
namespace BeamInteraction
{
  using namespace GeometryPair;

  template class BeamToSolidVolumeMeshtyingPair2D3DGPTS<t_hermite, t_hex8>;
  template class BeamToSolidVolumeMeshtyingPair2D3DGPTS<t_hermite, t_hex20>;
  template class BeamToSolidVolumeMeshtyingPair2D3DGPTS<t_hermite, t_hex27>;
  template class BeamToSolidVolumeMeshtyingPair2D3DGPTS<t_hermite, t_tet4>;
  template class BeamToSolidVolumeMeshtyingPair2D3DGPTS<t_hermite, t_tet10>;
}  // namespace BeamInteraction

FOUR_C_NAMESPACE_CLOSE
