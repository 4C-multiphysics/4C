// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_BEAMINTERACTION_CONTACT_BEAM_TO_SOLID_VOLUME_MESHTYING_PAIR_2D_3D_CONTINUOUS_AUGMENTED_HPP
#define FOUR_C_BEAMINTERACTION_CONTACT_BEAM_TO_SOLID_VOLUME_MESHTYING_PAIR_2D_3D_CONTINUOUS_AUGMENTED_HPP

#include "4C_config.hpp"

#include "4C_beaminteraction_contact_beam_to_solid_volume_meshtying_pair_2d-3d_full.hpp"
#include "4C_beaminteraction_contact_beam_to_solid_volume_meshtying_pair_2d-3d_mortar.hpp"
#include "4C_fem_discretization.hpp"

FOUR_C_NAMESPACE_OPEN

namespace BeamInteraction
{
  /// Mortar multiplier coupling with a pointwise penalty on the beam surface.
  template <typename Beam, typename Solid, typename Mortar>
  class BeamToSolidVolumeMeshtyingPair2D3DContinuousAugmented final
      : public BeamToSolidVolumeMeshtyingPair2D3DFull<Beam, Solid>,
        public BeamToSolidVolumeMeshtyingPair2D3DMortar<Beam, Solid, Mortar>
  {
    using FullPair = BeamToSolidVolumeMeshtyingPair2D3DFull<Beam, Solid>;
    using MortarPair = BeamToSolidVolumeMeshtyingPair2D3DMortar<Beam, Solid, Mortar>;

   public:
    using FullPair::evaluate_and_assemble;
    using MortarPair::evaluate_and_assemble;

    void pre_evaluate() override { MortarPair::pre_evaluate(); }

    void reset_rotation_state(const Core::FE::Discretization& discret,
        const std::shared_ptr<const Core::LinAlg::Vector<double>>& displacement) override
    {
      // Each parent stores the triads used by its own assembly method.
      MortarPair::reset_rotation_state(discret, displacement);
      FullPair::reset_rotation_state(discret, displacement);
    }

   protected:
    void get_triad_at_xi_double(
        double xi, Core::LinAlg::Matrix<3, 3, double>& triad, bool reference) const override
    {
      MortarPair::get_triad_at_xi_double(xi, triad, reference);
    }
  };

  /**
   * \brief Factory for the augmented cross section pair
   */
  std::unique_ptr<BeamContactPair> create_beam_to_solid_volume_pair_augmented_cross_section(
      const Core::FE::CellType shape,
      const BeamToSolid::BeamToSolidMortarShapefunctions mortar_shape_function,
      const int n_fourier_modes);
}  // namespace BeamInteraction

FOUR_C_NAMESPACE_CLOSE

#endif
