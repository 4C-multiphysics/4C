// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_BEAMINTERACTION_CONTACT_BEAM_TO_SOLID_VOLUME_MESHTYING_PAIR_2D_3D_FULL_BASE_HPP
#define FOUR_C_BEAMINTERACTION_CONTACT_BEAM_TO_SOLID_VOLUME_MESHTYING_PAIR_2D_3D_FULL_BASE_HPP


#include "4C_config.hpp"

#include "4C_beaminteraction_contact_beam_to_solid_volume_meshtying_pair_2d-3d_base.hpp"

FOUR_C_NAMESPACE_OPEN


namespace BeamInteraction
{
  /**
   * \brief Base class for full 2D-3D beam-to-solid volume mesh tying based on a Simo-Reissner beam
   * element.
   * @tparam beam Type from GeometryPair::ElementDiscretization... representing the beam.
   * @tparam solid Type from GeometryPair::ElementDiscretization... representing the solid.
   */
  template <typename Beam, typename Solid>
  class BeamToSolidVolumeMeshtyingPair2D3DFullBase
      : public BeamToSolidVolumeMeshtyingPair2D3DBase<double, Beam, Solid>
  {
   public:
    /**
     * \brief Standard Constructor
     */
    BeamToSolidVolumeMeshtyingPair2D3DFullBase() = default;

    /**
     * \brief Update state of rotational DoFs of both elements
     */
    void reset_rotation_state(const Core::FE::Discretization& discret,
        const std::shared_ptr<const Core::LinAlg::Vector<double>>& ia_discolnp) override;

   protected:
    /**
     * \brief Get the triad of the beam at the parameter coordinate xi (derived)
     */
    void get_triad_at_xi_double(const double xi, Core::LinAlg::Matrix<3, 3, double>& triad,
        const bool reference) const override;

    /**
     * \brief Convert a plain input vector to a FAD vector that can be used in this pair.
     */
    static void set_q_fad(const auto& q_original, auto& q_fad, unsigned int n_dependent_variables,
        unsigned int fad_offset = 0)
    {
      using scalar_type = std::remove_cvref_t<decltype(q_fad(0))>;
      for (unsigned int i_dof = 0; i_dof < q_original.num_rows(); i_dof++)
        q_fad(i_dof) = Core::FADUtils::HigherOrderFadValue<scalar_type>::apply(
            n_dependent_variables, fad_offset + i_dof, q_original(i_dof));
    }

   protected:
    //! Reference triad interpolation in the beam element
    LargeRotations::TriadInterpolationLocalRotationVectors<3, double>
        triad_interpolation_scheme_ref_;

    //! Current triad interpolation in the beam element
    LargeRotations::TriadInterpolationLocalRotationVectors<3, double> triad_interpolation_scheme_;
  };
}  // namespace BeamInteraction

FOUR_C_NAMESPACE_CLOSE

#endif
