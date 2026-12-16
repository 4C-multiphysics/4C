// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_BEAMINTERACTION_CONTACT_BEAM_TO_SOLID_VOLUME_MESHTYING_PAIR_2D_3D_GPTS_HPP
#define FOUR_C_BEAMINTERACTION_CONTACT_BEAM_TO_SOLID_VOLUME_MESHTYING_PAIR_2D_3D_GPTS_HPP


#include "4C_config.hpp"

#include "4C_beaminteraction_contact_beam_to_solid_volume_meshtying_pair_2d-3d_full_base.hpp"

FOUR_C_NAMESPACE_OPEN


namespace BeamInteraction
{
  /**
   * \brief Class for full 2D-3D beam-to-solid volume mesh tying based on a Simo-Reissner beam
   * element.
   * @param beam Type from GeometryPair::ElementDiscretization... representing the beam.
   * @param solid Type from GeometryPair::ElementDiscretization... representing the solid.
   */
  template <typename Beam, typename Solid>
  class BeamToSolidVolumeMeshtyingPair2D3DGPTS
      : public BeamToSolidVolumeMeshtyingPair2D3DFullBase<Beam, Solid>
  {
    // Declare the actual evaluation function as a friend.
    template <template <typename, typename> class Pair, typename B, typename S>
    friend void evaluate_surface_coupled_potential(const Pair<B, S>*,
        const std::shared_ptr<const Core::FE::Discretization>&,
        const std::shared_ptr<Core::LinAlg::FEVector<double>>&,
        const std::shared_ptr<Core::LinAlg::SparseMatrix>&,
        const std::shared_ptr<const Core::LinAlg::Vector<double>>&);

   public:
    /**
     * \brief Standard Constructor
     */
    BeamToSolidVolumeMeshtyingPair2D3DGPTS() = default;

    /*!
     *\brief things that need to be done in a separate loop before the actual evaluation loop
     *      over all contact pairs
     */
    void pre_evaluate() override;

    /**
     * \brief Evaluate the pair and directly assemble it into the global force vector and stiffness
     * matrix (derived).
     *
     * Rotational coupling contributions will be added in this method.
     */
    void evaluate_and_assemble(const std::shared_ptr<const Core::FE::Discretization>& discret,
        const std::shared_ptr<Core::LinAlg::FEVector<double>>& force_vector,
        const std::shared_ptr<Core::LinAlg::SparseMatrix>& stiffness_matrix,
        const std::shared_ptr<const Core::LinAlg::Vector<double>>& displacement_vector) override;
  };
}  // namespace BeamInteraction

FOUR_C_NAMESPACE_CLOSE

#endif
