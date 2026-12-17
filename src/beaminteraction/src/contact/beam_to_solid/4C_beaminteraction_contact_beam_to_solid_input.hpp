// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_BEAMINTERACTION_CONTACT_BEAM_TO_SOLID_INPUT_HPP
#define FOUR_C_BEAMINTERACTION_CONTACT_BEAM_TO_SOLID_INPUT_HPP


#include "4C_config.hpp"

#include "4C_beaminteraction_conditions.hpp"
#include "4C_fem_condition.hpp"
#include "4C_io_input_spec.hpp"

#include <vector>


FOUR_C_NAMESPACE_OPEN


// Forward declaration.
namespace Core::Conditions
{
  class ConditionDefinition;
}

namespace BeamInteraction
{
  enum class BeamInteractionConditionTypes;
}



namespace BeamToSolid
{
  /**
   * \brief Get the condition strings for the beam-to-solid interactions.
   */
  void beam_to_solid_interaction_get_string(
      const BeamInteraction::BeamInteractionConditionTypes& interaction,
      std::array<std::string, 2>& condition_names);

  /**
   * \brief Constraint enforcement for beam to solid interactions.
   *
   * See Chapter 2.5 from the following thesis:
   *
   * I. Steinbrecher: Mixed-dimensional finite element formulations for beam-to-solid interaction,
   * PhD Thesis, 2023, https://athene-forschung.unibw.de/143755
   *
   */
  enum class BeamToSolidConstraintEnforcement
  {
    //! Default value.
    none,
    //! Penalty-regularization of the Lagrange multiplier system.
    penalty,
    //! Lagrange multiplier approach.
    lagrange
  };

  /**
   * \brief Lagrange formulation type for Lagrange multiplier constraint enforcement approach
   *
   *  See the following publication Chapter 11 for more information:
   *
   *  O. C. Zienkiewicz, R. L. Taylor and J. Z. Zhu: The finite element method: Its basis and
   * fundamentals, 7th edition, 2013, Butterworth-Heinemann
   *
   */
  enum class BeamToSolidLagrangeFormulation
  {
    //! Default value.
    none,
    //!  Lagrange multiplier preserving the saddlepoint nature of the system.
    saddlepoint,
    //!  Augmented system adding penalty-regularized contributions to the saddlepoint system.
    augmented,
    //!  Perturbed saddlepoint approach assembling a penalty-regularization into the zero block.
    regularized,
    //! Integrate the squared displacement gap on the beam surface.
    continuous_augmented
  };

  /**
   * \brief Contact discretization for beam to solid interactions.
   */
  enum class BeamToSolidContactDiscretization
  {
    //! Default value.
    none,
    //! Gauss point to segment approach.
    gauss_point_to_segment,
    //! Gauss point on cross section method (2d-3d coupling).
    gauss_point_cross_section,
    //! Mortar type coupling.
    mortar,
    //! Mortar type coupling on the beam surface
    mortar_cross_section
  };

  /**
   * \brief Volume triad construction for beam-to-solid volume rotational interactions.
   */
  enum class BeamToSolidRotationCoupling
  {
    //! Default value.
    none,
    //! 3D case with an in plane cross-section construction.
    //! This is the variant used in "Steinbrecher, I., Popp, A. and Meier, C.: Consistent
    //! coupling of positions and rotations for embedding 1D Cosserat beams into 3D solid
    //! volumes" and should be the default case if rotational coupling is activated.
    deformation_gradient_3d_general_in_cross_section_plane,
    //! Polar decomposition of the deformation gradient.
    polar_decomposition_2d,
    //! Deformed y basis vector.
    deformation_gradient_y_2d,
    //! Deformed z basis vector.
    deformation_gradient_z_2d,
    //! Average of first and second basis vector of Deformation gradient.
    deformation_gradient_average_2d,
    //! Fix the beam crosssection triad to the solid triad.
    fix_triad_2d,
    //! 3D case where the triad construction starts with the local e1 vector.
    deformation_gradient_3d_local_1,
    //! 3D case where the triad construction starts with the local e2 vector.
    deformation_gradient_3d_local_2,
    //! 3D case where the triad construction starts with the local e3 vector.
    deformation_gradient_3d_local_3,
    //! 3D case with a general construction.
    deformation_gradient_3d_general,
    //! 3D case with a construction based on the local e1 vector and minization of realitve
    //! angles.
    deformation_gradient_3d_base_1
  };

  /**
   * \brief Surface triad construction for beam-to-solid surface rotational interactions.
   */
  enum class BeamToSolidSurfaceRotationCoupling
  {
    //! Default value.
    none,
    //! Construction based on the surface material director obtained by intersection of the beam
    //! cross-section with the solid surface.
    //! This is the variant used in "Steinbrecher, I., Meier, C. and Popp, A.: A consistent
    //! mixed-dimensional coupling approach for 1D Cosserat beams and 2D solid surfaces " and
    //! should be the default case if surface rotational coupling is activated.
    surface_cross_section_director,
    //! Construction based on the surface deformation gradient and the averaged vector
    //! construction from the solid volume triads.
    averaged
  };

  /**
   * \brief Shape function for the mortar Lagrange-multiplicators
   */
  enum class BeamToSolidMortarShapefunctions
  {
    //! Default value.
    none,
    //! Linear.
    line2,
    //! Quadratic.
    line3,
    //! Cubic.
    line4,
    //! Dual shape functions for cubic Hermite interpolation
    dual_hermite,
  };

  /**
   * \brief How the coupling between a beam and a surface should be evaluated.
   */
  enum class BeamToSolidSurfaceCoupling
  {
    //! Default value.
    none,
    //! Couple the reference configurations of the beam and solid, but force the normal distance
    //! to 0. This will lead to angular momentum conservation, but initial strains.
    reference_configuration_forced_to_zero,
    //! Same as above, but evaluated with FAD types.
    reference_configuration_forced_to_zero_fad,
    //! Couple the displacements, if no mesh initialization is performed, this will lead to
    //! non-conserving angular momentum.
    displacement,
    //! Same as above, but evaluated with FAD types.
    displacement_fad,
    //! Consistent coupling defined via the normal vector. This requires derivatives of the
    //! averaged normals.
    consistent_fad
  };

  /**
   * \brief How the contact between a beam and a surface should be evaluated.
   */
  enum class BeamToSolidSurfaceContact
  {
    //! Default value.
    none,
    //! Manual variation of the gap function.
    gap_variation,
    //! Based on a penalty potential.
    potential
  };

  /**
   * \brief Type of penalty law to be used.
   */
  enum class BeamToSolidSurfaceContactPenaltyLaw
  {
    //! Default value.
    none,
    //! Linear penalty law for negative values of the gap function.
    linear,
    //! Linear penalty law for negative values of the gap function, with a quadratic
    //! regularization.
    linear_quadratic
  };

  /**
   * \brief Configuration in which the mortar contact is defined
   */
  enum class BeamToSolidSurfaceContactMortarDefinedIn
  {
    //! Default value.
    none,
    //! Lagrange multiplier field is defined in the reference configuration.
    reference_configuration,
    //! Lagrange multiplier field is defined in the current configuration.
    current_configuration
  };

  /**
  \brief Set the beam-to-solid parameters
  */
  std::vector<Core::IO::InputSpec> valid_parameters();

  /**
   * \brief Set beam beam-to-solid specific conditions.
   */
  void set_valid_conditions(std::vector<Core::Conditions::ConditionDefinition>& condlist);
}  // namespace BeamToSolid


FOUR_C_NAMESPACE_CLOSE

#endif
