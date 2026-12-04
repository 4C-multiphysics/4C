// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_STRUCTURE_NEW_DISCRETIZATION_RUNTIME_OUTPUT_PARAMS_HPP
#define FOUR_C_STRUCTURE_NEW_DISCRETIZATION_RUNTIME_OUTPUT_PARAMS_HPP


#include "4C_config.hpp"

#include "4C_structure_new_input.hpp"
#include "4C_utils_parameter_list.fwd.hpp"

FOUR_C_NAMESPACE_OPEN

namespace Discret
{
  namespace Elements
  {
    /** \brief Input data container for output at runtime for structure*/
    class StructureRuntimeOutputParams
    {
     public:
      /// constructor
      StructureRuntimeOutputParams();

      /// destructor
      virtual ~StructureRuntimeOutputParams() = default;

      /// initialize the class variables
      void init(const Teuchos::ParameterList& IO_vtk_structure_structure_paramslist);

      /// setup new class variables
      void setup();

      /// whether to write displacements
      [[nodiscard]] bool output_displacement_state() const
      {
        check_init_setup();
        return output_displacement_state_;
      }

      /// whether to write velocity
      [[nodiscard]] bool output_velocity_state() const
      {
        check_init_setup();
        return output_velocity_state_;
      }

      /// whether to write acceleration
      [[nodiscard]] bool output_acceleration_state() const
      {
        check_init_setup();
        return output_acceleration_state_;
      }

      /// whether to contact data
      [[nodiscard]] bool output_contact() const
      {
        check_init_setup();
        return output_contact_;
      }


      /// whether to write the owner of elements
      [[nodiscard]] bool output_element_owner() const
      {
        check_init_setup();
        return output_element_owner_;
      }

      /// whether to write the owner of nodes
      [[nodiscard]] bool output_node_owner() const
      {
        check_init_setup();
        return output_node_owner_;
      }

      /// whether to write material quantities
      [[nodiscard]] bool output_element_material_quantities() const
      {
        check_init_setup();
        return output_element_material_quantities_;
      }

      /// whether to write the GIDs of elements
      [[nodiscard]] bool output_element_gid() const
      {
        check_init_setup();
        return output_element_gid_;
      }

      /// whether to write the material IDs of elements
      [[nodiscard]] bool output_element_material_id() const
      {
        check_init_setup();
        return output_element_material_id_;
      }

      /// whether to write the ghosting information of elements
      [[nodiscard]] bool output_element_ghosting() const
      {
        check_init_setup();
        return output_element_ghosting_;
      }

      /// which optional solid output to write default: none
      [[nodiscard]] Solid::OptQuantityType output_optional_quantity() const
      {
        return output_optional_quantity_;
      }

      /// whether to write the GIDs of the nodes
      [[nodiscard]] bool output_node_gid() const
      {
        check_init_setup();
        return output_node_gid_;
      }

      /// whether to write stress and / or strain data
      [[nodiscard]] bool output_stress_strain() const
      {
        check_init_setup();
        return output_stress_strain_;
      }

      /// whether to additionally write stress and / or strain data weighted with the Gauss point
      /// volumes
      [[nodiscard]] bool output_stress_strain_gp_volume_weighted() const
      {
        check_init_setup();
        return output_stress_strain_gp_volume_weighted_;
      }

      /// Return output type of Gauss point data
      [[nodiscard]] Solid::GaussPointDataOutputType gauss_point_data_output() const
      {
        check_init_setup();
        return gauss_point_data_output_type_;
      }

     private:
      /// get the init indicator status
      [[nodiscard]] bool is_init() const { return isinit_; }

      /// get the setup indicator status
      [[nodiscard]] bool is_setup() const { return issetup_; }

      /// Check if init() and setup() have been called, yet.
      void check_init_setup() const;

      /// @name variables for internal use only
      /// @{
      ///
      bool isinit_;

      bool issetup_;
      /// @}

      /// @name variables controlling output
      /// @{

      /// whether to write displacement output
      bool output_displacement_state_;

      /// whether to write velocity output
      bool output_velocity_state_;

      /// whether to write acceleration output
      bool output_acceleration_state_;

      /// whether to write contact data
      bool output_contact_;

      /// whether to write the owner of elements
      bool output_element_owner_;

      /// whether to write the owner of nodes
      bool output_node_owner_;

      /// whether to write material quantities
      bool output_element_material_quantities_;

      /// whether to write the element GIDs
      bool output_element_gid_;

      /// whether to write the element material IDs
      bool output_element_material_id_;

      /// whether to write the element ghosting information
      bool output_element_ghosting_;

      /// whether to write an optional quantity
      Solid::OptQuantityType output_optional_quantity_ = Solid::optquantity_none;

      /// whether to write the node GIDs
      bool output_node_gid_;

      /// whether to write stress and / or strain data
      bool output_stress_strain_;

      /// whether to additionally write stress and / or strain data weighted with the Gauss point
      /// volumes
      bool output_stress_strain_gp_volume_weighted_;

      /// Output type of Gauss point data
      Solid::GaussPointDataOutputType gauss_point_data_output_type_;
      //@}
    };

  }  // namespace Elements
}  // namespace Discret

FOUR_C_NAMESPACE_CLOSE

#endif
