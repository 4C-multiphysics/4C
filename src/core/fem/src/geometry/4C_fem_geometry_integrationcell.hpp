// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_FEM_GEOMETRY_INTEGRATIONCELL_HPP
#define FOUR_C_FEM_GEOMETRY_INTEGRATIONCELL_HPP


#include "4C_config.hpp"

#include "4C_fem_general_element.hpp"
#include "4C_fem_general_utils_local_connectivity_matrices.hpp"

FOUR_C_NAMESPACE_OPEN

namespace Core::Geo
{
  /*!
   * \brief Describes the geometry of a cell used for specialized element integration.
   *
   * The cell type defines the reference geometry, and the physical coordinates
   * of the cell nodes determine its mapping into physical space. The cell also
   * records whether it belongs to the plus side of the integration domain.
   */
  class IntCell
  {
   public:
    explicit IntCell(
        const Core::FE::CellType& distype, const Core::LinAlg::SerialDenseMatrix& coords);
    explicit IntCell(const IntCell& old);

    virtual ~IntCell() = default;
    virtual IntCell& operator=(const IntCell& intcell);

    //! brief returns the shape of the integration cell
    Core::FE::CellType shape() const { return distype_; };

    //! returns an array with the coordinates of the integration cell in physical coordinates
    const Core::LinAlg::SerialDenseMatrix& cell_nodal_pos_xyz() const { return coords_xyz_domain_; }

    //! return boolean indicating plus domain
    bool get_domain_plus() const { return indomainplus_; }

   private:
    explicit IntCell();

   protected:
    //! shape
    Core::FE::CellType distype_;

    //! coordinates of the nodes of the integration cell in physical coordinates
    Core::LinAlg::SerialDenseMatrix coords_xyz_domain_;

    //! boolean indicating that cell belongs to "+"-part of the domain
    bool indomainplus_;

    /**
     * @brief Maps the reference-cell center to physical coordinates.
     *
     * @param distype Finite element cell type defining the reference-cell center and the
     * interpolation used for the mapping.
     * @param xyze Current physical coordinates of the element nodes.
     * @return Physical position of the reference-cell center.
     */
    Core::LinAlg::Matrix<3, 1> compute_physical_center_position(
        const Core::FE::CellType& distype, const Core::LinAlg::SerialDenseMatrix& xyze) const;
  };


  /*!
   * \brief An boundary integration cell is used for integrating at a discontinuity caused by XFEM
   * enrichments
   */
  class BoundaryIntCell : public IntCell
  {
   public:
    /** \brief Create a new boundary integration cell
     *
     * \param distype Shape of the integration cell.
     * \param surface_ele_gid Global id of the boundary element (cutter).
     * \param xfem_ele_domain_coordinates Coordinates in element parameter space xsi.
     * \param ele_boundary_coordinates Coordinates in boundary parameter space eta.
     * \param phys_domain_coordinates Coordinates of the integrationcell in physical domain.
     * \param indomainplus Domain part of the integration cell.
     */
    static BoundaryIntCell* create(const Core::FE::CellType& distype, const int& surface_ele_gid,
        const Core::LinAlg::SerialDenseMatrix& xfem_ele_domain_coordinates,
        const Core::LinAlg::SerialDenseMatrix* ele_boundary_coordinates,
        const Core::LinAlg::SerialDenseMatrix& phys_domain_coordinates, const bool& indomainplus);

    /** \brief Constructs a boundary integration cell.
     *
     * \param distype Shape of the integration cell.
     * \param surface_ele_gid Global ID of the boundary element (cutter).
     * \param xfem_ele_domain_coordinates Cell node coordinates in the XFEM element's parameter
     * space \f$\xi\f$.
     * \param ele_boundary_coordinates Cell node coordinates in the boundary element's parameter
     * space \f$\eta\f$.
     * \param phys_domain_coordinates Cell node coordinates in physical space.
     */
    explicit BoundaryIntCell(const Core::FE::CellType& distype, const int surface_ele_gid,
        const Core::LinAlg::SerialDenseMatrix& xfem_ele_domain_coordinates,
        const Core::LinAlg::SerialDenseMatrix& ele_boundary_coordinates,
        const Core::LinAlg::SerialDenseMatrix& phys_domain_coordinates);

    /** \brief Constructs a boundary integration cell for combustion problems.
     *
     * \param distype Shape of the integration cell.
     * \param surface_ele_gid Global ID of the boundary element (cutter).
     * \param xfem_ele_domain_coordinates Cell node coordinates in the XFEM element's parameter
     * space \f$\xi\f$.
     * \param ele_boundary_coordinates Cell node coordinates in the boundary element's parameter
     * space \f$\eta\f$.
     * \param phys_domain_coordinates Cell node coordinates in physical space.
     * \param indomainplus True if the cell belongs to the plus side of the domain.
     */
    explicit BoundaryIntCell(const Core::FE::CellType& distype, const int surface_ele_gid,
        const Core::LinAlg::SerialDenseMatrix& xfem_ele_domain_coordinates,
        const Core::LinAlg::SerialDenseMatrix& ele_boundary_coordinates,
        const Core::LinAlg::SerialDenseMatrix& phys_domain_coordinates, const bool indomainplus);

    BoundaryIntCell(const BoundaryIntCell& old);
    virtual BoundaryIntCell& operator=(const BoundaryIntCell& boundaryintcell);

    //! returns the coordinates of the integration cell in parent element coordinates xsi
    const Core::LinAlg::SerialDenseMatrix& cell_nodal_pos_xi_domain() const
    {
      return coords_xi_domain_;
    };

    //! returns the coordinates of the integration cell in boundary parent space eta
    const Core::LinAlg::SerialDenseMatrix& cell_nodal_pos_xi_boundary() const
    {
      return coords_xi_boundary_;
    };

    //! returns an array with the coordinates of the integration cell in physical coordinates
    const Core::LinAlg::Matrix<3, 1>& get_physical_center_position() const { return phys_center_; }

    //! return "parent" cutter element id (global id)
    int get_surface_ele_gid() const { return surface_ele_gid_; }

   protected:
    /** \brief Initializes the boundary integration cell for use by derived classes only.
     *
     * \param distype Shape of the integration cell.
     * \param phys_domain_coordinates Cell node coordinates in physical space.
     * \param surface_ele_gid Global ID of the boundary element (cutter).
     */
    BoundaryIntCell(Core::FE::CellType distype,
        const Core::LinAlg::SerialDenseMatrix& phys_domain_coordinates, const int& surface_ele_gid);

    //! the boundaryIntCell should know, to which cutterElement it belongs!?
    int surface_ele_gid_;

    //! coordinates of the nodes of the integration cell in parent element coordinates xsi
    Core::LinAlg::SerialDenseMatrix coords_xi_domain_;

    //! boundary coordinates of the nodes of the integration cell in boundary element coordinates
    //! eta
    Core::LinAlg::SerialDenseMatrix coords_xi_boundary_;

    //! get geometric center of the cell in physical coordinates
    Core::LinAlg::Matrix<3, 1> phys_center_;

   private:
    explicit BoundaryIntCell();
  };

}  // namespace Core::Geo

FOUR_C_NAMESPACE_CLOSE

#endif
