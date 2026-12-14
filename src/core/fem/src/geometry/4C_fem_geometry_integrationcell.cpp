// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_fem_geometry_integrationcell.hpp"

#include "4C_fem_geometry_element_coordtrafo.hpp"
#include "4C_fem_geometry_element_volume.hpp"
#include "4C_io_gmsh.hpp"

FOUR_C_NAMESPACE_OPEN

Core::LinAlg::Matrix<3, 1> Core::Geo::IntCell::compute_physical_center_position(
    const Core::FE::CellType& distype, const Core::LinAlg::SerialDenseMatrix& xyze) const
{
  const Core::LinAlg::Matrix<3, 1> localcenterpos(Core::FE::get_local_center_position<3>(distype));
  static Core::LinAlg::Matrix<3, 1> pyhsicalcenterpos;
  Core::Geo::element_to_current_coordinates(distype, xyze, localcenterpos, pyhsicalcenterpos);
  return pyhsicalcenterpos;
}


////////////// Integration cell ////////////////////////////////////////

Core::Geo::IntCell::IntCell(
    const Core::FE::CellType& distype, const Core::LinAlg::SerialDenseMatrix& coords)
    : distype_(distype), coords_xyz_domain_(coords), indomainplus_(false)
{
}

Core::Geo::IntCell::IntCell(const IntCell& old)
    : distype_(old.distype_),
      coords_xyz_domain_(old.coords_xyz_domain_),
      indomainplus_(old.indomainplus_)
{
}

Core::Geo::IntCell& Core::Geo::IntCell::operator=(const IntCell& intcell)
{
  distype_ = intcell.distype_;
  coords_xyz_domain_ = intcell.coords_xyz_domain_;
  return *this;
}


////////////// Boundary integration cell ////////////////////////////////

Core::Geo::BoundaryIntCell::BoundaryIntCell(const Core::FE::CellType& distype,
    const int surface_ele_gid, const Core::LinAlg::SerialDenseMatrix& xfem_ele_domain_coordinates,
    const Core::LinAlg::SerialDenseMatrix& ele_boundary_coordinates,
    const Core::LinAlg::SerialDenseMatrix& phys_domain_coordinates)
    : IntCell(distype, phys_domain_coordinates),
      surface_ele_gid_(surface_ele_gid),
      coords_xi_domain_(xfem_ele_domain_coordinates),
      coords_xi_boundary_(ele_boundary_coordinates),
      phys_center_(compute_physical_center_position(distype, phys_domain_coordinates))
{
  indomainplus_ = true;
}

Core::Geo::BoundaryIntCell::BoundaryIntCell(const Core::FE::CellType& distype,
    const int surface_ele_gid, const Core::LinAlg::SerialDenseMatrix& xfem_ele_domain_coordinates,
    const Core::LinAlg::SerialDenseMatrix& ele_boundary_coordinates,
    const Core::LinAlg::SerialDenseMatrix& phys_domain_coordinates, const bool indomainplus)
    : IntCell(distype, phys_domain_coordinates),
      surface_ele_gid_(surface_ele_gid),
      coords_xi_domain_(xfem_ele_domain_coordinates),
      coords_xi_boundary_(ele_boundary_coordinates),
      phys_center_(compute_physical_center_position(distype, phys_domain_coordinates))
{
  indomainplus_ = indomainplus;
}

Core::Geo::BoundaryIntCell::BoundaryIntCell(const BoundaryIntCell& old)
    : IntCell(old),
      surface_ele_gid_(old.surface_ele_gid_),
      coords_xi_domain_(old.coords_xi_domain_),
      coords_xi_boundary_(old.coords_xi_boundary_)
{
  indomainplus_ = old.indomainplus_;
}

Core::Geo::BoundaryIntCell& Core::Geo::BoundaryIntCell::operator=(
    const Core::Geo::BoundaryIntCell& boundaryintcell)
{
  this->Core::Geo::IntCell::operator=(boundaryintcell);
  surface_ele_gid_ = boundaryintcell.surface_ele_gid_;
  coords_xi_domain_ = boundaryintcell.coords_xi_domain_;
  coords_xi_boundary_ = boundaryintcell.coords_xi_boundary_;
  coords_xyz_domain_ = boundaryintcell.coords_xyz_domain_;
  indomainplus_ = boundaryintcell.indomainplus_;
  return *this;
}

Core::Geo::BoundaryIntCell::BoundaryIntCell(Core::FE::CellType distype,
    const Core::LinAlg::SerialDenseMatrix& phys_domain_coordinates, const int& surface_ele_gid)
    : IntCell(distype, phys_domain_coordinates),
      surface_ele_gid_(surface_ele_gid),
      phys_center_(Core::LinAlg::Initialization::zero)
{
}

FOUR_C_NAMESPACE_CLOSE
