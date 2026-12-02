// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_FEM_GEOMETRY_CONVEX_HULL_HPP
#define FOUR_C_FEM_GEOMETRY_CONVEX_HULL_HPP

#include "4C_config.hpp"

#include <array>
#include <span>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace Core::Geo
{
  /**
   * @brief Compute the convex hull of a set of points in 2D.
   *
   * Points inside the hull or on one of its edges are not part of the hull.
   *
   * @param points coordinates of the points
   * @return indices of the points on the hull, consecutive along the hull (empty if the hull
   * degenerates to a line or a point)
   */
  std::vector<int> convex_hull_2d(std::span<const std::array<double, 2>> points);

  /**
   * @brief Computes the area of a planar polygon embedded in three-dimensional space.
   *
   * The polygon vertices must be ordered consecutively along the polygon boundary.
   * The closing edge from the last vertex to the first is added automatically. The
   * supplied normal must be a unit vector perpendicular to the polygon plane. Its
   * orientation does not affect the result because the absolute area is returned.
   *
   * Polygons with fewer than three vertices have zero area.
   *
   * @param points Polygon vertices in consecutive boundary order.
   * @param unit_normal Unit normal of the polygon plane.
   * @return The non-negative polygon area.
   */
  double polygon_area(
      std::span<const std::array<double, 3>> points, const std::array<double, 3>& unit_normal);

  /**
   * @brief Computes the area-weighted center of a planar convex polygon in three-dimensional space.
   *
   * The polygon is decomposed into triangles using the arithmetic mean of its vertices as a
   * reference point. The polygon vertices must be ordered consecutively along its boundary.
   *
   * @param points Coordinates of the polygon vertices.
   * @param unit_normal Unit normal of the polygon plane.
   * @return The coordinate of the polygon center.
   */
  std::array<double, 3> polygon_center(
      std::span<const std::array<double, 3>> points, const std::array<double, 3>& unit_normal);
}  // namespace Core::Geo

FOUR_C_NAMESPACE_CLOSE

#endif
