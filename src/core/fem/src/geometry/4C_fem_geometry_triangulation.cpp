// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_fem_geometry_triangulation.hpp"

#include "4C_fem_geometry_convex_hull.hpp"
#include "4C_fem_geometry_intersection_math.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <string>

#ifdef FOUR_C_WITH_QHULL
extern "C"
{
#include <libqhull_r/qhull_ra.h>
}
#endif

FOUR_C_NAMESPACE_OPEN

namespace Core::Geometry
{
  namespace
  {
#ifdef FOUR_C_WITH_QHULL
    /**
     * @brief RAII wrapper for a reentrant Qhull context.
     *
     * Initializes the Qhull state on construction and releases all memory owned
     * by Qhull on destruction. The wrapper therefore also cleans up correctly
     * when an exception is thrown during triangulation or result extraction.
     */
    class QhullContext
    {
     public:
      explicit QhullContext(FILE* error_file) { qh_zero(&context_, error_file); }

      ~QhullContext()
      {
        if (!active_) return;

        qh_freeqhull(&context_, !qh_ALL);

        int current_long_memory = 0;
        int total_long_memory = 0;
        qh_memfreeshort(&context_, &current_long_memory, &total_long_memory);

        if (current_long_memory != 0 || total_long_memory != 0)
        {
          std::fprintf(stderr, "Qhull did not free %d bytes of long memory (%d pieces).\n",
              total_long_memory, current_long_memory);
        }
      }

      QhullContext(const QhullContext&) = delete;
      QhullContext& operator=(const QhullContext&) = delete;

      qhT* get() { return &context_; }

     private:
      qhT context_{};
      bool active_ = true;
    };
#endif
  }  // namespace

  /*----------------------------------------------------------------------*
   *----------------------------------------------------------------------*/
  std::vector<Simplex<3>> delaunay_triangulation(std::span<const Point<3>> points)
  {
    constexpr int dim = 3;
    if (points.size() < dim + 1)
      FOUR_C_THROW(
          "A {}D Delaunay triangulation requires at least {} points, but only {} were provided.",
          dim, dim + 1, points.size());

    /*
     * Use normalized coordinates only for geometric predicates. Qhull
     * receives the original coordinates to preserve the behavior of the
     * former Cut implementation for numerically degenerate configurations.
     */
    const auto normalized_points = normalize_points<dim>(points);

    // The minimum full-dimensional point set forms one simplex.
    if (points.size() == dim + 1)
    {
      Simplex<dim> simplex{};
      std::iota(simplex.begin(), simplex.end(), 0);

      if (!canonicalize_simplex<dim>(simplex, normalized_points))
        FOUR_C_THROW("The provided {}D point set is not full-dimensional.", dim);

      return {simplex};
    }

#ifndef FOUR_C_WITH_QHULL
    FOUR_C_THROW("Delaunay triangulation requires a 4C build with Qhull.");
#else
    const int number_of_points = static_cast<int>(points.size());
    std::vector<coordT> coordinates(dim * points.size());

    for (std::size_t point_index = 0; point_index < points.size(); ++point_index)
      for (std::size_t d = 0; d < dim; ++d)
        coordinates[dim * point_index + d] = points[point_index][d];

    /*
     * First preserve the usual Cut topology. If this does not produce a
     * complete triangulation, use Qz to handle cocircular or cospherical
     * input. The coordinates are not joggled.
     */
    static constexpr std::array<std::string_view, 2> qhull_commands{
        "qhull d Qt QbB Qc Pp",
        "qhull d Qt QbB Qc Qz Pp",
    };

    for (const std::string_view command : qhull_commands)
    {
      QhullContext context(stderr);
      qhT* qh = context.get();
      std::string options(command);
      constexpr boolT qhull_owns_coordinates = false;

      const int exit_code = qh_new_qhull(qh, static_cast<int>(dim), number_of_points,
          coordinates.data(), qhull_owns_coordinates, options.data(), nullptr, stderr);

      if (exit_code != 0) continue;

      std::vector<Simplex<dim>> attempt_simplices;
      bool valid_attempt = true;
      facetT* facet = nullptr;

      FORALLfacets
      {
        // Delaunay cells correspond to lower facets of the lifted hull.
        if (facet->upperdelaunay || facet->vertices == nullptr) continue;

        if (qh_setsize(qh, facet->vertices) != static_cast<int>(dim + 1))
        {
          valid_attempt = false;
          break;
        }

        Simplex<dim> simplex{};
        std::size_t local_vertex = 0;
        vertexT* vertex = nullptr;

        for (void** vertex_pointer = &facet->vertices->e[0].p;
            (vertex = static_cast<vertexT*>(*vertex_pointer++));)
        {
          const int point_id = qh_pointid(qh, vertex->point);
          /*
           * Qz adds a point at infinity. It should occur only in upper
           * Delaunay facets, which were discarded above.
           */
          if (point_id < 0 || point_id >= number_of_points)
          {
            valid_attempt = false;
            break;
          }

          simplex[local_vertex++] = point_id;
        }

        if (!valid_attempt) break;

        /*
         * Canonicalize full-dimensional simplices. Degenerate simplices
         * remain sorted but have no orientation.
         *
         * They are intentionally retained because Cut may require their
         * connectivity. Cut::TetMesh::fix_broken_tets() later excludes
         * them from volume integration.
         */
        canonicalize_simplex<dim>(simplex, normalized_points);
        attempt_simplices.push_back(simplex);
      }

      if (!valid_attempt || attempt_simplices.empty()) continue;

      /*
       * Detect duplicates using a copy. Preserve Qhull's original facet
       * order in the returned triangulation because legacy Cut processing
       * can be sensitive to tetrahedron ordering in degenerate cases.
       */
      auto sorted_simplices = attempt_simplices;
      std::ranges::sort(sorted_simplices);

      if (std::ranges::adjacent_find(sorted_simplices) != sorted_simplices.end()) continue;

      std::vector<bool> point_is_used(points.size(), false);

      for (const auto& simplex : attempt_simplices)
        for (const int point_index : simplex) point_is_used[point_index] = true;

      if (!std::ranges::all_of(point_is_used, [](const bool used) { return used; })) continue;

      return attempt_simplices;
    }

    FOUR_C_THROW(
        "Qhull failed to compute a complete {}D Delaunay triangulation "
        "using the standard and point-at-infinity configurations.",
        dim);
#endif
  }  // namespace


  /*----------------------------------------------------------------------*
   *----------------------------------------------------------------------*/
  std::vector<Triangle> center_triangulation(std::span<std::array<double, 3>> points,
      const std::array<double, 3>& normal,
      const std::vector<std::vector<Core::Gen::Pairedvector<int, double>>>& vertex_linearizations,
      const std::vector<Core::Gen::Pairedvector<int, double>>& center_linearization)
  {
    FOUR_C_ASSERT_ALWAYS(points.size() >= 3, "A polygon must contain at least three vertices.");

    // For a consistently ordered convex polygon, all non-collinear vertices turn in the same
    // direction with respect to the polygon normal. Both clockwise and counter-clockwise winding
    // are accepted.
#ifdef FOUR_C_ENABLE_ASSERTIONS
    Core::LinAlg::Matrix<3, 1> normal_vector;
    for (std::size_t dim = 0; dim < 3; ++dim) normal_vector(dim) = normal[dim];

    int winding_sign = 0;

    for (std::size_t vertex = 0; vertex < points.size(); ++vertex)
    {
      const auto& previous = points[(vertex + points.size() - 1) % points.size()];
      const auto& current = points[vertex];
      const auto& next = points[(vertex + 1) % points.size()];

      Core::LinAlg::Matrix<3, 1> first_edge;
      Core::LinAlg::Matrix<3, 1> second_edge;

      for (std::size_t dim = 0; dim < 3; ++dim)
      {
        first_edge(dim) = current[dim] - previous[dim];
        second_edge(dim) = next[dim] - current[dim];
      }

      Core::LinAlg::Matrix<3, 1> cross_product;
      cross_product.cross_product(first_edge, second_edge);

      const double signed_turn = cross_product.dot(normal_vector);
      const double tolerance =
          Geo::TOL12 * first_edge.norm2() * second_edge.norm2() * normal_vector.norm2();

      if (std::abs(signed_turn) <= tolerance) continue;

      const int current_sign = signed_turn > 0.0 ? 1 : -1;

      FOUR_C_ASSERT(winding_sign == 0 || current_sign == winding_sign,
          "Polygon vertices have inconsistent winding.");

      winding_sign = current_sign;
    }
#endif

    FOUR_C_ASSERT_ALWAYS(points.size() == vertex_linearizations.size(),
        "Expected one linearization per polygon vertex.");

    std::vector<Triangle> triangles;

    if (points.size() == 3)
    {
      Triangle triangle;
      for (std::size_t vertex = 0; vertex < 3; ++vertex)
      {
        for (std::size_t dim = 0; dim < 3; dim++)
          triangle.coordinates(dim, vertex) = points[vertex][dim];

        triangle.vertex_linearizations[vertex] = vertex_linearizations[vertex];
      }

      triangles.emplace_back(std::move(triangle));
      return triangles;
    }

    FOUR_C_ASSERT_ALWAYS(center_linearization.size() == 3,
        "Expected one center linearization per spatial coordinate.");

    const auto center_coordinates = Core::Geo::polygon_center(points, normal);

    triangles.reserve(points.size());
    for (std::size_t vertex = 0; vertex < points.size(); ++vertex)
    {
      const std::size_t next_vertex = (vertex + 1) % points.size();

      Triangle triangle;
      for (std::size_t dim = 0; dim < 3; dim++)
      {
        triangle.coordinates(dim, 0) = center_coordinates[dim];
        triangle.coordinates(dim, 1) = points[vertex][dim];
        triangle.coordinates(dim, 2) = points[next_vertex][dim];
      }

      triangle.vertex_linearizations = {
          center_linearization, vertex_linearizations[vertex], vertex_linearizations[next_vertex]};
      triangles.emplace_back(std::move(triangle));
    }

    return triangles;
  }
}  // namespace Core::Geometry

FOUR_C_NAMESPACE_CLOSE