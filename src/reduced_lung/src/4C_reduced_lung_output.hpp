// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_OUTPUT_HPP
#define FOUR_C_REDUCED_LUNG_OUTPUT_HPP

#include "4C_config.hpp"

#include "4C_linalg_map.hpp"
#include "4C_linalg_vector.hpp"
#include "4C_reduced_lung_input.hpp"

#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <utility>

FOUR_C_NAMESPACE_OPEN

namespace Core::IO
{
  class DiscretizationVisualizationWriterMesh;
}

namespace ReducedLung
{
  namespace Airways
  {
    struct AirwayContainer;
  }
  namespace TerminalUnits
  {
    struct TerminalUnitContainer;
  }

  /**
   * @brief Collector for runtime output data vectors.
   *
   * Manages creation and storage of output vectors for different verbosity levels.
   */
  struct RuntimeOutputCollector
  {
    const Core::LinAlg::Map& element_row_map;
    std::map<std::string, Core::LinAlg::Vector<double>> vectors;

    explicit RuntimeOutputCollector(const Core::LinAlg::Map& map) : element_row_map(map) {}

    Core::LinAlg::Vector<double>& get_or_create_vector(const std::string& name)
    {
      auto it = vectors.find(name);
      if (it == vectors.end())
      {
        auto res = vectors.emplace(std::piecewise_construct, std::forward_as_tuple(name),
            std::forward_as_tuple(element_row_map, true));
        res.first->second.put_scalar(std::numeric_limits<double>::quiet_NaN());
        return res.first->second;
      }
      return it->second;
    }
  };

  /**
   * @brief Add the pressures and flows at the inlet and outlet of every element, and with higher
   * @p verbosity the quantities of the models, to the output of @p visualization_writer.
   */
  void collect_runtime_output_data(
      Core::IO::DiscretizationVisualizationWriterMesh& visualization_writer,
      const Airways::AirwayContainer& airways,
      const TerminalUnits::TerminalUnitContainer& terminal_units,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs,
      const Core::LinAlg::Map& element_row_map, ReducedLungParameters::OutputVerbosity verbosity);

}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE

#endif
