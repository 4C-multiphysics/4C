// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_output.hpp"

#include "4C_io_discretization_visualization_writer_mesh.hpp"
#include "4C_reduced_lung_airways.hpp"
#include "4C_reduced_lung_terminal_unit.hpp"

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  void collect_runtime_output_data(
      Core::IO::DiscretizationVisualizationWriterMesh& visualization_writer,
      const Airways::AirwayContainer& airways,
      const TerminalUnits::TerminalUnitContainer& terminal_units,
      const Core::LinAlg::Vector<double>& locally_relevant_dofs,
      const Core::LinAlg::Map& element_row_map, ReducedLungParameters::OutputVerbosity verbosity)
  {
    // The output names are part of the output format.
    Core::LinAlg::Vector<double> pressure_in(element_row_map, true);
    Core::LinAlg::Vector<double> pressure_out(element_row_map, true);
    Core::LinAlg::Vector<double> flow_in(element_row_map, true);
    Core::LinAlg::Vector<double> flow_out(element_row_map, true);
    for (auto* vector : {&pressure_in, &pressure_out, &flow_in, &flow_out})
    {
      vector->put_scalar(std::numeric_limits<double>::quiet_NaN());
    }

    const auto dofs = locally_relevant_dofs.local_values_as_span();
    const auto add_element = [&](int local_element_id, const LocalElementDofs& element_dofs)
    {
      pressure_in.replace_local_value(local_element_id, dofs[element_dofs.p_in]);
      pressure_out.replace_local_value(local_element_id, dofs[element_dofs.p_out]);
      flow_in.replace_local_value(local_element_id, dofs[element_dofs.q_in]);
      if (element_dofs.q_out >= 0)
      {
        flow_out.replace_local_value(local_element_id, dofs[element_dofs.q_out]);
      }
    };
    for (const auto& model : airways.models)
    {
      for (size_t i = 0; i < model.data.number_of_elements(); i++)
      {
        add_element(model.data.local_element_id[i], Airways::local_element_dofs(model, i));
      }
    }
    for (const auto& model : terminal_units.models)
    {
      for (size_t i = 0; i < model.data.number_of_elements(); i++)
      {
        add_element(model.data.local_element_id[i], TerminalUnits::local_element_dofs(model, i));
      }
    }
    visualization_writer.append_result_data_vector_with_context(
        pressure_in, Core::IO::OutputEntity::element, {"p_1"});
    visualization_writer.append_result_data_vector_with_context(
        pressure_out, Core::IO::OutputEntity::element, {"p_2"});
    visualization_writer.append_result_data_vector_with_context(
        flow_in, Core::IO::OutputEntity::element, {"q_in"});
    visualization_writer.append_result_data_vector_with_context(
        flow_out, Core::IO::OutputEntity::element, {"q_out"});

    if (verbosity > ReducedLungParameters::OutputVerbosity::minimal)
    {
      RuntimeOutputCollector collector(element_row_map);

      for (const auto& model : airways.models)
      {
        Airways::append_output(model, collector, verbosity);
      }

      for (const auto& model : terminal_units.models)
      {
        TerminalUnits::append_output(model, collector, verbosity);
      }

      for (const auto& [name, vector] : collector.vectors)
      {
        visualization_writer.append_result_data_vector_with_context(
            vector, Core::IO::OutputEntity::element, {name});
      }
    }
  }
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE
