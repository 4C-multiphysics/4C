// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_particle_interaction_runtime_writer.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_global_data.hpp"
#include "4C_io.hpp"
#include "4C_io_control.hpp"
#include "4C_io_csv_writer.hpp"
#include "4C_io_visualization_manager.hpp"
#include "4C_particle_input.hpp"

FOUR_C_NAMESPACE_OPEN

/*---------------------------------------------------------------------------*
 | definitions                                                               |
 *---------------------------------------------------------------------------*/
Particle::InteractionWriter::InteractionWriter(MPI_Comm comm, const Teuchos::ParameterList& params)
    : comm_(comm), setuptime_(0.0), writeresultsthisstep_(true)
{
  // empty constructor
}

void Particle::InteractionWriter::read_restart(
    const std::shared_ptr<Core::IO::DiscretizationReader> reader)
{
  // get restart time
  setuptime_ = reader->read_double("time");
}

void Particle::InteractionWriter::register_specific_runtime_output_writer(
    const std::string& fieldname)
{
  // safety check
  if (runtime_visualization_managers_.contains(fieldname))
    FOUR_C_THROW("a runtime output writer for field '{}' is already stored!", fieldname);

  // construct and init the output writer object
  std::shared_ptr<Core::IO::VisualizationManager> runtime_visualization_manager =
      std::make_shared<Core::IO::VisualizationManager>(
          Core::IO::visualization_parameters_factory(
              Global::Problem::instance()->io_params().sublist("RUNTIME VTK OUTPUT"),
              *Global::Problem::instance()->output_control_file(), setuptime_),
          comm_, fieldname);

  // set the output writer object
  runtime_visualization_managers_[fieldname] = runtime_visualization_manager;
}

void Particle::InteractionWriter::register_specific_runtime_csv_writer(
    const std::string& fieldname, std::vector<Core::IO::CsvColumn> data_columns)
{
  // safety check
  if (runtime_csvwriters_.contains(fieldname))
    FOUR_C_THROW("a runtime csv writer for field '{}' is already stored!", fieldname);

  std::vector<Core::IO::CsvColumn> columns = {
      {.name = "step", .type = Core::IO::CsvValueType::integer},
      {.name = "time", .precision = 6},
  };
  columns.insert(columns.end(), data_columns.begin(), data_columns.end());
  Core::IO::sort_csv_columns_by_name(columns, 2);

  // set the csv writer object
  runtime_csvwriters_[fieldname] = std::make_shared<Core::IO::CsvWriter>(
      Core::IO::create_csv_writer(comm_, *Global::Problem::instance()->output_control_file(),
          fieldname, "step", std::move(columns)));
}

void Particle::InteractionWriter::set_specific_runtime_csv_values(
    const std::string& fieldname, std::map<std::string, Core::IO::CsvValues> values)
{
  if (!runtime_csvwriters_.contains(fieldname))
    FOUR_C_THROW("no runtime csv writer for field '{}' stored!", fieldname);

  runtime_csv_values_[fieldname] = std::move(values);
}

void Particle::InteractionWriter::write_particle_interaction_runtime_output(
    const int step, const double time) const
{
  // iterate over output writer objects
  for (auto& writerIt : runtime_visualization_managers_)
  {
    std::shared_ptr<Core::IO::VisualizationManager> runtime_visualization_manager = writerIt.second;

    // data to be written preset in particle interaction evaluation

    // finalize everything and write all required files to filesystem
    runtime_visualization_manager->write_to_disk(time, step);
  }

  // iterate over csv writer objects
  for (auto& writerIt : runtime_csvwriters_)
  {
    const auto values_it = runtime_csv_values_.find(writerIt.first);
    if (values_it == runtime_csv_values_.end()) continue;

    // data preset in particle interaction evaluation, step and time are added here
    std::map<std::string, Core::IO::CsvValues> row = values_it->second;
    row["step"] = std::vector<std::int64_t>{step};
    row["time"] = std::vector<double>{time};

    // write line to file
    writerIt.second->write_row(row);
  }
}

FOUR_C_NAMESPACE_CLOSE
