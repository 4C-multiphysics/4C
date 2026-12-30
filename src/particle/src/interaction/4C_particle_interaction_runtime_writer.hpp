// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_PARTICLE_INTERACTION_RUNTIME_WRITER_HPP
#define FOUR_C_PARTICLE_INTERACTION_RUNTIME_WRITER_HPP

/*---------------------------------------------------------------------------*
 | headers                                                                   |
 *---------------------------------------------------------------------------*/
#include "4C_config.hpp"

#include "4C_io_csv_writer.hpp"
#include "4C_io_visualization_manager.hpp"
#include "4C_utils_exceptions.hpp"
#include "4C_utils_parameter_list.fwd.hpp"

#include <map>
#include <memory>
#include <unordered_map>

FOUR_C_NAMESPACE_OPEN

/*---------------------------------------------------------------------------*
 | forward declarations                                                      |
 *---------------------------------------------------------------------------*/
namespace Core::IO
{
  class DiscretizationReader;
}  // namespace Core::IO

/*---------------------------------------------------------------------------*
 | class declarations                                                        |
 *---------------------------------------------------------------------------*/
namespace Particle
{
  class InteractionWriter final
  {
   public:
    //! constructor
    explicit InteractionWriter(MPI_Comm comm, const Teuchos::ParameterList& params);

    //! read restart of interaction writer
    void read_restart(const std::shared_ptr<Core::IO::DiscretizationReader> reader);

    //! register specific runtime output writer
    void register_specific_runtime_output_writer(const std::string& fieldname);

    //! register specific runtime csv writer with the given data columns. The columns "step" and
    //! "time" are added automatically in front of @p data_columns.
    void register_specific_runtime_csv_writer(
        const std::string& fieldname, std::vector<Core::IO::CsvColumn> data_columns);

    //! stage the values of the next row of the csv writer @p fieldname. They are written by
    //! write_particle_interaction_runtime_output().
    void set_specific_runtime_csv_values(
        const std::string& fieldname, std::map<std::string, Core::IO::CsvValues> values);

    //! set current write result flag
    void set_current_write_result_flag(bool writeresultsthisstep)
    {
      writeresultsthisstep_ = writeresultsthisstep;
    };

    //! get current write result flag
    inline bool get_current_write_result_flag() const { return writeresultsthisstep_; }

    //! get specific runtime output writer
    inline Core::IO::VisualizationManager* get_specific_runtime_output_writer(
        const std::string& fieldname)
    {
#ifdef FOUR_C_ENABLE_ASSERTIONS
      if (not runtime_visualization_managers_.contains(fieldname))
        FOUR_C_THROW("no runtime output writer for field '{}' stored!", fieldname);
#endif

      return runtime_visualization_managers_[fieldname].get();
    }

    // write particle interaction runtime output
    void write_particle_interaction_runtime_output(const int step, const double time) const;

   private:
    //! communication
    MPI_Comm comm_;

    //! setup time of runtime output writer
    double setuptime_;

    //! result control flag
    bool writeresultsthisstep_;

    //! holds all visualization output writer objects
    std::unordered_map<std::string, std::shared_ptr<Core::IO::VisualizationManager>>
        runtime_visualization_managers_;

    //! holds all csv writer objects
    std::unordered_map<std::string, std::shared_ptr<Core::IO::CsvWriter>> runtime_csvwriters_;

    //! staged values of the next row, key: field name
    std::unordered_map<std::string, std::map<std::string, Core::IO::CsvValues>> runtime_csv_values_;
  };

}  // namespace Particle

/*---------------------------------------------------------------------------*/
FOUR_C_NAMESPACE_CLOSE

#endif
