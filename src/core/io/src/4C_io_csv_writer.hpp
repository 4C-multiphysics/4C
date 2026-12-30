// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_IO_CSV_WRITER_HPP
#define FOUR_C_IO_CSV_WRITER_HPP

/*-----------------------------------------------------------------------------------------------*/
/* headers */

#include "4C_config.hpp"

#include <mpi.h>

#include <cstdint>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace Core::IO
{
  class OutputControl;

  /*!
   * \brief Formatting of a single CSV column.
   */
  enum class CsvValueType : std::uint8_t
  {
    //! Floating point value written with general notation and the given precision.
    real,
    //! Floating point value written in scientific notation with the given precision.
    scientific,
    //! Integer value written without any formatting. The precision is ignored.
    integer
  };

  /*!
   * \brief Description of one logical column of a CSV file.
   *
   * A column with `num_components > 1` is expanded into `num_components` physical columns in the
   * header named `<name>:<component index>`.
   */
  struct CsvColumn
  {
    std::string name;
    unsigned int num_components = 1;
    CsvValueType type = CsvValueType::real;
    int precision = 16;
  };

  /*!
   * \brief Sort the columns starting at index @p first_sorted_index by name. Columns in front of it
   * keep their position.
   *
   * The writer itself keeps the order it is given. This helper is for callers that want a
   * name-based layout, e.g. to keep the column order of files written by earlier versions.
   */
  void sort_csv_columns_by_name(std::vector<CsvColumn>& columns, std::size_t first_sorted_index);

  /*!
   * \brief Values of one logical column of a row.
   *
   * `real` and `scientific` columns require the `double` alternative, `integer` columns require
   * the `std::int64_t` alternative. Any other combination is an error.
   */
  using CsvValues = std::variant<std::vector<double>, std::vector<std::int64_t>>;

  /*!
   * \brief Determines how a CsvWriter opens its output file.
   */
  enum class CsvFileMode : std::uint8_t
  {
    //! Truncate the file and write the header.
    create,
    //! Append to an existing file whose header has already been written, e.g. by
    //! copy_csv_rows().
    append
  };

  /*!
   * \brief Writes a CSV file with a schema defined by the caller.
   *
   * The writer is independent of any particular quantities (no implicit step or time columns).
   * Only the root process of @p comm touches the file, so the caller never needs to branch on the
   * rank. All other processes may call the same methods, which then do nothing.
   *
   * Each row must provide a value for every column. Values are checked against the column
   * definition and an error is thrown on mismatch.
   *
   * \note Column names must be unique and must not contain commas or line breaks.
   */
  class CsvWriter
  {
   public:
    /*!
     * \brief Create a writer for the file @p filepath with the given @p columns.
     *
     * \param[in] comm MPI communicator. Only its root process writes the file.
     * \param[in] filepath Path of the output file.
     * \param[in] columns Schema of the file. Column order defines the output order.
     * \param[in] mode Whether to create the file (and write the header) or append to it.
     */
    CsvWriter(MPI_Comm comm, std::string filepath, std::vector<CsvColumn> columns,
        CsvFileMode mode = CsvFileMode::create);

    /*!
     * \brief Write one row. @p values must contain exactly one entry per column, keyed by the
     * column name.
     */
    void write_row(const std::map<std::string, CsvValues>& values);

    //! Schema of the file.
    [[nodiscard]] const std::vector<CsvColumn>& columns() const { return columns_; }

    //! Path of the output file.
    [[nodiscard]] const std::string& filepath() const { return filepath_; }

   private:
    //! True on the process that writes the file.
    bool is_writer_;

    std::string filepath_;

    std::vector<CsvColumn> columns_;

    //! Output stream. Only opened on the writing process.
    std::ofstream file_;
  };

  /*!
   * \brief A single parsed row of a CSV file, provided to row filters.
   */
  class CsvRecord
  {
   public:
    CsvRecord(const std::vector<std::string>& header, std::vector<std::string> fields);

    //! Raw text of the field in column @p column. Throws if the column does not exist.
    [[nodiscard]] std::string_view get(std::string_view column) const;

    //! Field in column @p column parsed as integer. Throws if it is not a valid integer.
    [[nodiscard]] std::int64_t get_integer(std::string_view column) const;

    //! Field in column @p column parsed as floating point number. Throws if it is not valid.
    [[nodiscard]] double get_real(std::string_view column) const;

   private:
    const std::vector<std::string>& header_;

    std::vector<std::string> fields_;
  };

  /*!
   * \brief Predicate deciding whether a row is copied.
   */
  using CsvRowFilter = std::function<bool(const CsvRecord&)>;

  /*!
   * \brief Create a CsvWriter for the file `<output prefix>-<name>.csv`.
   *
   * Without a restart, the file is created and the header is written. In case of a restart, see
   * create_csv_writer_from_restart() with `<restart prefix>-<name>.csv` as restart file.
   *
   * This function is collective on @p comm and must be called on all of its processes.
   */
  CsvWriter create_csv_writer(MPI_Comm comm, const OutputControl& output_control,
      const std::string& name, const std::string& key_column, std::vector<CsvColumn> columns);

  /*!
   * \brief Create a CsvWriter for a restart from the file @p restart_file. The writer writes to
   * @p output_file.
   *
   * The rows of @p restart_file with an integer @p key_column less than or equal to
   * @p restart_step are copied to @p output_file, and the returned writer appends to it.
   *
   * If @p restart_file does not exist, a message is printed and a new file with a header is
   * created instead. An empty restart file or a restart file whose header does not match
   * @p columns is an error.
   *
   * This function is collective on @p comm and must be called on all of its processes.
   */
  CsvWriter create_csv_writer_from_restart(MPI_Comm comm, const std::string& restart_file,
      const std::string& output_file, const std::string& key_column, std::vector<CsvColumn> columns,
      std::int64_t restart_step);

  /*!
   * \brief Copy the header and all rows of CSV file @p source for which @p keep_row returns true
   * into the file @p target. The target file is overwritten.
   *
   * Only the root process of @p comm reads and writes files. All processes synchronize at the end,
   * so the target file can be used by all processes afterward.
   */
  void copy_csv_rows(MPI_Comm comm, const std::string& source, const std::string& target,
      const CsvRowFilter& keep_row);

  /*!
   * \brief Copy rows of @p source to @p target whose integer value in column @p key_column is
   * less than or equal to @p restart_value. Used to restart a simulation from a given step.
   *
   * \see copy_csv_rows()
   */
  void copy_csv_rows_up_to(MPI_Comm comm, const std::string& source, const std::string& target,
      const std::string& key_column, std::int64_t restart_value);
}  // namespace Core::IO

FOUR_C_NAMESPACE_CLOSE

#endif
