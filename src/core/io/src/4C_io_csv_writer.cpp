// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_io_csv_writer.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_io_control.hpp"
#include "4C_utils_exceptions.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <ranges>
#include <set>
#include <sstream>
#include <utility>

FOUR_C_NAMESPACE_OPEN

/*-----------------------------------------------------------------------------------------------*/
namespace Core::IO
{
  namespace
  {
    //! Check that @p name can be used as a column name.
    void check_column_name(const std::string& name)
    {
      FOUR_C_ASSERT(!name.empty(), "CSV column name must not be empty");
      FOUR_C_ASSERT(name.find_first_of(",\r\n") == std::string::npos,
          "CSV column name '{}' must not contain commas or line breaks", name);
    }

    //! Names of the physical columns, i.e. vector columns are expanded to `<name>:<index>`.
    std::vector<std::string> physical_column_names(const std::vector<CsvColumn>& columns)
    {
      std::vector<std::string> names;
      for (const auto& column : columns)
      {
        if (column.num_components == 1)
        {
          names.push_back(column.name);
          continue;
        }

        for (unsigned int i = 0; i < column.num_components; ++i)
          names.push_back(column.name + ":" + std::to_string(i));
      }
      return names;
    }

    //! Build the header line from the schema.
    std::string make_header(const std::vector<CsvColumn>& columns)
    {
      std::string header;
      bool first = true;
      for (const auto& name : physical_column_names(columns))
      {
        if (!first) header += ',';
        first = false;
        header += name;
      }
      return header;
    }

    //! Append the components of one column to @p line, separated by commas. The separator between
    //! columns is written by the caller.
    void append_column(std::ostringstream& line, const CsvColumn& column, const CsvValues& values)
    {
      switch (column.type)
      {
        case CsvValueType::real:
        case CsvValueType::scientific:
        {
          FOUR_C_ASSERT(std::holds_alternative<std::vector<double>>(values),
              "CSV column '{}' expects floating point values", column.name);
          // std::get throws even if assertions are disabled, so no invalid access can happen
          const auto& doubles = std::get<std::vector<double>>(values);
          FOUR_C_ASSERT_ALWAYS(doubles.size() == column.num_components,
              "CSV column '{}' expects {} components, got {}", column.name, column.num_components,
              doubles.size());

          line << std::setprecision(column.precision);
          if (column.type == CsvValueType::scientific)
            line << std::scientific;
          else
            line << std::defaultfloat;

          for (std::size_t i = 0; i < doubles.size(); ++i) line << (i > 0 ? "," : "") << doubles[i];
          break;
        }
        case CsvValueType::integer:
        {
          FOUR_C_ASSERT(std::holds_alternative<std::vector<std::int64_t>>(values),
              "CSV column '{}' expects integer values", column.name);
          // std::get throws even if assertions are disabled, so no invalid access can happen
          const auto& integers = std::get<std::vector<std::int64_t>>(values);
          FOUR_C_ASSERT_ALWAYS(integers.size() == column.num_components,
              "CSV column '{}' expects {} components, got {}", column.name, column.num_components,
              integers.size());

          for (std::size_t i = 0; i < integers.size(); ++i)
            line << (i > 0 ? "," : "") << integers[i];
          break;
        }
      }
    }

    //! Parse the complete string @p text as a number of type @p T.
    template <typename T>
    T parse_number(std::string_view text, std::string_view column)
    {
      T value{};
      const char* begin = text.data();
      const char* end = text.data() + text.size();
      const auto [ptr, ec] = std::from_chars(begin, end, value);

      FOUR_C_ASSERT_ALWAYS(ec == std::errc() && ptr == end,
          "CSV column '{}': '{}' is not a valid number", column, text);

      return value;
    }

    //! Split @p line at commas.
    std::vector<std::string> split_fields(const std::string& line)
    {
      std::vector<std::string> fields;
      std::string::size_type start = 0;
      while (true)
      {
        const auto pos = line.find(',', start);
        if (pos == std::string::npos)
        {
          fields.push_back(line.substr(start));
          break;
        }
        fields.push_back(line.substr(start, pos - start));
        start = pos + 1;
      }
      return fields;
    }

    //! Read all lines of the file @p path. Throws if the file cannot be opened.
    std::vector<std::string> read_lines(const std::string& path)
    {
      std::ifstream file(path);
      FOUR_C_ASSERT_ALWAYS(file.is_open(), "CSV file '{}' could not be opened for reading", path);

      std::vector<std::string> lines;
      std::string line;
      while (std::getline(file, line))
      {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
      }
      return lines;
    }
    //! Run @p action on the root process. An exception thrown there is rethrown on all processes,
    //! so that no process is left waiting in a collective call.
    void run_on_root(MPI_Comm comm, const std::function<void()>& action)
    {
      int success = 1;
      std::string error;

      if (Core::Communication::my_mpi_rank(comm) == 0)
      {
        try
        {
          action();
        }
        catch (const std::exception& e)
        {
          success = 0;
          error = e.what();
        }
      }

      Core::Communication::broadcast(success, 0, comm);
      if (success == 0) Core::Communication::broadcast(error, 0, comm);
      FOUR_C_ASSERT_ALWAYS(success != 0, "{}", error);
      Core::Communication::barrier(comm);
    }
  }  // namespace

  void sort_csv_columns_by_name(
      std::vector<CsvColumn>& columns, const std::size_t first_sorted_index)
  {
    FOUR_C_ASSERT(first_sorted_index <= columns.size(),
        "cannot sort CSV columns starting at index {}", first_sorted_index);

    std::sort(columns.begin() + static_cast<std::ptrdiff_t>(first_sorted_index), columns.end(),
        [](const CsvColumn& a, const CsvColumn& b) { return a.name < b.name; });
  }

  CsvWriter::CsvWriter(
      MPI_Comm comm, std::string filepath, std::vector<CsvColumn> columns, CsvFileMode mode)
      : is_writer_(Core::Communication::my_mpi_rank(comm) == 0),
        filepath_(std::move(filepath)),
        columns_(std::move(columns))
  {
    FOUR_C_ASSERT(!columns_.empty(), "CSV writer '{}' needs at least one column", filepath_);

    for (const auto& column : columns_)
    {
      check_column_name(column.name);
      FOUR_C_ASSERT(column.num_components > 0, "CSV column '{}' must have at least one component",
          column.name);
    }

    // uniqueness is checked for the physical names, so that e.g. a vector column `force` and a
    // scalar column `force:0` are detected as a collision
    std::set<std::string> physical_names;
    for (const auto& name : physical_column_names(columns_))
    {
      [[maybe_unused]] const bool unique = physical_names.insert(name).second;
      FOUR_C_ASSERT(unique, "CSV column '{}' is defined more than once", name);
    }

    if (!is_writer_) return;

    if (mode == CsvFileMode::create)
    {
      file_.open(filepath_, std::ios_base::out | std::ios_base::trunc);
      FOUR_C_ASSERT_ALWAYS(file_.is_open(), "CSV file '{}' could not be created", filepath_);
      file_ << make_header(columns_) << "\n";
    }
    else
    {
      file_.open(filepath_, std::ios_base::out | std::ios_base::app);
      FOUR_C_ASSERT_ALWAYS(
          file_.is_open(), "CSV file '{}' could not be opened for appending", filepath_);
    }
    file_.flush();
  }

  void CsvWriter::write_row(const std::map<std::string, CsvValues>& values)
  {
    // check the row against the schema on all processes, so that errors are not only visible on
    // the writing process
    for (const auto& name : values | std::views::keys)
    {
      [[maybe_unused]] const bool known =
          std::ranges::any_of(columns_, [&name](const auto& c) { return c.name == name; });
      FOUR_C_ASSERT(known, "CSV file '{}': unknown column '{}'", filepath_, name);
    }

    for ([[maybe_unused]] const auto& column : columns_)
    {
      FOUR_C_ASSERT(values.contains(column.name), "CSV file '{}': no values given for column '{}'",
          filepath_, column.name);
    }

    if (!is_writer_) return;

    std::ostringstream line;
    bool first = true;
    for (const auto& column : columns_)
    {
      if (!first) line << ",";
      first = false;
      append_column(line, column, values.at(column.name));
    }

    file_ << line.str() << "\n";
    file_.flush();
  }

  CsvRecord::CsvRecord(const std::vector<std::string>& header, std::vector<std::string> fields)
      : header_(header), fields_(std::move(fields))
  {
  }

  std::string_view CsvRecord::get(std::string_view column) const
  {
    const auto it = std::ranges::find(header_, column);
    FOUR_C_ASSERT_ALWAYS(it != header_.end(), "CSV column '{}' does not exist", column);

    const auto index = static_cast<std::size_t>(std::distance(header_.begin(), it));
    FOUR_C_ASSERT_ALWAYS(index < fields_.size(), "CSV row has fewer fields than the header");
    return fields_[index];
  }

  std::int64_t CsvRecord::get_integer(std::string_view column) const
  {
    return parse_number<std::int64_t>(get(column), column);
  }

  double CsvRecord::get_real(std::string_view column) const
  {
    return parse_number<double>(get(column), column);
  }

  CsvWriter create_csv_writer(const MPI_Comm comm, const OutputControl& output_control,
      const std::string& name, const std::string& key_column, std::vector<CsvColumn> columns)
  {
    const std::string suffix = "-" + name + ".csv";
    const std::string outputfile = output_control.file_name() + suffix;

    const int restart_step = output_control.restart_step();
    if (restart_step == 0) return {comm, outputfile, std::move(columns), CsvFileMode::create};

    return create_csv_writer_from_restart(comm, output_control.restart_name() + suffix, outputfile,
        key_column, std::move(columns), restart_step);
  }

  CsvWriter create_csv_writer_from_restart(MPI_Comm comm, const std::string& restart_file,
      const std::string& output_file, const std::string& key_column, std::vector<CsvColumn> columns,
      const std::int64_t restart_step)
  {
    // only the root process checks the file system, the result is broadcast so that all processes
    // take the same branch
    int exists = 0;
    if (Core::Communication::my_mpi_rank(comm) == 0)
    {
      exists = std::filesystem::exists(restart_file) ? 1 : 0;
      if (exists == 0)
      {
        std::cout << "CSV restart file '" << restart_file << "' not found, creating new file '"
                  << output_file << "'" << '\n';
      }
    }
    Core::Communication::broadcast(exists, 0, comm);

    if (exists == 0) return {comm, output_file, std::move(columns), CsvFileMode::create};

    // a restart file without any content cannot come from a regular run, since the header is
    // written as soon as the file is created
    const std::string expected_header = make_header(columns);
    run_on_root(comm,
        [&restart_file, &expected_header]()
        {
          const std::vector<std::string> lines = read_lines(restart_file);
          FOUR_C_ASSERT_ALWAYS(!lines.empty(), "CSV restart file '{}' is empty", restart_file);
          FOUR_C_ASSERT_ALWAYS(lines.front() == expected_header,
              "CSV restart file '{}' has the header '{}', but the schema requires '{}'",
              restart_file, lines.front(), expected_header);
        });

    copy_csv_rows_up_to(comm, restart_file, output_file, key_column, restart_step);
    return {comm, output_file, std::move(columns), CsvFileMode::append};
  }

  void copy_csv_rows(MPI_Comm comm, const std::string& source, const std::string& target,
      const CsvRowFilter& keep_row)
  {
    FOUR_C_ASSERT(source != target, "CSV source and target must be different files");

    run_on_root(comm,
        [&]()
        {
          const std::vector<std::string> lines = read_lines(source);
          FOUR_C_ASSERT_ALWAYS(!lines.empty(), "CSV file '{}' is empty", source);

          const std::vector<std::string> header = split_fields(lines.front());

          std::ofstream file(target, std::ios_base::out | std::ios_base::trunc);
          FOUR_C_ASSERT_ALWAYS(file.is_open(), "CSV file '{}' could not be created", target);

          file << lines.front() << "\n";

          for (std::size_t i = 1; i < lines.size(); ++i)
          {
            if (lines[i].empty()) continue;

            const CsvRecord record(header, split_fields(lines[i]));
            if (keep_row(record)) file << lines[i] << "\n";
          }
        });
  }

  void copy_csv_rows_up_to(MPI_Comm comm, const std::string& source, const std::string& target,
      const std::string& key_column, const std::int64_t restart_value)
  {
    copy_csv_rows(comm, source, target, [&key_column, restart_value](const CsvRecord& record)
        { return record.get_integer(key_column) <= restart_value; });
  }
}  // namespace Core::IO

FOUR_C_NAMESPACE_CLOSE
