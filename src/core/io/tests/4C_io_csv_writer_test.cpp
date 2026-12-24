// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include <gmock/gmock.h>

#include "4C_io_csv_writer.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_utils_exceptions.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace
{
  using namespace FourC;

  std::string read_file(const std::string& path)
  {
    std::ifstream file(path);
    std::stringstream content;
    content << file.rdbuf();
    return content.str();
  }

  std::filesystem::path test_dir()
  {
    const std::filesystem::path dir = std::filesystem::path(FOUR_C_IO_TEST_TMP_DIR) / "csv_writer";
    std::filesystem::create_directories(dir);
    return dir;
  }

  TEST(CsvWriterTest, HeaderAndMixedRows)
  {
    const std::string path = (test_dir() / "mixed.csv").string();

    Core::IO::CsvWriter writer(MPI_COMM_WORLD, path,
        {
            {.name = "count", .type = Core::IO::CsvValueType::integer},
            {.name = "energy", .type = Core::IO::CsvValueType::scientific, .precision = 6},
            {.name = "force",
                .num_components = 3,
                .type = Core::IO::CsvValueType::real,
                .precision = 4},
        });

    writer.write_row({{"count", std::vector<std::int64_t>{42}},
        {"energy", std::vector<double>{1.5e-3}}, {"force", std::vector<double>{1.0, 2.5, -3.0}}});

    writer.write_row({{"count", std::vector<std::int64_t>{5000000000}},
        {"energy", std::vector<double>{2.0}}, {"force", std::vector<double>{0.0, 0.0, 0.0}}});

    const std::string content = read_file(path);
    EXPECT_EQ(content,
        "count,energy,force:0,force:1,force:2\n"
        "42,1.500000e-03,1,2.5,-3\n"
        "5000000000,2.000000e+00,0,0,0\n");
  }

  TEST(CsvWriterTest, IntegerDoesNotUseDecimalNotation)
  {
    const std::string path = (test_dir() / "integer.csv").string();

    Core::IO::CsvWriter writer(
        MPI_COMM_WORLD, path, {{.name = "id", .type = Core::IO::CsvValueType::integer}});
    writer.write_row({{"id", std::vector<std::int64_t>{7}}});

    EXPECT_EQ(read_file(path), "id\n7\n");
  }

  TEST(CsvWriterTest, CreateTruncatesExistingFile)
  {
    const std::string path = (test_dir() / "truncate.csv").string();
    {
      std::ofstream old(path);
      old << "old content\n";
    }

    Core::IO::CsvWriter writer(MPI_COMM_WORLD, path, {{.name = "x"}});
    writer.write_row({{"x", std::vector<double>{1.0}}});

    EXPECT_EQ(read_file(path), "x\n1\n");
  }

  TEST(CsvWriterTest, AppendKeepsExistingContent)
  {
    const std::string path = (test_dir() / "append.csv").string();
    {
      Core::IO::CsvWriter writer(MPI_COMM_WORLD, path, {{.name = "x"}});
      writer.write_row({{"x", std::vector<double>{1.0}}});
    }
    {
      Core::IO::CsvWriter writer(
          MPI_COMM_WORLD, path, {{.name = "x"}}, Core::IO::CsvFileMode::append);
      writer.write_row({{"x", std::vector<double>{2.0}}});
    }

    EXPECT_EQ(read_file(path), "x\n1\n2\n");
  }

#ifdef FOUR_C_ENABLE_ASSERTIONS
  TEST(CsvWriterTest, RejectsInvalidRows)
  {
    const std::string path = (test_dir() / "invalid_rows.csv").string();
    Core::IO::CsvWriter writer(MPI_COMM_WORLD, path,
        {
            {.name = "a", .type = Core::IO::CsvValueType::integer},
            {.name = "b", .num_components = 2},
        });

    // wrong value type
    EXPECT_THROW(
        writer.write_row({{"a", std::vector<double>{1.0}}, {"b", std::vector<double>{1.0, 2.0}}}),
        Core::Exception);
    // wrong number of components
    EXPECT_THROW(
        writer.write_row({{"a", std::vector<std::int64_t>{1}}, {"b", std::vector<double>{1.0}}}),
        Core::Exception);
    // missing column
    EXPECT_THROW(writer.write_row({{"a", std::vector<std::int64_t>{1}}}), Core::Exception);
    // unknown column
    EXPECT_THROW(writer.write_row({{"a", std::vector<std::int64_t>{1}},
                     {"b", std::vector<double>{1.0, 2.0}}, {"c", std::vector<double>{1.0}}}),
        Core::Exception);
  }

  TEST(CsvWriterTest, RejectsInvalidSchema)
  {
    const std::string path = (test_dir() / "invalid_schema.csv").string();

    EXPECT_THROW(Core::IO::CsvWriter(MPI_COMM_WORLD, path, {}), Core::Exception);
    EXPECT_THROW(Core::IO::CsvWriter(MPI_COMM_WORLD, path, {{.name = "a,b"}}), Core::Exception);
    EXPECT_THROW(
        Core::IO::CsvWriter(MPI_COMM_WORLD, path, {{.name = "a"}, {.name = "a"}}), Core::Exception);
    EXPECT_THROW(Core::IO::CsvWriter(MPI_COMM_WORLD, path, {{.name = "a", .num_components = 0}}),
        Core::Exception);
  }

#endif

  TEST(CsvWriterTest, SortColumnsByNameKeepsLeadingColumns)
  {
    std::vector<Core::IO::CsvColumn> columns = {
        {.name = "step"},
        {.name = "time"},
        {.name = "zeta"},
        {.name = "alpha"},
        {.name = "mid"},
    };

    Core::IO::sort_csv_columns_by_name(columns, 2);

    ASSERT_EQ(columns.size(), 5u);
    EXPECT_EQ(columns[0].name, "step");
    EXPECT_EQ(columns[1].name, "time");
    EXPECT_EQ(columns[2].name, "alpha");
    EXPECT_EQ(columns[3].name, "mid");
    EXPECT_EQ(columns[4].name, "zeta");
  }

  TEST(CsvRestartTest, MissingRestartFileCreatesNewFileWithHeader)
  {
    const std::string restart = (test_dir() / "restart_missing_in.csv").string();
    const std::string output = (test_dir() / "restart_missing_out.csv").string();
    std::filesystem::remove(restart);

    Core::IO::CsvWriter writer =
        Core::IO::create_csv_writer_from_restart(MPI_COMM_WORLD, restart, output, "step",
            {{.name = "step", .type = Core::IO::CsvValueType::integer}, {.name = "value"}}, 5);

    EXPECT_EQ(read_file(output), "step,value\n");
  }

  TEST(CsvRestartTest, RestartCopiesRowsUpToStepAndAppends)
  {
    const std::string restart = (test_dir() / "restart_rows_in.csv").string();
    const std::string output = (test_dir() / "restart_rows_out.csv").string();
    {
      std::ofstream file(restart);
      file << "step,value\n0,1.0\n1,2.0\n2,3.0\n3,4.0\n";
    }

    Core::IO::CsvWriter writer =
        Core::IO::create_csv_writer_from_restart(MPI_COMM_WORLD, restart, output, "step",
            {{.name = "step", .type = Core::IO::CsvValueType::integer}, {.name = "value"}}, 2);
    writer.write_row({{"step", std::vector<std::int64_t>{3}}, {"value", std::vector<double>{5.0}}});

    EXPECT_EQ(read_file(output), "step,value\n0,1.0\n1,2.0\n2,3.0\n3,5\n");
  }

  TEST(CsvRestartTest, EmptyRestartFileThrows)
  {
    const std::string restart = (test_dir() / "restart_empty_in.csv").string();
    const std::string output = (test_dir() / "restart_empty_out.csv").string();
    {
      std::ofstream file(restart);
    }

    EXPECT_THROW(Core::IO::create_csv_writer_from_restart(
                     MPI_COMM_WORLD, restart, output, "step", {{.name = "step"}}, 1),
        Core::Exception);
  }

  TEST(CsvRestartTest, HeaderMismatchThrows)
  {
    const std::string restart = (test_dir() / "restart_header_in.csv").string();
    const std::string output = (test_dir() / "restart_header_out.csv").string();
    {
      std::ofstream file(restart);
      file << "step,old_name\n0,1\n";
    }

    EXPECT_THROW(Core::IO::create_csv_writer_from_restart(MPI_COMM_WORLD, restart, output, "step",
                     {{.name = "step"}, {.name = "new_name"}}, 1),
        Core::Exception);
  }

#ifdef FOUR_C_ENABLE_ASSERTIONS
  TEST(CsvWriterTest, RejectsCollisionOfExpandedColumnNames)
  {
    const std::string path = (test_dir() / "collision.csv").string();

    EXPECT_THROW(Core::IO::CsvWriter(MPI_COMM_WORLD, path,
                     {{.name = "force", .num_components = 2}, {.name = "force:0"}}),
        Core::Exception);
  }
#endif

  TEST(CsvRecordTest, ParsesFieldsByName)
  {
    const std::vector<std::string> header = {"step", "time", "value"};
    const Core::IO::CsvRecord record(header, {"12", "0.5", "-1.25e-2"});

    EXPECT_EQ(record.get("step"), "12");
    EXPECT_EQ(record.get_integer("step"), 12);
    EXPECT_DOUBLE_EQ(record.get_real("value"), -1.25e-2);
    EXPECT_THROW((void)record.get("missing"), Core::Exception);
    EXPECT_THROW((void)record.get_integer("time"), Core::Exception);
  }

  TEST(CsvCopyTest, CopyRowsUpToRestartStep)
  {
    const std::filesystem::path dir = test_dir();
    const std::string source = (dir / "restart_source.csv").string();
    const std::string target = (dir / "restart_target.csv").string();

    {
      std::ofstream file(source);
      file << "step,time,energy\n"
           << "0,0.0,1.0\n"
           << "1,0.1,2.0\n"
           << "2,0.2,3.0\n"
           << "3,0.3,4.0\n";
    }

    Core::IO::copy_csv_rows_up_to(MPI_COMM_WORLD, source, target, "step", 2);

    EXPECT_EQ(read_file(target),
        "step,time,energy\n"
        "0,0.0,1.0\n"
        "1,0.1,2.0\n"
        "2,0.2,3.0\n");
  }

  TEST(CsvCopyTest, CopyRowsWithCustomFilter)
  {
    const std::filesystem::path dir = test_dir();
    const std::string source = (dir / "filter_source.csv").string();
    const std::string target = (dir / "filter_target.csv").string();

    {
      std::ofstream file(source);
      file << "name,value\n"
           << "a,1\n"
           << "b,2\n"
           << "c,3\n";
    }

    Core::IO::copy_csv_rows(MPI_COMM_WORLD, source, target,
        [](const Core::IO::CsvRecord& record) { return record.get_real("value") != 2.0; });

    EXPECT_EQ(read_file(target), "name,value\na,1\nc,3\n");
  }

  TEST(CsvCopyTest, RejectsNonIntegerKey)
  {
    const std::filesystem::path dir = test_dir();
    const std::string source = (dir / "bad_key_source.csv").string();
    const std::string target = (dir / "bad_key_target.csv").string();

    {
      std::ofstream file(source);
      file << "step,value\n"
           << "0.5,1\n";
    }

    EXPECT_THROW(
        Core::IO::copy_csv_rows_up_to(MPI_COMM_WORLD, source, target, "step", 1), Core::Exception);
  }
}  // namespace
