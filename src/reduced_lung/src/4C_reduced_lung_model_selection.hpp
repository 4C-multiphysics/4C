// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_MODEL_SELECTION_HPP
#define FOUR_C_REDUCED_LUNG_MODEL_SELECTION_HPP

#include "4C_config.hpp"

#include "4C_utils_exceptions.hpp"

#include <magic_enum/magic_enum.hpp>

#include <cstddef>
#include <optional>
#include <utility>
#include <variant>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  /**
   * @brief Create the alternative of the model variant @p Variant that the input selects with
   * @p type.
   *
   * Every alternative names the input value it implements in a static member `type`; every input
   * value needs exactly one alternative.
   */
  template <typename Variant, typename Enum>
  [[nodiscard]] Variant make_model(Enum type)
  {
    constexpr std::size_t n_alternatives = std::variant_size_v<Variant>;
    static_assert(n_alternatives == magic_enum::enum_count<Enum>(),
        "Every input value needs exactly one model alternative.");

    std::optional<Variant> model;
    [&]<std::size_t... i>(std::index_sequence<i...>)
    {
      ((std::variant_alternative_t<i, Variant>::type == type
               ? static_cast<void>(model.emplace(std::in_place_index<i>))
               : static_cast<void>(0)),
          ...);
    }(std::make_index_sequence<n_alternatives>{});

    FOUR_C_ASSERT_ALWAYS(
        model.has_value(), "No model implements the input value {}.", static_cast<int>(type));
    return std::move(*model);
  }
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE

#endif
