#pragma once

#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace pde::app {

inline double parse_finite_double(std::string_view text, std::string_view option) {
    std::size_t parsed = 0U;
    double value = 0.0;
    try {
        value = std::stod(std::string{text}, &parsed);
    } catch (const std::exception&) {
        throw std::invalid_argument("valeur numérique invalide après " + std::string{option});
    }
    if (parsed != text.size() || !std::isfinite(value)) {
        throw std::invalid_argument("valeur numérique invalide après " + std::string{option});
    }
    return value;
}

template <std::unsigned_integral Integer>
Integer parse_unsigned_integer(std::string_view text, std::string_view option) {
    if (text.empty() || text.front() == '-') {
        throw std::invalid_argument("entier invalide après " + std::string{option});
    }
    std::uint64_t value = 0U;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value, 10);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
        value > static_cast<std::uint64_t>(std::numeric_limits<Integer>::max())) {
        throw std::invalid_argument("entier invalide après " + std::string{option});
    }
    return static_cast<Integer>(value);
}

}  // namespace pde::app
