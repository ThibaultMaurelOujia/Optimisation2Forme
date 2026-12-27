#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace pde {

// Stockage SoA contigu : toutes les valeurs d'une composante se suivent.
template <std::size_t ComponentCount>
class Field {
   public:
    Field() = default;
    explicit Field(std::size_t entity_count, double initial_value = 0.0)
        : entity_count_(entity_count), values_(ComponentCount * entity_count, initial_value) {}

    [[nodiscard]] std::size_t size() const noexcept { return entity_count_; }
    [[nodiscard]] static constexpr std::size_t component_count() noexcept { return ComponentCount; }

    [[nodiscard]] double& operator()(std::size_t component, std::size_t entity) {
        return values_[component * entity_count_ + entity];
    }

    [[nodiscard]] double operator()(std::size_t component, std::size_t entity) const {
        return values_[component * entity_count_ + entity];
    }

    [[nodiscard]] std::span<double> component(std::size_t component_id) {
        if (component_id >= ComponentCount) {
            throw std::out_of_range("composante de champ invalide");
        }
        return {values_.data() + component_id * entity_count_, entity_count_};
    }

    [[nodiscard]] std::span<const double> component(std::size_t component_id) const {
        if (component_id >= ComponentCount) {
            throw std::out_of_range("composante de champ invalide");
        }
        return {values_.data() + component_id * entity_count_, entity_count_};
    }

    [[nodiscard]] std::array<double, ComponentCount> value(std::size_t entity) const {
        std::array<double, ComponentCount> result{};
        for (std::size_t component_id = 0; component_id < ComponentCount; ++component_id) {
            result[component_id] = (*this)(component_id, entity);
        }
        return result;
    }

    void set_value(std::size_t entity, const std::array<double, ComponentCount>& value) {
        for (std::size_t component_id = 0; component_id < ComponentCount; ++component_id) {
            (*this)(component_id, entity) = value[component_id];
        }
    }

    void fill(double value) { std::fill(values_.begin(), values_.end(), value); }

   private:
    std::size_t entity_count_{0};
    std::vector<double> values_;
};

}  // namespace pde
