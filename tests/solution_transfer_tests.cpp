#include <array>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include "pde/mesh/mesh.hpp"
#include "pde/numerics/solution_transfer.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

pde::Field<pde::compressible_component_count> uniform_solution(const pde::Mesh2d& mesh,
                                                               const pde::PrimitiveState& primitive,
                                                               const pde::IdealGas& gas) {
    pde::Field<pde::compressible_component_count> solution(mesh.cell_count());
    const pde::ConservativeState state = pde::primitive_to_conservative(primitive, gas);
    for (pde::Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        solution.set_value(cell, state);
    }
    return solution;
}

double quadratic_density_average(const pde::Mesh2d& mesh, pde::Index cell) {
    const double x = mesh.cell_x[cell];
    const double y = mesh.cell_y[cell];
    return 1.0 +
           0.1 * (x * x + mesh.cell_moment_xx[cell] + 0.5 * (y * y + mesh.cell_moment_yy[cell]) +
                  0.2 * (x * y + mesh.cell_moment_xy[cell]));
}

pde::Field<pde::compressible_component_count> quadratic_solution(const pde::Mesh2d& mesh,
                                                                 const pde::IdealGas& gas) {
    pde::Field<pde::compressible_component_count> solution(mesh.cell_count());
    for (pde::Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        solution.set_value(cell, pde::primitive_to_conservative(
                                     {quadratic_density_average(mesh, cell), 0.4, -0.2, 2.0}, gas));
    }
    return solution;
}

void test_uniform_state_is_preserved_exactly() {
    const pde::Mesh2d coarse = pde::make_unit_square_triangular_mesh(6U, 5U);
    const pde::Mesh2d fine = pde::make_unit_square_triangular_mesh(12U, 10U);
    const pde::IdealGas gas{};
    const pde::Field<pde::compressible_component_count> source =
        uniform_solution(coarse, {1.17, 23.0, -7.0, 93000.0}, gas);
    const auto transfer = pde::transfer_conservative_solution(coarse, source, fine, gas);
    for (pde::Index cell = 0U; cell < fine.cell_count(); ++cell) {
        require(transfer.solution.value(cell) == source.value(0U),
                "un état uniforme n'est pas préservé bit à bit");
    }
    require(transfer.statistics.maximum_relative_mean_error == 0.0 &&
                transfer.statistics.positivity_rescaling_factor == 1.0,
            "le transfert uniforme applique une correction inutile");
}

double quadratic_transfer_error(pde::Index coarse_divisions) {
    const pde::Mesh2d coarse =
        pde::make_unit_square_triangular_mesh(coarse_divisions, coarse_divisions);
    const pde::Mesh2d fine =
        pde::make_unit_square_triangular_mesh(2U * coarse_divisions, 2U * coarse_divisions);
    const pde::IdealGas gas{};
    const auto source = quadratic_solution(coarse, gas);
    const auto transfer = pde::transfer_conservative_solution(coarse, source, fine, gas);
    double squared_error = 0.0;
    double total_area = 0.0;
    for (pde::Index cell = 0U; cell < fine.cell_count(); ++cell) {
        const double difference =
            transfer.solution(0U, cell) - quadratic_density_average(fine, cell);
        squared_error += fine.cell_area[cell] * difference * difference;
        total_area += fine.cell_area[cell];
        static_cast<void>(pde::conservative_to_primitive(transfer.solution.value(cell), gas));
    }
    require(transfer.statistics.nearest_donor_fallback_count == 0U,
            "un domaine identique déclenche un donneur géométrique de repli");
    require(transfer.statistics.nonphysical_reconstruction_fallback_count == 0U &&
                transfer.statistics.positivity_rescaling_factor == 1.0,
            "le champ quadratique lisse déclenche un repli de positivité");
    require(transfer.statistics.maximum_relative_mean_error < 5.0e-13,
            "les moyennes conservatives ne sont pas conservées");
    return std::sqrt(squared_error / total_area);
}

void test_quadratic_field_converges_at_second_order() {
    constexpr std::array<pde::Index, 3U> divisions{8U, 16U, 32U};
    std::array<double, divisions.size()> errors{};
    for (std::size_t level = 0U; level < divisions.size(); ++level) {
        errors[level] = quadratic_transfer_error(divisions[level]);
    }
    const double first_order = std::log(errors[0U] / errors[1U]) / std::log(2.0);
    const double second_order = std::log(errors[1U] / errors[2U]) / std::log(2.0);
    std::cout << std::fixed << std::setprecision(3)
              << "Transfert conservatif : ordre L2(rho)=" << first_order << "/" << second_order
              << ", erreurs=" << std::scientific << std::setprecision(6) << errors[0U] << "/"
              << errors[1U] << "/" << errors[2U] << '\n';
    require(first_order > 1.8 && second_order > 1.8,
            "le transfert grossier-fin n'atteint pas l'ordre deux");
}

void test_nonphysical_source_is_rejected() {
    const pde::Mesh2d coarse = pde::make_unit_square_triangular_mesh(6U, 6U);
    const pde::Mesh2d fine = pde::make_unit_square_triangular_mesh(12U, 12U);
    const pde::IdealGas gas{};
    auto source = uniform_solution(coarse, {1.0, 0.2, 0.0, 1.0}, gas);
    source(3U, 3U) = -1.0;
    bool rejected = false;
    try {
        static_cast<void>(pde::transfer_conservative_solution(coarse, source, fine, gas));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "un état source non physique est accepté");
}

}  // namespace

int main() {
    try {
        test_uniform_state_is_preserved_exactly();
        test_quadratic_field_converges_at_second_order();
        test_nonphysical_source_is_rejected();
        std::cout << "Transfert de solution CFD : 3 groupes de tests réussis\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Échec du transfert CFD : " << error.what() << '\n';
        return 1;
    }
}
