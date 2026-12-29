#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "../src/volume/resident_metric.hpp"
#include "pde/optimization/shape_optimization.hpp"

const char* exercise_resident_lbfgs(
    int, int, int, double, const std::function<bool(const double*, double&, double*)>&,
    const std::function<void(int, const double*, double, double, double)>&);
void check_resident_lbfgs_errors();

namespace {
using namespace pde;
using Point = std::span<const double>;
using List = std::vector<std::vector<double>>;
enum class Case { Interior, Bounds, Rejection, Infeasible, TinyStep, Zero };

std::string_view status(OptimizationStatus s) {
    switch (s) {
        case OptimizationStatus::ConvergedProjectedGradient:
            return "gradient";
        case OptimizationStatus::MaximumIterations:
            return "limite";
        case OptimizationStatus::StagnatedStep:
            return "pas";
        case OptimizationStatus::LineSearchFailed:
            return "recherche";
    }
    throw std::runtime_error("arrêt CPU inattendu");
}

void compare(Case problem, int n, int steps) {
    const auto count = static_cast<std::size_t>(n);
    std::vector<double> origin(count, 0.5);
    std::vector<VariableBounds> bounds(count, {0., 1.});
    BoundedLbfgsOptions options;
    options.maximum_iterations = static_cast<std::size_t>(steps);
    options.maximum_line_search_steps = 12;
    options.projected_gradient_tolerance = problem == Case::TinyStep ? 1.e-15 : 1.e-8;
    const auto evaluate = [=](Point x, double& value, double* gradient) {
        if (problem == Case::Infeasible && x[0] != 0.5) return false;
        if (problem == Case::Rejection && (x[0] < 0.2 || (gradient && x[0] < 0.3))) return false;
        value = 0.;
        for (std::size_t j = 0; j < count; ++j) {
            const bool exterior = problem == Case::Bounds && j % 3 == 0;
            const double goal = exterior ? (j % 2 == 0 ? -0.5 : 1.5)
                                : problem == Case::Zero
                                    ? 0.5
                                    : 0.25 + 0.0625 * static_cast<double>(j % 7);
            const double weight =
                problem == Case::TinyStep ? 1.e-12 : 1. + static_cast<double>((j + 4) % 17);
            const double distance = x[j] - goal;
            value += 0.5 * weight * distance * distance;
            if (gradient) gradient[j] = weight * distance;
        }
        return true;
    };
    List probes, gradients, accepted;
    const OptimizationObjective oracle(
        [&](Point x) {
            probes.emplace_back(x.begin(), x.end());
            double f{};
            return evaluate(x, f, nullptr) ? ObjectiveValue{f} : ObjectiveValue::infeasible();
        },
        [&](Point x) {
            gradients.emplace_back(x.begin(), x.end());
            ObjectiveEvaluation result;
            result.gradient.resize(count);
            return evaluate(x, result.value, result.gradient.data())
                       ? result
                       : ObjectiveEvaluation::infeasible();
        });
    const auto cpu = minimize_bounded_lbfgs(
        oracle, origin, bounds, options,
        [&](std::size_t, Point x, double) { accepted.emplace_back(x.begin(), x.end()); });
    // Au départ le CPU demande directement la valeur et le gradient.
    probes.insert(probes.begin(), origin);
    std::size_t i = 0, k = 0, accepted_count = 0;
    const auto close = [](double a, double b) { return std::abs(a - b) <= 1.e-12; };
    const auto check_point = [&](const List& points, std::size_t index, const double* x) {
        if (index >= points.size() ||
            !std::equal(points[index].begin(), points[index].end(), x, close))
            throw std::runtime_error("trajectoires L-BFGS différentes");
    };
    const std::string_view gpu = exercise_resident_lbfgs(
        n, steps, 12, options.projected_gradient_tolerance,
        [&](const double* x, double& f, double* g) {
            if (g)
                check_point(gradients, k++, x);
            else
                check_point(probes, i++, x);
            return evaluate(Point(x, count), f, g);
        },
        [&](int iteration, const double* x, double value, double norm, double step) {
            const auto idx = static_cast<std::size_t>(iteration);
            check_point(accepted, idx, x);
            const auto& record = cpu.history.at(idx);
            if (!close(value, record.objective) ||
                !close(norm, record.projected_gradient_infinity_norm) ||
                step != (idx ? cpu.history.at(idx - 1).accepted_step : 0.))
                throw std::runtime_error("historique CUDA non conforme");
            ++accepted_count;
        });
    if (gpu != status(cpu.status) || i != probes.size() || k != gradients.size() ||
        accepted_count != accepted.size())
        throw std::runtime_error("arrêt ou comptage CUDA différent");
}
}  // namespace

int main() {
    try {
        compare(Case::Interior, 50, 45);
        compare(Case::Bounds, 200, 45);
        compare(Case::Interior, 50, 1);
        compare(Case::Rejection, 1, 6);
        compare(Case::Infeasible, 1, 5);
        compare(Case::TinyStep, 1, 4);
        compare(Case::Zero, 1, 2);
        const auto factor = pde::volume::resident::smoothing_factor({4., -2., -2., 10.}, 2, .5);
        if (std::abs(factor[0] - 2.) > 1.e-13 || factor[1] != 0. ||
            std::abs(factor[2] + 1.) > 1.e-13 || std::abs(factor[3] - 3.) > 1.e-13)
            throw std::runtime_error("factorisation de la métrique de lissage");
        bool rejected = false;
        try {
            (void)pde::volume::resident::smoothing_factor({1., 2., 2., 1.}, 2, .5);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) throw std::runtime_error("métrique indéfinie acceptée");
        check_resident_lbfgs_errors();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
