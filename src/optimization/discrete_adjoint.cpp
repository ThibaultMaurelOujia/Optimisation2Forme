#include "pde/optimization/discrete_adjoint.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace pde {
namespace {

bool finite_vector(std::span<const double> values) {
    return std::all_of(values.begin(), values.end(),
                       [](double value) { return std::isfinite(value); });
}

void validate_system(const AdjointCsrMatrix& matrix, std::span<const double> rhs,
                     const AdjointLinearSolverOptions& options) {
    if (rhs.empty() || rhs.size() >= invalid_index ||
        matrix.row_offsets.size() != rhs.size() + 1U || matrix.row_offsets.front() != 0U ||
        matrix.row_offsets.back() != matrix.values.size() ||
        matrix.columns.size() != matrix.values.size()) {
        throw std::invalid_argument("dimensions incompatibles dans le système adjoint CSR");
    }
    for (std::size_t row = 0U; row < rhs.size(); ++row) {
        const auto begin = matrix.row_offsets[row];
        const auto end = matrix.row_offsets[row + 1U];
        if (end < begin || end > matrix.values.size()) {
            throw std::invalid_argument("offsets invalides dans la Jacobienne adjointe CSR");
        }
        for (auto entry = begin; entry < end; ++entry) {
            if (matrix.columns[entry] >= rhs.size() ||
                (entry != begin && matrix.columns[entry - 1U] >= matrix.columns[entry])) {
                throw std::invalid_argument("colonnes invalides dans la Jacobienne adjointe CSR");
            }
        }
    }
    if (!finite_vector(matrix.values) || !finite_vector(rhs)) {
        throw std::invalid_argument("coefficient non fini dans le système adjoint CSR");
    }
    if (options.restart == 0U || options.maximum_iterations == 0U ||
        !(options.relative_tolerance > 0.0 && options.relative_tolerance < 1.0)) {
        throw std::invalid_argument("options GMRES adjoint invalides");
    }
}

struct EquilibratedTranspose {
    AdjointCsrMatrix matrix;
    std::vector<double> row_scale;
};

EquilibratedTranspose equilibrate_transpose(const AdjointCsrMatrix& original) {
    const std::size_t dimension = original.row_offsets.size() - 1U;
    EquilibratedTranspose result;
    auto& transposed = result.matrix;
    transposed.row_offsets.resize(dimension + 1U);
    transposed.columns.resize(original.columns.size());
    transposed.values.resize(original.values.size());
    result.row_scale.resize(dimension);

    for (const Index column : original.columns) {
        ++transposed.row_offsets[static_cast<std::size_t>(column) + 1U];
    }
    for (std::size_t row = 0U; row < dimension; ++row) {
        transposed.row_offsets[row + 1U] += transposed.row_offsets[row];
    }
    auto next = transposed.row_offsets;
    for (std::size_t row = 0U; row < dimension; ++row) {
        for (auto entry = original.row_offsets[row]; entry < original.row_offsets[row + 1U];
             ++entry) {
            const auto column = original.columns[entry];
            const auto position = next[column]++;
            transposed.columns[position] = static_cast<Index>(row);
            transposed.values[position] = original.values[entry];
            result.row_scale[column] =
                std::max(result.row_scale[column], std::abs(original.values[entry]));
        }
    }
    for (std::size_t row = 0U; row < dimension; ++row) {
        if (result.row_scale[row] == 0.0) {
            throw std::runtime_error("la Jacobienne du résidu adjoint a une colonne nulle");
        }
        for (auto entry = transposed.row_offsets[row]; entry < transposed.row_offsets[row + 1U];
             ++entry) {
            transposed.values[entry] /= result.row_scale[row];
        }
    }
    return result;
}

// Motif symbolique de niveau 1. Pour chaque entrée (i,k) sous la diagonale,
// ajouter les colonnes j>k présentes dans la ligne k du motif initial.
// Les nouvelles entrées sont nulles avant la factorisation. Le produit de
// Krylov et le calcul du résidu vrai utilisent toujours la matrice originale.
AdjointCsrMatrix first_level_pattern(const AdjointCsrMatrix& a) {
    AdjointCsrMatrix result;
    result.row_offsets.reserve(a.row_offsets.size());
    result.row_offsets.push_back(0);
    std::vector<Index> row_columns;
    std::vector<Index> mark(a.row_offsets.size() - 1, invalid_index);
    for (Index row = 0; row < mark.size(); ++row) {
        row_columns.clear();
        const auto append = [&](Index col) {
            if (mark[col] != row) {
                mark[col] = row;
                row_columns.push_back(col);
            }
        };
        auto entry = a.row_offsets[row];
        const auto end = a.row_offsets[row + 1U];
        for (auto j = entry; j < end; ++j) {
            const auto k = a.columns[j];
            append(k);
            if (k >= row) continue;
            for (auto p = a.row_offsets[k]; p < a.row_offsets[k + 1U]; ++p) {
                if (a.columns[p] > k) append(a.columns[p]);
            }
        }
        std::sort(row_columns.begin(), row_columns.end());
        for (const auto col : row_columns) {
            result.columns.push_back(col);
            result.values.push_back(entry < end && a.columns[entry] == col ? a.values[entry++]
                                                                           : 0.);
        }
        result.row_offsets.push_back(result.columns.size());
    }
    return result;
}

class IncompleteLu {
   public:
    explicit IncompleteLu(const AdjointCsrMatrix& matrix)
        : matrix_(matrix), diagonal_(matrix.row_offsets.size() - 1U), factors_(matrix.values) {
        active_ = factorize();
    }

    void apply(std::span<const double> source, std::span<double> result) const {
        std::copy(source.begin(), source.end(), result.begin());
        // Une structure sans diagonale ou des facteurs non finis laissent
        // GMRES travailler avec l'équilibrage seul.
        if (!active_) {
            return;
        }
        for (std::size_t row = 0U; row < result.size(); ++row) {
            for (auto entry = matrix_.row_offsets[row]; entry < diagonal_[row]; ++entry) {
                result[row] -= factors_[entry] * result[matrix_.columns[entry]];
            }
        }
        for (std::size_t row = result.size(); row-- > 0U;) {
            for (auto entry = diagonal_[row] + 1U; entry < matrix_.row_offsets[row + 1U]; ++entry) {
                result[row] -= factors_[entry] * result[matrix_.columns[entry]];
            }
            result[row] /= factors_[diagonal_[row]];
        }
        if (!finite_vector(result)) {
            throw std::runtime_error("préconditionnement ILU adjoint non fini");
        }
    }

   private:
    bool factorize() {
        const std::size_t dimension = diagonal_.size();
        constexpr auto absent = std::numeric_limits<std::size_t>::max();
        std::vector<std::size_t> position(dimension, absent);
        constexpr double minimum_pivot = 1.0e-8;
        for (std::size_t row = 0U; row < dimension; ++row) {
            const auto begin = matrix_.row_offsets[row];
            const auto end = matrix_.row_offsets[row + 1U];
            for (auto entry = begin; entry < end; ++entry) {
                position[matrix_.columns[entry]] = entry;
            }
            const auto pivot = position[row];
            if (pivot == absent) {
                return false;
            }
            diagonal_[row] = pivot;
            for (auto entry = begin; entry < pivot; ++entry) {
                const auto lower_column = matrix_.columns[entry];
                factors_[entry] /= factors_[diagonal_[lower_column]];
                for (auto upper = diagonal_[lower_column] + 1U;
                     upper < matrix_.row_offsets[static_cast<std::size_t>(lower_column) + 1U];
                     ++upper) {
                    const auto destination = position[matrix_.columns[upper]];
                    if (destination != absent) {
                        factors_[destination] -= factors_[entry] * factors_[upper];
                    }
                }
            }
            // Seul le préconditionneur utilise le pivot régularisé, en unités
            // de la ligne équilibrée. Le produit GMRES conserve Aᵀ exact.
            if (std::abs(factors_[pivot]) < minimum_pivot) {
                factors_[pivot] = std::copysign(minimum_pivot, factors_[pivot]);
            }
            for (auto entry = begin; entry < end; ++entry) {
                position[matrix_.columns[entry]] = absent;
                if (!std::isfinite(factors_[entry])) {
                    return false;
                }
            }
        }
        return true;
    }

    const AdjointCsrMatrix& matrix_;
    std::vector<std::size_t> diagonal_;
    std::vector<double> factors_;
    bool active_{false};
};

void multiply(const AdjointCsrMatrix& matrix, std::span<const double> input,
              std::span<double> output) {
    for (std::size_t row = 0U; row < output.size(); ++row) {
        double value = 0.0;
        for (auto entry = matrix.row_offsets[row]; entry < matrix.row_offsets[row + 1U]; ++entry) {
            value += matrix.values[entry] * input[matrix.columns[entry]];
        }
        output[row] = value;
    }
}

void original_residual(const AdjointCsrMatrix& matrix, std::span<const double> rhs,
                       std::span<const double> lambda, std::span<double> residual) {
    std::fill(residual.begin(), residual.end(), 0.0);
    for (std::size_t row = 0U; row < rhs.size(); ++row) {
        for (auto entry = matrix.row_offsets[row]; entry < matrix.row_offsets[row + 1U]; ++entry) {
            residual[matrix.columns[entry]] += matrix.values[entry] * lambda[row];
        }
    }
    for (std::size_t row = 0U; row < rhs.size(); ++row) {
        residual[row] = rhs[row] - residual[row];
    }
}

double dot_product(std::span<const double> left, std::span<const double> right) {
    double sum = 0.0;
    for (std::size_t i = 0U; i < left.size(); ++i) {
        sum += left[i] * right[i];
    }
    return sum;
}

double vector_norm(std::span<const double> vector) {
    double scale = 0.0;
    for (const double value : vector) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("vecteur non fini dans le système adjoint");
        }
        scale = std::max(scale, std::abs(value));
    }
    if (scale == 0.0) {
        return 0.0;
    }
    double norm_squared = 0.0;
    for (const double value : vector) {
        const double scaled = value / scale;
        norm_squared += scaled * scaled;
    }
    const double result = scale * std::sqrt(norm_squared);
    if (!std::isfinite(result)) {
        throw std::runtime_error("norme non finie dans GMRES adjoint");
    }
    return result;
}

void add_scaled(std::span<double> destination, double weight, std::span<const double> source) {
    for (std::size_t index = 0U; index < destination.size(); ++index) {
        destination[index] += weight * source[index];
    }
}

std::size_t checked_product(std::size_t left, std::size_t right) {
    if (left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::length_error("base GMRES adjoint trop grande");
    }
    return left * right;
}

class GmresCycle {
   public:
    GmresCycle(std::size_t dimension, std::size_t restart)
        : dimension_(dimension),
          restart_(restart),
          basis_(checked_product(restart + 1U, dimension)),
          hessenberg_(checked_product(restart, restart + 1U)),
          projected_rhs_(restart + 1U),
          cosines_(restart),
          sines_(restart),
          preconditioned_(dimension),
          combination_(dimension) {}

    std::size_t advance(const AdjointCsrMatrix& matrix, const IncompleteLu& preconditioner,
                        std::span<const double> residual, double estimated_target,
                        std::size_t budget, std::span<double> solution) {
        const double initial_norm = vector_norm(residual);
        if (initial_norm == 0.0) {
            return 0U;
        }
        std::fill(hessenberg_.begin(), hessenberg_.end(), 0.0);
        std::fill(projected_rhs_.begin(), projected_rhs_.end(), 0.0);
        projected_rhs_.front() = initial_norm;
        auto first = vector(0U);
        for (std::size_t index = 0U; index < dimension_; ++index) {
            first[index] = residual[index] / initial_norm;
        }

        std::size_t used = 0U;
        for (std::size_t column = 0U; column < std::min(restart_, budget); ++column) {
            auto next_vector = vector(column + 1U);
            preconditioner.apply(vector(column), preconditioned_);
            multiply(matrix, preconditioned_, next_vector);
            const double before_orthogonalization = vector_norm(next_vector);
            // Deux passes Gram–Schmidt modifié préservent l'orthogonalité
            // lors des quasi-dépendances dans un cycle long.
            for (int pass = 0; pass < 2; ++pass) {
                for (std::size_t row = 0U; row <= column; ++row) {
                    const auto direction = vector(row);
                    const double projection = dot_product(direction, next_vector);
                    h(row, column) += projection;
                    add_scaled(next_vector, -projection, direction);
                }
            }
            const double next_norm = vector_norm(next_vector);
            h(column + 1U, column) = next_norm;
            for (std::size_t previous = 0U; previous < column; ++previous) {
                rotate(h(previous, column), h(previous + 1U, column), cosines_[previous],
                       sines_[previous]);
            }

            const double rotated_norm = std::hypot(h(column, column), h(column + 1U, column));
            if (!std::isfinite(rotated_norm)) {
                throw std::runtime_error("rotation de Givens non finie dans GMRES adjoint");
            }
            if (rotated_norm == 0.0) {
                break;
            }
            cosines_[column] = h(column, column) / rotated_norm;
            sines_[column] = h(column + 1U, column) / rotated_norm;
            h(column, column) = rotated_norm;
            rotate(projected_rhs_[column], projected_rhs_[column + 1U], cosines_[column],
                   sines_[column]);
            ++used;

            const double orthogonality_floor =
                16.0 * std::numeric_limits<double>::epsilon() * before_orthogonalization;
            if (next_norm <= orthogonality_floor ||
                std::abs(projected_rhs_[column + 1U]) <= estimated_target) {
                break;
            }
            for (double& value : next_vector) {
                value /= next_norm;
            }
        }
        if (used > 0U) {
            update_solution(used, preconditioner, solution);
        }
        return used;
    }

   private:
    [[nodiscard]] std::span<double> vector(std::size_t column) {
        return std::span<double>{basis_}.subspan(column * dimension_, dimension_);
    }

    [[nodiscard]] double& h(std::size_t row, std::size_t column) {
        return hessenberg_[column * (restart_ + 1U) + row];
    }

    static void rotate(double& upper, double& lower, double cosine, double sine) {
        const double original_upper = upper;
        upper = cosine * original_upper + sine * lower;
        lower = -sine * original_upper + cosine * lower;
    }

    void update_solution(std::size_t used, const IncompleteLu& preconditioner,
                         std::span<double> solution) {
        for (std::size_t row = used; row-- > 0U;) {
            for (std::size_t column = row + 1U; column < used; ++column) {
                projected_rhs_[row] -= h(row, column) * projected_rhs_[column];
            }
            projected_rhs_[row] /= h(row, row);
        }

        // M^{-1} est linéaire : une seule application sur la combinaison
        // remplace le stockage d'une deuxième base préconditionnée.
        std::fill(combination_.begin(), combination_.end(), 0.0);
        for (std::size_t column = 0U; column < used; ++column) {
            add_scaled(combination_, projected_rhs_[column], vector(column));
        }
        preconditioner.apply(combination_, preconditioned_);
        add_scaled(solution, 1.0, preconditioned_);
        if (!finite_vector(solution)) {
            throw std::runtime_error("solution non finie dans GMRES adjoint");
        }
    }

    std::size_t dimension_;
    std::size_t restart_;
    std::vector<double> basis_;
    std::vector<double> hessenberg_;
    std::vector<double> projected_rhs_;
    std::vector<double> cosines_;
    std::vector<double> sines_;
    std::vector<double> preconditioned_;
    std::vector<double> combination_;
};

}  // namespace

AdjointLinearSolution solve_discrete_adjoint(const AdjointCsrMatrix& matrix,
                                             std::span<const double> d_objective_d_state,
                                             const AdjointLinearSolverOptions& options) {
    validate_system(matrix, d_objective_d_state, options);
    const auto dimension = d_objective_d_state.size();
    AdjointLinearSolution result;
    result.lambda.resize(dimension);
    const double rhs_norm = vector_norm(d_objective_d_state);
    if (rhs_norm == 0.0) {
        return result;
    }

    const auto equilibrated = equilibrate_transpose(matrix);
    AdjointCsrMatrix expanded;
    if (options.first_level_fill) expanded = first_level_pattern(equilibrated.matrix);
    const IncompleteLu preconditioner(options.first_level_fill ? expanded : equilibrated.matrix);
    GmresCycle cycle(dimension, std::min({dimension, options.restart, options.maximum_iterations}));
    std::vector<double> residual(d_objective_d_state.begin(), d_objective_d_state.end());
    const double max_row_scale =
        *std::max_element(equilibrated.row_scale.begin(), equilibrated.row_scale.end());
    const double estimated_target = rhs_norm / max_row_scale * options.relative_tolerance;
    result.relative_residual = 1.0;
    while (result.iterations < options.maximum_iterations) {
        for (std::size_t row = 0U; row < dimension; ++row) {
            residual[row] /= equilibrated.row_scale[row];
        }
        const auto used =
            cycle.advance(equilibrated.matrix, preconditioner, residual, estimated_target,
                          options.maximum_iterations - result.iterations, result.lambda);
        result.iterations += used;
        original_residual(matrix, d_objective_d_state, result.lambda, residual);
        result.relative_residual = vector_norm(residual) / rhs_norm;
        if (result.relative_residual <= options.relative_tolerance) {
            return result;
        }
        if (used == 0U) {
            break;
        }
    }

    std::ostringstream message;
    message << "GMRES adjoint non convergé après " << result.iterations
            << " itération(s), résidu relatif vrai " << std::scientific << std::setprecision(6)
            << result.relative_residual << ", tolérance " << options.relative_tolerance;
    throw std::runtime_error(message.str());
}

AdjointLinearSolution solve_direct_adjoint(const AdjointCsrMatrix& matrix,
                                           std::span<const double> rhs, DirectLinearSolve solve) {
    constexpr AdjointLinearSolverOptions options{};
    validate_system(matrix, rhs, options);
    if (!solve) throw std::invalid_argument("solveur adjoint direct absent");
    AdjointLinearSolution result;
    result.lambda.resize(rhs.size());
    const double rhs_norm = vector_norm(rhs);
    if (rhs_norm == 0.0) return result;

    const auto system = equilibrate_transpose(matrix);
    std::vector<double> work(rhs.size());
    for (std::size_t row = 0; row < rhs.size(); ++row) work[row] = rhs[row] / system.row_scale[row];
    if (!finite_vector(work)) throw std::runtime_error("second membre adjoint équilibré non fini");
    solve(system.matrix, work, result.lambda);
    result.iterations = 1U;
    original_residual(matrix, rhs, result.lambda, work);
    result.relative_residual = vector_norm(work) / rhs_norm;
    if (!(result.relative_residual <= options.relative_tolerance)) {
        std::ostringstream message;
        message << "résidu relatif vrai de l'adjoint direct " << std::scientific
                << result.relative_residual << " supérieur au seuil " << options.relative_tolerance;
        throw std::runtime_error(message.str());
    }
    return result;
}

}  // namespace pde
