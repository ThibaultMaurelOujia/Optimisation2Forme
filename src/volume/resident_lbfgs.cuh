#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <stdexcept>
#include <string>

// Spécialisation de minimize_bounded_lbfgs pour les coefficients normalisés
// de la forme libre. Les vecteurs restent sur la carte entre les évaluations.
namespace pde::volume::resident {

enum class LbfgsStatus {
    NeedValue,
    NeedGradient,
    ConvergedProjectedGradient,
    StagnatedStep,
    MaximumIterations,
    LineSearchFailed,
    InfeasibleInitial,
    InvalidEvaluation
};

struct LbfgsReport {
    LbfgsStatus status;
    int iteration;
    double value, projected_gradient, accepted_step;
    bool accepted;
};

namespace lbfgs_detail {

constexpr int capacity = 200;
constexpr int memory = 8;
struct Options {
    int count, iterations, attempts;
    double tolerance;
    const double* factor;
};

struct Pair {
    double s[capacity], y[capacity], inverse;
};

struct State {
    LbfgsReport report;
    Options options;
    double x[capacity], gradient[capacity];
    double trial[capacity], trial_gradient[capacity];
    double direction[capacity], displacement[capacity];
    double trial_value, bound, step;
    int attempts, stored;
    Pair pairs[memory];
    double alpha[memory];

    // L'ordre des additions est celui du code CPU. Aucune réduction atomique
    // pour les produits scalaires de ces petits vecteurs.
    __device__ double dot(const double* a, const double* b) const {
        double result = 0.;
        for (int j = 0; j < options.count; ++j) result += a[j] * b[j];
        return result;
    }

    __device__ static bool blocked(double coordinate, double derivative) {
        const double spacing = fmax(nextafter(coordinate, CUDART_INF) - coordinate,
                                    coordinate - nextafter(coordinate, -CUDART_INF));
        const double tolerance = 2. * spacing;
        return (coordinate <= tolerance && derivative > 0.) ||
               (coordinate >= 1. - tolerance && derivative < 0.);
    }

    // Résoudre L Lᵀ z = v en place. La métrique ne s'applique qu'à
    // l'approximation initiale de l'inverse de Hessienne de L-BFGS.
    __device__ void apply_inverse(double* v) const {
        const auto* l = options.factor;
        const int n = options.count;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) v[i] -= l[i * n + j] * v[j];
            v[i] /= l[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            for (int j = i + 1; j < n; ++j) v[i] -= l[j * n + i] * v[j];
            v[i] /= l[i * n + i];
        }
    }

    // Un même facteur garde les déplacements coordonnés au départ.
    __device__ void limit_direction() {
        double largest = 0.;
        for (int j = 0; j < options.count; ++j) largest = fmax(largest, fabs(direction[j]));
        if (largest > .5)
            for (int j = 0; j < options.count; ++j) direction[j] *= .5 / largest;
    }

    __device__ void steepest_descent() {
        stored = 0;
        for (int j = 0; j < options.count; ++j)
            direction[j] = blocked(x[j], gradient[j]) ? 0. : -gradient[j];
    }

    __device__ void prepare_direction() {
        const int n = options.count;
        for (int j = 0; j < n; ++j) direction[j] = blocked(x[j], gradient[j]) ? 0. : gradient[j];
        for (int i = stored - 1; i >= 0; --i) {
            const auto& p = pairs[i];
            alpha[i] = p.inverse * dot(p.s, direction);
            for (int j = 0; j < n; ++j) direction[j] -= alpha[i] * p.y[j];
        }
        if (options.factor) apply_inverse(direction);
        if (stored) {
            const auto& p = pairs[stored - 1];
            double denom;
            if (options.factor) {
                // displacement est libre jusqu'à la prochaine proposition.
                for (int j = 0; j < n; ++j) displacement[j] = p.y[j];
                apply_inverse(displacement);
                denom = dot(p.y, displacement);
            } else {
                denom = dot(p.y, p.y);
            }
            const double scale = denom > 0. ? dot(p.s, p.y) / denom : 1.;
            for (int j = 0; j < n; ++j) direction[j] *= scale;
        }
        for (int i = 0; i < stored; ++i) {
            const auto& p = pairs[i];
            const double beta = p.inverse * dot(p.y, direction);
            for (int j = 0; j < n; ++j) direction[j] += p.s[j] * (alpha[i] - beta);
        }
        for (int j = 0; j < n; ++j) {
            // Le signe de direction avant négation est celui d'un gradient.
            direction[j] =
                blocked(x[j], gradient[j]) || blocked(x[j], direction[j]) ? 0. : -direction[j];
        }
        if (options.factor) limit_direction();
        if (!(dot(gradient, direction) < 0.)) steepest_descent();
        attempts = 0;
        step = 1.;
    }

    __device__ void propose() {
        for (;;) {
            if (attempts == options.attempts || step < 1.e-12) {
                if (!stored) {
                    report.status = LbfgsStatus::LineSearchFailed;
                    return;
                }
                // Une seconde recherche sans historique est autorisée.
                steepest_descent();
                attempts = 0;
                step = 1.;
            }
            ++attempts;
            for (int j = 0; j < options.count; ++j) {
                trial[j] = fmin(1., fmax(0., x[j] + step * direction[j]));
                displacement[j] = trial[j] - x[j];
            }
            const double change = dot(gradient, displacement);
            if (change < 0.) {
                bound = report.value + 1.e-4 * change;
                report.status = LbfgsStatus::NeedValue;
                return;
            }
            step *= 0.5;
        }
    }

    __device__ void reject() {
        if (report.iteration < 0) {
            report.status = LbfgsStatus::InfeasibleInitial;
        } else {
            step *= 0.5;
            propose();
        }
    }

    __device__ double update_history() {
        const int n = options.count;
        bool changed = false;
        double norm_s = 0., norm_y = 0., curvature = 0.;
        for (int j = 0; j < n; ++j) {
            const bool fixed = blocked(x[j], gradient[j]);
            if (fixed != blocked(trial[j], trial_gradient[j])) changed = true;
            const double s = displacement[j];
            const double y = trial_gradient[j] - gradient[j];
            norm_s = fmax(norm_s, fabs(s));
            // Un coefficient bloqué n'a pas bougé pendant la recherche.
            if (!fixed) {
                norm_y = fmax(norm_y, fabs(y));
                curvature += s * y;
            }
        }
        if (changed) {
            stored = 0;
        } else if (curvature > 0. && curvature > 1.e-12 * (norm_s * norm_y)) {
            if (stored == memory) {
                for (int i = 1; i < stored; ++i) {
                    for (int j = 0; j < n; ++j) {
                        pairs[i - 1].s[j] = pairs[i].s[j];
                        pairs[i - 1].y[j] = pairs[i].y[j];
                    }
                    pairs[i - 1].inverse = pairs[i].inverse;
                }
                --stored;
            }
            auto& p = pairs[stored++];
            for (int j = 0; j < n; ++j) {
                p.s[j] = displacement[j];
                p.y[j] = blocked(x[j], gradient[j]) ? 0. : trial_gradient[j] - gradient[j];
            }
            p.inverse = 1. / curvature;
        }
        return norm_s;
    }

    __device__ void accept() {
        double norm = 0.;
        for (int j = 0; j < options.count; ++j) {
            const double g = trial_gradient[j];
            if (!isfinite(g)) {
                report.status = LbfgsStatus::InvalidEvaluation;
                return;
            }
            if (!blocked(trial[j], g)) norm = fmax(norm, fabs(g));
        }
        const bool initial = report.iteration < 0;
        const double relative_step = initial ? 0. : update_history();
        for (int j = 0; j < options.count; ++j) {
            x[j] = trial[j];
            gradient[j] = trial_gradient[j];
        }
        ++report.iteration;
        report.accepted = true;
        report.accepted_step = initial ? 0. : step;
        report.value = trial_value;
        report.projected_gradient = norm;
        if (norm <= options.tolerance) {
            report.status = LbfgsStatus::ConvergedProjectedGradient;
        } else if (!initial && relative_step <= 1.e-12) {
            report.status = LbfgsStatus::StagnatedStep;
        } else if (report.iteration == options.iterations) {
            report.status = LbfgsStatus::MaximumIterations;
        } else {
            prepare_direction();
            propose();
        }
    }
};

// Une transition par lancement, un seul fil pour conserver exactement
// l'ordre du quasi-Newton de référence pour 1 à 200 coefficients.
static __global__ void initialize(State* state, Options options) {
    state->report = {LbfgsStatus::NeedValue, -1, 0., 0., 0., false};
    state->options = options;
    state->stored = 0;
    for (int j = 0; j < options.count; ++j) state->trial[j] = 0.5;
}

static __global__ void advance(State* state, bool feasible, const double* device_value,
                               double host_value) {
    auto& report = state->report;
    report.accepted = false;
    if (!feasible) {
        state->reject();
    } else if (report.status == LbfgsStatus::NeedGradient) {
        state->accept();
    } else {
        const double value = device_value ? *device_value : host_value;
        if (!isfinite(value)) {
            report.status = LbfgsStatus::InvalidEvaluation;
        } else if (report.iteration < 0 || value <= state->bound) {
            state->trial_value = value;
            report.status = LbfgsStatus::NeedGradient;
        } else {
            state->reject();
        }
    }
}

inline void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("L-BFGS CUDA : ") + cudaGetErrorString(status));
}

}  // namespace lbfgs_detail

// Au départ, évaluer trial() = 0,5. Après chaque evaluate(), ne remplir
// trial_gradient() et appeler commit() que si NeedGradient. La valeur de
// l'objectif reste celle du même état direct, sans seconde évaluation.
// Si NeedValue est renvoyé, trial() contient déjà le prochain candidat.
// Le rapport est le seul transfert réalisé par cette classe vers l'hôte.
class Lbfgs {
   public:
    // device_factor reste alloué sur la carte pendant la vie du solveur.
    Lbfgs(int count, int max_iterations, int max_line_search = 12, double gradient_tol = 1.e-4,
          const double* device_factor = nullptr) {
        if (count < 1 || count > lbfgs_detail::capacity || max_iterations < 1 ||
            max_line_search < 1 || !(gradient_tol > 0.) || !std::isfinite(gradient_tol))
            throw std::invalid_argument("options L-BFGS CUDA invalides");
        lbfgs_detail::check(cudaMalloc(&state_, sizeof(lbfgs_detail::State)));
        const lbfgs_detail::Options cfg{count, max_iterations, max_line_search, gradient_tol,
                                        device_factor};
        lbfgs_detail::initialize<<<1, 1>>>(state_, cfg);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) {
            cudaFree(state_);
            lbfgs_detail::check(status);
        }
    }
    ~Lbfgs() { cudaFree(state_); }
    Lbfgs(const Lbfgs&) = delete;
    Lbfgs& operator=(const Lbfgs&) = delete;

    [[nodiscard]] double* trial() const { return state_->trial; }
    [[nodiscard]] double* trial_gradient() const { return state_->trial_gradient; }
    [[nodiscard]] const double* variables() const { return state_->x; }
    [[nodiscard]] const double* gradient() const { return state_->gradient; }

    [[nodiscard]] LbfgsReport evaluate(const double* device_value, bool feasible = true) {
        if (feasible && !device_value) throw std::invalid_argument("objectif CUDA absent");
        return transition(LbfgsStatus::NeedValue, feasible, device_value, 0.);
    }
    [[nodiscard]] LbfgsReport evaluate(double value, bool feasible = true) {
        return transition(LbfgsStatus::NeedValue, feasible, nullptr, value);
    }
    [[nodiscard]] LbfgsReport commit(bool feasible = true) {
        return transition(LbfgsStatus::NeedGradient, feasible, nullptr, 0.);
    }

   private:
    lbfgs_detail::State* state_{};
    LbfgsStatus status_ = LbfgsStatus::NeedValue;

    LbfgsReport transition(LbfgsStatus expected, bool feasible, const double* device_value,
                           double host_value) {
        if (status_ != expected) throw std::logic_error("transition L-BFGS CUDA invalide");
        lbfgs_detail::advance<<<1, 1>>>(state_, feasible, device_value, host_value);
        lbfgs_detail::check(cudaGetLastError());
        LbfgsReport report{};
        lbfgs_detail::check(
            cudaMemcpy(&report, &state_->report, sizeof(report), cudaMemcpyDeviceToHost));
        status_ = report.status;
        if (status_ == LbfgsStatus::InvalidEvaluation)
            throw std::runtime_error("valeur ou gradient L-BFGS CUDA non fini");
        return report;
    }
};

}  // namespace pde::volume::resident
