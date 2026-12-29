#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../src/volume/resident_lbfgs.cuh"
#include "../src/volume/resident_smoothing.cuh"

using namespace pde::volume::resident;

// Les copies de vecteurs sont propres au test. L'oracle de référence compilé
// en C++20 rejoue les appels à l'identique, y compris les essais rejetés.
const char* exercise_resident_lbfgs(
    int n, int steps, int attempts, double tol,
    const std::function<bool(const double*, double&, double*)>& objective,
    const std::function<void(int, const double*, double, double, double)>& accepted) {
    Lbfgs lbfgs(n, steps, attempts, tol);
    std::vector<double> x(n), g(n);
    const auto bytes = x.size() * sizeof(double);
    LbfgsReport report{};
    int iteration = -1;
    do {
        lbfgs_detail::check(cudaMemcpy(x.data(), lbfgs.trial(), bytes, cudaMemcpyDeviceToHost));
        double value{};
        const bool ok = objective(x.data(), value, nullptr);
        // Le stockage temporaire du gradient est libre tant que le test
        // d'Armijo n'a pas demandé le calcul du gradient.
        lbfgs_detail::check(
            cudaMemcpy(lbfgs.trial_gradient(), &value, sizeof(value), cudaMemcpyHostToDevice));
        report = lbfgs.evaluate(lbfgs.trial_gradient(), ok);
        if (report.status == LbfgsStatus::NeedGradient) {
            const bool valid = objective(x.data(), value, g.data());
            if (valid)
                lbfgs_detail::check(
                    cudaMemcpy(lbfgs.trial_gradient(), g.data(), bytes, cudaMemcpyHostToDevice));
            report = lbfgs.commit(valid);
            if (report.accepted != valid) throw std::runtime_error("acceptation du gradient");
        }
        if (report.accepted) {
            lbfgs_detail::check(
                cudaMemcpy(x.data(), lbfgs.variables(), bytes, cudaMemcpyDeviceToHost));
            accepted(++iteration, x.data(), report.value, report.projected_gradient,
                     report.accepted_step);
        }
        if (iteration != report.iteration) throw std::runtime_error("compte des itérations");
    } while (report.status == LbfgsStatus::NeedValue);

    switch (report.status) {
        case LbfgsStatus::ConvergedProjectedGradient:
            return "gradient";
        case LbfgsStatus::MaximumIterations:
            return "limite";
        case LbfgsStatus::StagnatedStep:
            return "pas";
        case LbfgsStatus::LineSearchFailed:
            return "recherche";
        default:
            throw std::runtime_error("arrêt CUDA inattendu");
    }
}

// Coefficients binaires exacts, dont un terme croisé. Le coût CFD de base
// doit rester intact, car il sert encore aux différences de l'adjoint.
void check_smoothing() {
    struct Data {
        double base, x[2], q[4], gradient[2], extra[2];
        smoothing::Cost cost;
    };
    Data h{.375, {.75, .25}, {2., -1., -1., 3.}, {1., -1.}, {}, {}};
    Data* d = nullptr;
    lbfgs_detail::check(cudaMalloc(&d, sizeof(Data)));
    try {
        lbfgs_detail::check(cudaMemcpy(d, &h, sizeof(Data), cudaMemcpyHostToDevice));
        smoothing::evaluate<<<1, 256>>>(&d->base, d->x, d->q, 2, .125, d->extra, &d->cost);
        smoothing::add_gradient<<<1, 256>>>(d->gradient, d->extra, 2);
        lbfgs_detail::check(cudaGetLastError());
        lbfgs_detail::check(cudaMemcpy(&h, d, sizeof(Data), cudaMemcpyDeviceToHost));
    } catch (...) {
        cudaFree(d);
        throw;
    }
    lbfgs_detail::check(cudaFree(d));
    if (h.base != .375 || h.cost.roughness != .4375 || h.cost.penalty != .0546875 ||
        h.cost.total != .4296875 || h.gradient[0] != 1.1875 || h.gradient[1] != -1.25)
        throw std::runtime_error("coût ou gradient du lissage CUDA");
}

// L = [[1, 0], [1, 1]] donne M = (LLᵀ)⁻¹ = [[2, -1], [-1, 1]].
// L'oracle emploie la formule matricielle de BFGS, indépendamment de la
// récursion à deux boucles et des substitutions triangulaires sur la carte.
void check_preconditioned_lbfgs() {
    const double factor[4]{1., 0., 1., 1.};
    double* d = nullptr;
    lbfgs_detail::check(cudaMalloc(&d, sizeof(factor)));
    try {
        lbfgs_detail::check(cudaMemcpy(d, factor, sizeof(factor), cudaMemcpyHostToDevice));
        const auto candidate = [](const Lbfgs& opt, double a, double b) {
            double x[2]{};
            lbfgs_detail::check(cudaMemcpy(x, opt.trial(), sizeof(x), cudaMemcpyDeviceToHost));
            if (!(std::abs(x[0] - a) <= 1.e-14 && std::abs(x[1] - b) <= 1.e-14))
                throw std::runtime_error("candidat L-BFGS préconditionné incorrect");
        };
        const auto accept = [](Lbfgs& opt, double value, double gx, double gy, double step) {
            if (opt.evaluate(value).status != LbfgsStatus::NeedGradient)
                throw std::runtime_error("essai admissible rejeté par Armijo");
            const double gradient[2]{gx, gy};
            lbfgs_detail::check(cudaMemcpy(opt.trial_gradient(), gradient, sizeof(gradient),
                                           cudaMemcpyHostToDevice));
            const auto report = opt.commit();
            if (!report.accepted || report.status != LbfgsStatus::NeedValue ||
                report.accepted_step != step)
                throw std::runtime_error("pas préconditionné inattendu");
        };

        // F = 1 + u + 2(u² + v²), où (u,v) = x - (1/2,1/2).
        // -Mg = (-2,1) devient (-1/2,1/4) après limitation commune.
        Lbfgs opt(2, 3, 12, 1.e-4, d);
        accept(opt, 1., 1., 0., 0.);
        candidate(opt, 0., .75);
        if (opt.evaluate(1.125).status != LbfgsStatus::NeedValue)
            throw std::runtime_error("Armijo aurait dû réduire le pas préconditionné");
        candidate(opt, .25, .625);
        accept(opt, .90625, 0., .5, .5);

        // s = (-1/4,1/8), y = 4s, γ = (sᵀy)/(yᵀMy) = 5/52.
        // Avec P = I - yyᵀ/(yᵀy), H₁ = γ PMP + (I-P)/4.
        // x₁ - H₁(0,1/2) = (19/65,38/65).
        candidate(opt, 19. / 65., 38. / 65.);

        // Une direction déjà petite garde sa longueur.
        Lbfgs small(2, 2, 12, 1.e-4, d);
        accept(small, 1., .125, 0., 0.);
        candidate(small, .25, .625);
    } catch (...) {
        cudaFree(d);
        throw;
    }
    lbfgs_detail::check(cudaFree(d));
}

void check_resident_lbfgs_errors() {
    check_smoothing();
    check_preconditioned_lbfgs();
    bool rejected = false;
    try {
        Lbfgs invalid(201, 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected) throw std::runtime_error("dimension hors domaine acceptée");
    Lbfgs initial(50, 1);
    if (initial.evaluate(nullptr, false).status != LbfgsStatus::InfeasibleInitial)
        throw std::runtime_error("rejet du point initial ignoré");
    Lbfgs invalid(50, 1);
    try {
        (void)invalid.evaluate(std::numeric_limits<double>::quiet_NaN());
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("NaN pris pour un essai à réduire");
}
