#pragma once

// Inclus dans l'unité de calcul CUDA après Buffer, check et evaluate.
// Les vecteurs de taille CFD, la matrice et la solution restent sur la carte.
#include <cuda_runtime.h>
#include <cusolverSp.h>
#include <cusparse.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "kernels.hpp"

namespace pde::volume::resident {

struct AdjointStats {
    double step{}, direction_error{}, relative_residual{}, assembly_seconds{}, linear_seconds{};
    unsigned colors{}, residual_calls{};
};

namespace adjoint {
using detail::Grid;
using detail::Id;
using detail::Parameters;

constexpr int threads = 128;
inline int groups(int n) { return 1 + (n - 1) / threads; }

// Motif de Aᵀ construit une seule fois à partir du graphe fixe du maillage.
// Le graphe à deux sauts est symétrique, les coefficients de A ne le sont pas.
struct Pattern {
    std::vector<int> offsets{0}, columns, colors, wall_offsets{0}, wall_faces;
    int count{};

    explicit Pattern(Grid g) {
        if (!g.nc || g.nc >= INT_MAX / 4 || g.nf >= INT_MAX || !g.face)
            throw std::invalid_argument("taille incompatible avec le CSR cuSOLVER");
        std::vector<std::vector<int>> neighbors(g.nc), rows(g.nc), walls(g.nc);
        for (Id i = 0; i < g.nc; ++i) neighbors[i].push_back(static_cast<int>(i));
        for (Id i = 0; i < g.nf; ++i) {
            const auto& f = g.face[i];
            if (f.kind != Boundary::Interior) continue;
            neighbors[f.owner].push_back(static_cast<int>(f.other));
            neighbors[f.other].push_back(static_cast<int>(f.owner));
        }
        // Une face de paroi dépend du propriétaire et de ses voisines.
        for (Id i = 0; i < g.nf; ++i) {
            const auto& f = g.face[i];
            if (f.kind == Boundary::NoSlipWall || f.kind == Boundary::SlipWall) {
                for (int c : neighbors[f.owner]) walls[c].push_back(static_cast<int>(i));
            }
        }
        for (Id i = 0; i < g.nc; ++i) {
            auto& row = rows[i];
            for (int j : neighbors[i])
                row.insert(row.end(), neighbors[j].begin(), neighbors[j].end());
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
            if (columns.size() + 16 * row.size() >= INT_MAX ||
                wall_faces.size() + walls[i].size() >= INT_MAX)
                throw std::length_error("indices de la jacobienne hors limites");
            for (int v = 0; v < 4; ++v) {
                for (int j : row)
                    for (int k = 0; k < 4; ++k) columns.push_back(4 * j + k);
                offsets.push_back(static_cast<int>(columns.size()));
            }
            wall_faces.insert(wall_faces.end(), walls[i].begin(), walls[i].end());
            wall_offsets.push_back(static_cast<int>(wall_faces.size()));
        }
        if (wall_faces.empty()) throw std::invalid_argument("adjoint sans paroi");
        colors.assign(g.nc, -1);
        std::vector<Id> marks;
        for (Id c = 0; c < g.nc; ++c) {
            for (int r : rows[c])
                for (int j : rows[r])
                    if (colors[j] >= 0) marks[colors[j]] = c;
            int k = 0;
            while (k < count && marks[k] == c) ++k;
            if (k == count) {
                marks.push_back(c);
                ++count;
            }
            colors[c] = k;
        }
    }
};

struct Matrix {
    int n;
    const int *offsets, *columns;
    double *values, *rhs;
};

struct Scales {
    double state[4];
    double residual[4];
};

__device__ inline double& component(State& q, int k) {
    return k == 0 ? q.rho : k == 1 ? q.mx : k == 2 ? q.my : q.energy;
}

__device__ inline double direction(int i) { return sin(1.37 * static_cast<double>(i + 1)); }

// Les quatre composantes sont entrelacées par cellule. Une couleur négative
// désigne la direction dense du contrôle de linéarisation, distincte du stencil.
__global__ void perturb(Id nc, Gas gas, const State* state, State* plus, State* minus,
                        double* denominator, Scales scale, double h, const int* colors, int color,
                        int k, int* invalid) {
    const Id i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= nc) return;
    State a = state[i], b = a;
    if (color < 0) {
        for (int j = 0; j < 4; ++j) {
            const double d = .25 * h * scale.state[j] * direction(4 * i + j);
            component(a, j) += d;
            component(b, j) -= d;
        }
        if (!valid(primitive(a, gas)) || !valid(primitive(b, gas))) atomicExch(invalid, 1);
    } else if (colors[i] == color) {
        const double x = component(a, k);
        double d = h * fmax(scale.state[k], fabs(x));
        bool ok = false;
        for (int attempt = 0; attempt < 12; ++attempt, d *= .5) {
            component(a, k) = x + d;
            component(b, k) = x - d;
            const double den = (component(a, k) - component(b, k)) / scale.state[k];
            if (!(den > 0.)) break;
            if (valid(primitive(a, gas)) && valid(primitive(b, gas))) {
                denominator[i] = den;
                ok = true;
                break;
            }
        }
        if (!ok) {
            atomicExch(invalid, 1);
            a = b = state[i];
            denominator[i] = 1.;
        }
    }
    plus[i] = a;
    minus[i] = b;
}

// Un fil possède une ligne entière de la transposée et sa composante du
// second membre. Aucun conflit d'écriture ou cumul atomique sur les forces.
__global__ void assemble(Grid g, Matrix m, Scales scale, const int* colors, int color, int k,
                         const double* denominator, const State* rp, const State* rm,
                         const int* walls, const int* wall_faces, const Flux* fp, const Flux* fm,
                         double fx, double fy) {
    const Id i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= g.nc || colors[i] != color) return;
    const int row = 4 * i + k;
    const double den = denominator[i];
    for (int e = m.offsets[row]; e < m.offsets[row + 1]; e += 4) {
        const int j = m.columns[e] / 4;
        State a = rp[j], b = rm[j];
        for (int v = 0; v < 4; ++v)
            m.values[e + v] = (component(a, v) - component(b, v)) / (den * scale.residual[v]);
    }
    double sum = 0.;
    for (int e = walls[i]; e < walls[i + 1]; ++e) {
        const int f = wall_faces[e];
        const double area = g.face[f].area;
        const double dx = area * fp[f].total.mx - area * fm[f].total.mx;
        const double dy = area * fp[f].total.my - area * fm[f].total.my;
        sum += (fx * dx + fy * dy) / den;
    }
    m.rhs[row] = sum;
}

// Produit A v depuis le CSR de Aᵀ. Le motif par blocs est symétrique.
// Parcourir les entrées dans le même ordre que le contrôle CPU.
__global__ void test_direction(Matrix m, const State* rp, const State* rm, Scales scale, double h,
                               double2* terms) {
    const int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= m.n) return;
    double product = 0.;
    for (int e = m.offsets[row]; e < m.offsets[row + 1]; e += 4) {
        const int col = m.columns[e];
        int t = m.offsets[col] + row % 4;
        while (t < m.offsets[col + 1] && m.columns[t] != row) t += 4;
        if (t >= m.offsets[col + 1]) {
            terms[row] = make_double2(NAN, NAN);
            return;
        }
        const int width = m.offsets[col + 1] - m.offsets[col];
        for (int k = 0; k < 4; ++k) product += m.values[t + k * width] * direction(col + k);
    }
    auto a = rp[row / 4], b = rm[row / 4];
    const int k = row % 4;
    const double ref = (component(a, k) - component(b, k)) / (.5 * h * scale.residual[k]);
    const double delta = product - ref;
    terms[row] = make_double2(delta * delta, ref * ref);
}

__global__ void equilibrate(Matrix m, double* values, double* rhs, double2* terms) {
    const int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= m.n) return;
    double scale = 0.;
    for (int e = m.offsets[row]; e < m.offsets[row + 1]; ++e)
        scale = fmax(scale, fabs(m.values[e]));
    if (!(scale > 0.) || !isfinite(scale)) {
        terms[row] = make_double2(NAN, NAN);
        return;
    }
    for (int e = m.offsets[row]; e < m.offsets[row + 1]; ++e) values[e] = m.values[e] / scale;
    const double b = m.rhs[row];
    rhs[row] = b / scale;
    terms[row] = make_double2(isfinite(rhs[row]) ? b * b : NAN, 0.);
}

__global__ void true_residual(Matrix m, const double* x, double2* terms) {
    const int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= m.n) return;
    double r = m.rhs[row];
    for (int e = m.offsets[row]; e < m.offsets[row + 1]; ++e) r -= m.values[e] * x[m.columns[e]];
    terms[row] = make_double2(r * r, m.rhs[row] * m.rhs[row]);
}

__global__ void reduce(int n, double2* terms, const int* invalid) {
    __shared__ double2 buf[threads];
    const unsigned i = threadIdx.x;
    double2 s = make_double2(0., 0.);
    for (unsigned row = i; row < static_cast<unsigned>(n); row += threads) {
        s.x += terms[row].x;
        s.y += terms[row].y;
    }
    buf[i] = s;
    __syncthreads();
    for (unsigned d = threads / 2; d; d /= 2) {
        if (i < d) {
            buf[i].x += buf[i + d].x;
            buf[i].y += buf[i + d].y;
        }
        __syncthreads();
    }
    if (!i) terms[0] = *invalid ? make_double2(NAN, NAN) : buf[0];
}

inline void solver_check(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("adjoint résident cuSOLVER, erreur " + std::to_string(status));
}

}  // namespace adjoint

class ResidentAdjoint {
    using Grid = detail::Grid;
    using Parameters = detail::Parameters;
    using Clock = std::chrono::steady_clock;
    const unsigned nc_, nf_;
    const int nnz_, ncolors_;
    Buffer<int> offsets_, columns_, colors_, wall_offsets_, walls_, invalid_;
    Buffer<State> plus_, minus_, rp_, rm_;
    Buffer<Primitive> q_;
    Buffer<detail::Slope> slopes_;
    Buffer<Flux> fp_, fm_;
    Buffer<double> denominators_, values_, scaled_, rhs_, scaled_rhs_, lambda_;
    Buffer<double2> terms_;
    std::unique_ptr<std::remove_pointer_t<cusolverSpHandle_t>, decltype(&cusolverSpDestroy)>
        solver_{nullptr, &cusolverSpDestroy};
    std::unique_ptr<std::remove_pointer_t<cusparseMatDescr_t>, decltype(&cusparseDestroyMatDescr)>
        descriptor_{nullptr, &cusparseDestroyMatDescr};

    ResidentAdjoint(Grid host, const adjoint::Pattern& topology)
        : nc_(host.nc),
          nf_(host.nf),
          nnz_(static_cast<int>(topology.columns.size())),
          ncolors_(topology.count),
          offsets_(topology.offsets.size(), topology.offsets.data()),
          columns_(nnz_, topology.columns.data()),
          colors_(nc_, topology.colors.data()),
          wall_offsets_(topology.wall_offsets.size(), topology.wall_offsets.data()),
          walls_(topology.wall_faces.size(), topology.wall_faces.data()),
          invalid_(1),
          plus_(nc_),
          minus_(nc_),
          rp_(nc_),
          rm_(nc_),
          q_(nc_),
          slopes_(nc_),
          fp_(nf_),
          fm_(nf_),
          denominators_(nc_),
          values_(nnz_),
          scaled_(nnz_),
          rhs_(4 * nc_),
          scaled_rhs_(4 * nc_),
          lambda_(4 * nc_),
          terms_(4 * nc_) {
        cusolverSpHandle_t handle{};
        adjoint::solver_check(cusolverSpCreate(&handle));
        solver_.reset(handle);
        cusparseMatDescr_t desc{};
        if (cusparseCreateMatDescr(&desc) != CUSPARSE_STATUS_SUCCESS)
            throw std::runtime_error("création du descripteur cuSPARSE impossible");
        descriptor_.reset(desc);
        if (cusparseSetMatType(desc, CUSPARSE_MATRIX_TYPE_GENERAL) != CUSPARSE_STATUS_SUCCESS ||
            cusparseSetMatIndexBase(desc, CUSPARSE_INDEX_BASE_ZERO) != CUSPARSE_STATUS_SUCCESS)
            throw std::runtime_error("descripteur CSR adjoint invalide");
    }

    // Seuls deux scalaires de contrôle sont rapatriés par réduction.
    double2 sums() {
        adjoint::reduce<<<1, adjoint::threads>>>(4 * nc_, terms_.get(), invalid_.get());
        check(cudaGetLastError(), "réduction adjointe");
        double2 result{};
        check(cudaMemcpy(&result, terms_.get(), sizeof result, cudaMemcpyDeviceToHost),
              "normes de l'adjoint");
        if (!std::isfinite(result.x) || !std::isfinite(result.y))
            throw std::runtime_error("jacobienne, perturbation ou résidu adjoint invalide");
        return result;
    }

    double assemble(Grid g, Parameters p, const State* state, double fx, double fy,
                    const adjoint::Matrix& m, double h) {
        const double a = sound_speed(p.reference, p.gas);
        const double rho = p.reference.rho;
        adjoint::Scales scales{{rho, rho * a, rho * a, rho * a * a}, {}};
        for (int k = 0; k < 4; ++k) scales.residual[k] = scales.state[k] * a;  // corde de 1 m
        constexpr int threads = adjoint::threads;
        const int blocks = adjoint::groups(nc_);
        const auto evaluate_pair = [&](int color, int k) {
            adjoint::perturb<<<blocks, threads>>>(nc_, p.gas, state, plus_.get(), minus_.get(),
                                                  denominators_.get(), scales, h, colors_.get(),
                                                  color, k, invalid_.get());
            check(cudaGetLastError(), "perturbation du champ adjoint");
            resident::evaluate(g, p, plus_.get(), q_.get(), slopes_.get(), fp_.get(), rp_.get());
            resident::evaluate(g, p, minus_.get(), q_.get(), slopes_.get(), fm_.get(), rm_.get());
        };
        for (int color = 0; color < ncolors_; ++color) {
            for (int k = 0; k < 4; ++k) {
                evaluate_pair(color, k);
                adjoint::assemble<<<blocks, threads>>>(
                    g, m, scales, colors_.get(), color, k, denominators_.get(), rp_.get(),
                    rm_.get(), wall_offsets_.get(), walls_.get(), fp_.get(), fm_.get(), fx, fy);
                check(cudaGetLastError(), "coefficients de la jacobienne");
            }
        }
        evaluate_pair(-1, 0);
        adjoint::test_direction<<<adjoint::groups(m.n), threads>>>(m, rp_.get(), rm_.get(), scales,
                                                                   h, terms_.get());
        check(cudaGetLastError(), "contrôle directionnel de la jacobienne");
        const auto norm = sums();
        return std::sqrt(norm.x / std::max(norm.y, 1.e-300));
    }

    double solve_linear(const adjoint::Matrix& m) {
        constexpr int threads = adjoint::threads;
        const int blocks = adjoint::groups(m.n);
        adjoint::equilibrate<<<blocks, threads>>>(m, scaled_.get(), scaled_rhs_.get(),
                                                  terms_.get());
        check(cudaGetLastError(), "équilibrage de la transposée");
        if (sums().x == 0.) {
            check(cudaMemset(lambda_.get(), 0, m.n * sizeof(double)), "adjoint nul");
            return 0.;
        }
        constexpr int reorder = 3;  // Dissection emboîtée, comme le chemin CUDA hybride.
        int singularity = -1;
        adjoint::solver_check(cusolverSpDcsrlsvqr(
            solver_.get(), m.n, nnz_, descriptor_.get(), scaled_.get(), m.offsets, m.columns,
            scaled_rhs_.get(), 1.e-14, reorder, lambda_.get(), &singularity));
        if (singularity >= 0)
            throw std::runtime_error("adjoint singulier au pivot " + std::to_string(singularity));
        adjoint::true_residual<<<blocks, threads>>>(m, lambda_.get(), terms_.get());
        check(cudaGetLastError(), "résidu vrai de l'adjoint");
        const auto norm = sums();
        const double relative = std::sqrt(norm.x / norm.y);
        if (!(relative <= 1.e-8))
            throw std::runtime_error("échec du contrôle du résidu adjoint à 1e-8");
        return relative;
    }

   public:
    explicit ResidentAdjoint(Grid host) : ResidentAdjoint(host, adjoint::Pattern(host)) {}
    const double* lambda() const { return lambda_.get(); }

    // Même topologie, géométrie courante, état convergé et dérivées de J
    // par rapport aux deux composantes de la force dimensionnelle.
    AdjointStats solve(Grid g, Parameters p, const State* state, double fx, double fy) {
        if (g.nc != nc_ || g.nf != nf_ || !state || !valid(p.reference) || !valid(p.gas) ||
            !std::isfinite(fx) || !std::isfinite(fy))
            throw std::invalid_argument("données de l'adjoint résident incompatibles");
        const auto start = Clock::now();
        check(cudaMemset(invalid_.get(), 0, sizeof(int)), "initialisation de l'adjoint");
        const adjoint::Matrix m{static_cast<int>(4 * nc_), offsets_.get(), columns_.get(),
                                values_.get(), rhs_.get()};
        AdjointStats stats;
        stats.colors = static_cast<unsigned>(ncolors_);
        for (double h : {1.e-7, 1.e-8, 1.e-9, 1.e-10}) {
            stats.step = h;
            stats.direction_error = assemble(g, p, state, fx, fy, m, h);
            stats.residual_calls += 8 * stats.colors + 2;
            if (stats.direction_error <= 1.e-3) break;
        }
        if (!(stats.direction_error <= 1.e-3))
            throw std::runtime_error("jacobienne CUDA incohérente après quatre contrôles, écart " +
                                     std::to_string(stats.direction_error));
        const auto assembled = Clock::now();
        stats.assembly_seconds = std::chrono::duration<double>(assembled - start).count();
        stats.relative_residual = solve_linear(m);
        stats.linear_seconds = std::chrono::duration<double>(Clock::now() - assembled).count();
        return stats;
    }
};
}  // namespace pde::volume::resident
