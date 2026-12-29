#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "cuda_step.cuh"
#include "resident.hpp"
#include "resident_geometry.cuh"

namespace pde::volume::resident {
using detail::Buffer;
using detail::check;
using detail::Grid;
using detail::Id;
using detail::Parameters;
using detail::Slope;

__global__ void residual_kernel(Grid g, const Flux* flux, State* out) {
    const Id i = detail::index_1d();
    if (i < g.nc) out[i] = detail::integrated_residual(g, i, flux);
}
inline void evaluate(Grid g, Parameters p, const State* state, Primitive* q, Slope* s, Flux* flux,
                     State* out) {
    const Id nc = detail::blocks(g.nc), nf = detail::blocks(g.nf);
    detail::convert<<<nc, detail::block>>>(g, state, q, p.gas);
    detail::reconstruct<<<nc, detail::block>>>(g, q, s, p);
    detail::evaluate_faces<<<nf, detail::block>>>(g, q, s, flux, p);
    residual_kernel<<<nc, detail::block>>>(g, flux, out);
    check(cudaGetLastError(), "résidu stationnaire");
}
}  // namespace pde::volume::resident

#include "resident_adjoint.cuh"
#include "resident_lbfgs.cuh"
#include "resident_metric.hpp"
#include "resident_smoothing.cuh"

namespace pde::volume::resident {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

constexpr unsigned width = 128;
struct Moments {
    double area, square[4], fx, fy, correction;
    int bad;
    __device__ void add(const Moments& rhs) {
        area += rhs.area;
        fx += rhs.fx;
        fy += rhs.fy;
        for (int k = 0; k < 4; ++k) square[k] += rhs.square[k];
        correction += rhs.correction;
        bad |= rhs.bad;
    }
};
__device__ Moments reduce_block(Moments v) {
    __shared__ Moments tmp[width];
    const unsigned i = threadIdx.x;
    tmp[i] = v;
    __syncthreads();
    for (unsigned d = width / 2; d; d /= 2) {
        if (i < d) tmp[i].add(tmp[i + d]);
        __syncthreads();
    }
    return tmp[0];
}
__global__ void accumulate(Grid g, Parameters p, const State* residual, const Flux* flux,
                           Moments* sums, const State* base, const double* lambda) {
    const Id i = blockDim.x * blockIdx.x + threadIdx.x;
    Moments v{};
    if (i < g.nc) {
        const double a = sound_speed(p.reference, p.gas);
        const double rho = p.reference.rho;
        const double scales[4] = {rho * a, rho * a * a, rho * a * a, rho * a * a * a};
        const auto r = residual[i];
        const auto b = base ? base[i] : State{};
        const double delta[4] = {r.rho - b.rho, r.mx - b.mx, r.my - b.my, r.energy - b.energy};
        v.area = g.volume[i];
        v.bad = (r.mz != 0 || !(v.area > 0));
        for (unsigned k = 0; k < 4; ++k) {
            const double norm = delta[k] / scales[k];
            if (!isfinite(norm)) v.bad = 1;
            if (lambda)
                v.correction += lambda[4 * i + k] * norm;
            else
                v.square[k] = norm * norm / v.area;
        }
    }
    if (i < g.nf) {
        const auto& f = g.face[i];
        if (f.kind == Boundary::NoSlipWall || f.kind == Boundary::SlipWall) {
            v.fx = f.area * flux[i].total.mx;
            v.fy = f.area * flux[i].total.my;
        }
    }
    const auto sum = reduce_block(v);
    if (!threadIdx.x) sums[blockIdx.x] = sum;
}
__global__ void finish_sample(const Moments* sums, Id count, Parameters p, const int* invalid,
                              const detail::Progress* cursor, Sample* dest) {
    Moments v{};
    for (Id i = threadIdx.x; i < count; i += width) v.add(sums[i]);
    const auto z = reduce_block(v);
    if (threadIdx.x) return;
    const double scale = .5 * p.reference.rho * p.reference.u * p.reference.u;
    Sample s{};
    s.cl = z.fy / scale;
    s.cd = z.fx / scale;
    s.objective = s.cd + 10. * (s.cl - .2) * (s.cl - .2) - z.correction;
    for (int k = 0; k < 4; ++k) s.residual = fmax(s.residual, sqrt(z.square[k] / z.area));
    s.bad = z.bad || (invalid && *invalid) || (cursor && cursor->failure) ||
            !isfinite(s.objective) || !isfinite(s.residual);
    *dest = s;
}
__global__ void initial_state(State* state, Id n, Parameters p) {
    const Id i = detail::index_1d();
    if (i < n) state[i] = conservative(p.reference, p.gas);
}
__global__ void convergence(const Sample* samples, unsigned n, double tolerance, int* flag) {
    double lo = DBL_MAX, hi = -DBL_MAX, ld = DBL_MAX, hd = -DBL_MAX;
    for (int i = 0; i < 3; ++i) {
        const auto& s = samples[i];
        if (n < 3 || s.bad || s.residual > tolerance) {
            *flag = 0;
            return;
        }
        lo = fmin(lo, s.cl);
        hi = fmax(hi, s.cl);
        ld = fmin(ld, s.cd);
        hd = fmax(hd, s.cd);
    }
    *flag = (hi - lo <= 1.e-4 && hd - ld <= 1.e-4);
}
// Poids de Lagrange sur trois points : même formule pour le stencil centré
// et les deux stencils unilatéraux à la frontière du domaine admissible.
__global__ void derivative(const Sample* pair, const Sample* base, const double* design,
                           double* gradient, unsigned j, double dh1, double dh2, int* retry) {
    if (pair[0].bad || pair[1].bad) {
        retry[j] = 1;
        return;
    }
    const double x = design[j], a = (x + dh1) - x, b = (x + dh2) - x;
    const double d = (-b / (a * (a - b))) * (pair[0].objective - base->objective) +
                     (-a / (b * (b - a))) * (pair[1].objective - base->objective);
    gradient[j] = d;
    retry[j] = !isfinite(d);
}
template <class T>
T scalar(const T* p) {
    T v;
    check(cudaMemcpy(&v, p, sizeof(T), cudaMemcpyDeviceToHost), "lecture indicateur");
    return v;
}
// Le visualiseur ne reçoit que la paroi et les repères, jamais le maillage volumique.
__global__ void export_profile(const detail::GeometryInput::Station* samples, unsigned count,
                               const double* x, const double* y, double* coords) {
    const Id i = detail::index_1d();
    if (i < count) {
        const auto v = samples[i];
        coords[2 * i] = x[v.left] + v.f * (x[v.right] - x[v.left]);
        coords[2 * i + 1] = y[v.left] + v.f * (y[v.right] - y[v.left]);
    }
}
struct Workspace {
    Buffer<Id> offsets, faces;
    Buffer<double> volume;
    Buffer<detail::Face> face;
    Grid original;
    detail::ResidentGeometry geometry;
    Grid g;
    Parameters p;
    Buffer<State> state, stage, r0, r;
    Buffer<Primitive> q;
    Buffer<Slope> slopes;
    Buffer<Flux> flux;
    Buffer<detail::Progress> cursor{1};
    Buffer<double> partial;
    Buffer<Moments> sums;
    Buffer<Sample> samples{3}, pair{2};
    Buffer<int> invalid{1}, ok{1}, retry;
    std::vector<int> failures;
    ResidentAdjoint adjoint;
    Workspace(Grid host, Parameters cfg, const detail::GeometryInput& input)
        : offsets(host.nc + 1, host.offsets),
          faces(host.offsets[host.nc], host.faces),
          volume(host.nc, host.volume),
          face(host.nf, host.face),
          original{host.nc, host.nf, offsets.get(), faces.get(), volume.get(), face.get()},
          geometry(input, original),
          g(geometry.grid()),
          p(cfg),
          state(g.nc),
          stage(g.nc),
          r0(g.nc),
          r(g.nc),
          q(g.nc),
          slopes(g.nc),
          flux(g.nf),
          partial(detail::blocks(g.nc)),
          sums(detail::blocks(g.nf)),
          retry(2 * input.controls_per_side),
          failures(2 * input.controls_per_side),
          adjoint(host) {}
    void measure(Sample* result, const double* lambda = nullptr) {
        auto* out = lambda ? r.get() : r0.get();
        evaluate(g, p, state.get(), q.get(), slopes.get(), flux.get(), out);
        const auto n = detail::blocks(g.nf);
        accumulate<<<n, width>>>(g, p, out, flux.get(), sums.get(), lambda ? r0.get() : nullptr,
                                 lambda);
        finish_sample<<<1, width>>>(sums.get(), n, p, invalid.get(), cursor.get(), result);
        check(cudaGetLastError(), "mesure des forces");
    }
    Sample* march(const Options& cfg, Record& record, Sink sink) {
        const auto start = Clock::now();
        check(cudaMemset(cursor.get(), 0, sizeof(detail::Progress)), "initialisation CFL");
        initial_state<<<detail::blocks(g.nc), detail::block>>>(state.get(), g.nc, p);
        unsigned count = 0;
        for (unsigned step = 0;;) {
            Sample* sample = samples.get() + count % 3;
            measure(sample);
            ++count;
            convergence<<<1, 1>>>(samples.get(), count, cfg.tolerance, ok.get());
            record.sample = scalar(sample);
            record.step = step;
            if (record.sample.bad) throw std::runtime_error("état CUDA hors domaine physique");
            sink.progress(sink.context, record.evaluation, step, record.sample);
            record.converged = scalar(ok.get()) != 0;
            if (record.converged || step == cfg.max_steps) {
                record.cfd_seconds = elapsed(start);
                return sample;
            }
            const unsigned last = step + std::min(cfg.sample_every, cfg.max_steps - step);
            for (; step < last; ++step)
                detail::launch_step(g, p, state.get(), stage.get(), q.get(), slopes.get(),
                                    flux.get(), partial.get(), cursor.get(), step);
        }
    }

    bool gradient(Lbfgs& opt, Sample* base, Record& rec) {
        const double scale = .5 * p.reference.rho * p.reference.u * p.reference.u;
        const auto stats =
            adjoint.solve(g, p, state.get(), 1. / scale, 20. * (rec.sample.cl - .2) / scale);
        rec.assembly_seconds = stats.assembly_seconds;
        rec.linear_seconds = stats.linear_seconds;
        rec.relative_residual = stats.relative_residual;
        rec.direction_error = stats.direction_error;
        rec.state_step = stats.step;
        rec.calls = stats.residual_calls;
        const auto start = Clock::now();
        const auto probe = [&](unsigned j, double a, double b) {
            geometry.update(opt.trial(), invalid.get(), static_cast<int>(j), a);
            measure(pair.get(), adjoint.lambda());
            geometry.update(opt.trial(), invalid.get(), static_cast<int>(j), b);
            measure(pair.get() + 1, adjoint.lambda());
            rec.shapes += 2;
            derivative<<<1, 1>>>(pair.get(), base, opt.trial(), opt.trial_gradient(), j, a, b,
                                 retry.get());
        };
        // Cas courant : tous les stencils sont centrés, un seul contrôle
        // global après les 2N évaluations à état figé, aucun champ rapatrié.
        constexpr double h = .002;
        for (unsigned i = 0; i < failures.size(); ++i) probe(i, h, -h);
        check(cudaMemcpy(failures.data(), retry.get(), failures.size() * sizeof(int),
                         cudaMemcpyDeviceToHost),
              "contrôle des perturbations");
        for (unsigned i = 0; i < failures.size(); ++i)
            if (failures[i]) {
                const double x = scalar(opt.trial() + i);
                const double sign = x <= .5 ? 1. : -1.;
                bool success = false;
                double dh = h;
                for (int j = 0; j <= 8 && !success; ++j, dh *= .5) {
                    if (j) {
                        probe(i, dh, -dh);
                        success = scalar(retry.get() + i) == 0;
                    }
                    for (int d = 0; d < 2 && !success; ++d) {
                        const double a = d == 0 ? sign * dh : -sign * dh;
                        probe(i, a, 2 * a);
                        success = scalar(retry.get() + i) == 0;
                    }
                }
                if (!success) {
                    rec.shape_seconds = elapsed(start);
                    return false;
                }
            }
        rec.shape_seconds = elapsed(start);
        return true;
    }
};
}  // namespace

const char* optimize(Grid host, Parameters params, const detail::GeometryInput& input,
                     const Options& options, Sink sink) {
    if (!options.max_steps || !options.sample_every || !options.iterations || !host.nc ||
        host.nf < host.nc || params.reference.v != 0 || !(params.reference.u > 0) ||
        !sink.progress || !sink.shape || !sink.record)
        throw std::invalid_argument("paramètres invalides pour la section CUDA");
    const auto start = Clock::now();
    const auto n = input.controls_per_side * 2;
    const auto weight = options.smoothing_lambda;
    if (!std::isfinite(weight) || weight < 0. || n == 0 || n > lbfgs_detail::capacity ||
        (weight > 0. && input.roughness_matrix.size() != n * n))
        throw std::invalid_argument("paramètres de lissage CUDA invalides");
    Workspace w(host, params, input);
    Buffer<double> matrix(weight > 0. ? n * n : 1,
                          weight > 0. ? input.roughness_matrix.data() : nullptr);
    Buffer<double> extra(n);
    Buffer<smoothing::Cost> cost(1);
    const auto factor = options.smooth_directions
                            ? smoothing_factor(input.roughness_matrix, n, weight)
                            : std::vector<double>{};
    Buffer<double> metric(factor.empty() ? 1 : factor.size(),
                          factor.empty() ? nullptr : factor.data());
    Lbfgs opt(static_cast<int>(n), static_cast<int>(options.iterations), 12, 1.e-4,
              factor.empty() ? nullptr : metric.get());
    std::vector<double> output(n);
    const auto count = static_cast<unsigned>(input.display.size());
    if (count <= n) throw std::invalid_argument("contour CUDA absent");
    Buffer<detail::GeometryInput::Station> stations(count, input.display.data());
    Buffer<double> coords(2 * count);
    std::vector<double> view(2 * count);
    for (unsigned id = 1; id <= 200; ++id) {
        Record rec{};
        rec.evaluation = id;
        w.geometry.update(opt.trial(), w.invalid.get());
        rec.geometry_error = scalar(w.invalid.get());
        Sample* base = nullptr;
        if (!rec.geometry_error) {
            check(
                cudaMemcpy(output.data(), opt.trial(), n * sizeof(double), cudaMemcpyDeviceToHost),
                "contrôles pour le visualiseur");
            export_profile<<<detail::blocks(count), detail::block>>>(
                stations.get(), count, w.geometry.x(), w.geometry.y(), coords.get());
            check(cudaMemcpy(view.data(), coords.get(), view.size() * sizeof(double),
                             cudaMemcpyDeviceToHost),
                  "contour de sortie");
            sink.shape(sink.context, id, output.data(), view.data(), count);
            base = w.march(options, rec, sink);
        }
        if (sink.snapshot && id == 1 && rec.converged) {
            std::vector<State> capture(host.nc);
            check(cudaMemcpy(capture.data(), w.state.get(), capture.size() * sizeof(State),
                             cudaMemcpyDeviceToHost),
                  "instantané de validation");
            sink.snapshot(sink.context, capture.data(), host.nc);
        }
        // Armijo et L-BFGS utilisent le coût total. La valeur de référence
        // pour les stencils de l'adjoint reste strictement aérodynamique.
        const double* value = base ? &base->objective : nullptr;
        rec.objective = rec.sample.objective;
        if (base && weight > 0.) {
            smoothing::evaluate<<<1, 256>>>(value, opt.trial(), matrix.get(), n, weight,
                                            extra.get(), cost.get());
            check(cudaGetLastError(), "coût de lissage");
            const auto v = scalar(cost.get());
            rec.objective = v.total;
            rec.roughness = v.roughness;
            rec.penalty = v.penalty;
            value = &cost.get()->total;
        }
        LbfgsReport report = opt.evaluate(value, rec.converged);
        if (report.status == LbfgsStatus::NeedGradient) {
            const bool valid = w.gradient(opt, base, rec);
            if (valid && weight > 0.) {
                smoothing::add_gradient<<<1, 256>>>(opt.trial_gradient(), extra.get(), n);
                check(cudaGetLastError(), "gradient de lissage");
            }
            report = opt.commit(valid);
            if (report.accepted) {
                check(cudaMemcpy(output.data(), opt.gradient(), n * sizeof(double),
                                 cudaMemcpyDeviceToHost),
                      "gradient pour le bilan");
            }
        }
        rec.accepted = report.accepted;
        rec.iteration = report.iteration;
        rec.projected_gradient = report.projected_gradient;
        rec.elapsed = elapsed(start);
        sink.record(sink.context, rec, rec.accepted ? output.data() : nullptr);
        switch (report.status) {
            case LbfgsStatus::NeedValue:
                break;
            case LbfgsStatus::MaximumIterations:
                return "maximum_iterations";
            case LbfgsStatus::LineSearchFailed:
                return "line_search_failed";
            case LbfgsStatus::ConvergedProjectedGradient:
                return "converged_projected_gradient";
            case LbfgsStatus::StagnatedStep:
                return "stagnated_step";
            case LbfgsStatus::InfeasibleInitial:
                return "non_converged";
            default:
                throw std::runtime_error("transition L-BFGS CUDA invalide");
        }
    }
    return "maximum_evaluations";
}
}  // namespace pde::volume::resident
