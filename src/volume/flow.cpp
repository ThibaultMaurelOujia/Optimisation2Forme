#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

#include "prepare.hpp"

namespace pde::volume {
using Clock = std::chrono::steady_clock;

Boundaries named_boundaries(const Mesh3d& mesh) {
    Boundaries result;
    for (auto [tag, name] : mesh.boundary_names) {
        if (tag == z_min_tag || tag == z_max_tag) {
            result.emplace(tag, Boundary::Symmetry);
            continue;
        }
        for (auto& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (name == "airfoil" || name == "wall")
            result.emplace(tag, Boundary::NoSlipWall);
        else if (name == "farfield")
            result.emplace(tag, Boundary::Farfield);
        else if (name == "outlet")
            result.emplace(tag, Boundary::Extrapolation);
        else if (name == "inlet")
            result.emplace(tag, Boundary::Inlet);
        else if (name == "symmetry")
            result.emplace(tag, Boundary::Symmetry);
        else if (name == "slipwall")
            result.emplace(tag, Boundary::SlipWall);
        else
            throw std::invalid_argument("frontière 3D inconnue : " + name);
    }
    return result;
}

detail::Prepared::Prepared(const Mesh3d& m, const Boundaries& bc, const Settings& cfg,
                           std::span<const State> initial, Index steps)
    : params{cfg.gas, cfg.reference, cfg.cfl, cfg.reconstruct} {
    m.validate();
    if (initial.size() != m.cell_count() || steps == 0 || !valid(cfg.gas) ||
        !valid(cfg.reference) || !(cfg.cfl > 0 && cfg.cfl <= 1))
        throw std::invalid_argument("configuration de la marche 3D invalide");
    if (!std::isfinite(cfg.stationary_length) || cfg.stationary_length < 0.)
        throw std::invalid_argument("longueur de régularisation invalide");
    if (cfg.stationary_length > 0.) {
        if (m.layers != 1 || !cfg.reconstruct)
            throw std::invalid_argument("régularisation réservée à la reconstruction monocouche");
        // h = sqrt(V/profondeur), epsilon² = (3 h/L)^3 échelle².
        const double factor = 3.0 / (cfg.stationary_length * std::sqrt(m.depth));
        const double k = factor * factor * factor;
        const double a = sound_speed(cfg.reference, cfg.gas);
        params.density_weight = k * cfg.reference.rho * cfg.reference.rho;
        params.speed_weight = k * a * a;
        params.pressure_weight = k * cfg.reference.p * cfg.reference.p;
        if (!(params.density_weight > 0 && params.speed_weight > 0 && params.pressure_weight > 0 &&
              std::isfinite(params.density_weight) && std::isfinite(params.speed_weight) &&
              std::isfinite(params.pressure_weight)))
            throw std::invalid_argument("échelle du limiteur stationnaire non représentable");
    }
    for (const State s : initial) {
        if (!valid(primitive(s, cfg.gas))) throw std::invalid_argument("état initial 3D invalide");
    }
    faces.reserve(m.face_count());
    for (Index f = 0; f < m.face_count(); ++f) {
        const Index i = m.face_owner[f], j = m.face_neighbour[f];
        const Vec a{m.face_x[f] - m.cell_x[i], m.face_y[f] - m.cell_y[i],
                    m.face_z[f] - m.cell_z[i]};
        const Vec n{m.face_normal_x[f], m.face_normal_y[f], m.face_normal_z[f]};
        Boundary kind = Boundary::Interior;
        Vec d{};
        if (j == invalid_index) {
            const auto tag = m.face_boundary_tag[f];
            const auto entry = bc.find(tag);
            if (entry == bc.end() || entry->second == Boundary::Interior ||
                entry->second > Boundary::Extrapolation)
                throw std::invalid_argument("condition absente ou invalide sur le bord " +
                                            std::to_string(tag));
            kind = entry->second;
            d = {2 * a.x, 2 * a.y, 2 * a.z};
        } else {
            d = {m.cell_x[j] - m.cell_x[i], m.cell_y[j] - m.cell_y[i], m.cell_z[j] - m.cell_z[i]};
        }
        if (!(flux_detail::dot(n, d) > 0))
            throw std::invalid_argument("distance projetée non positive");
        faces.push_back({i, j, kind, m.face_area[f], n, d, a});
    }
}
detail::Grid detail::Prepared::grid(const Mesh3d& m) const {
    return {static_cast<Index>(m.cell_count()),
            static_cast<Index>(m.face_count()),
            m.cell_face_offsets.data(),
            m.cell_faces.data(),
            m.cell_volume.data(),
            faces.data()};
}

Solution solve_cpu(const Mesh3d& mesh, const Boundaries& bc, const Settings& settings,
                   std::span<const State> initial, Index steps, Index sample_every,
                   const SampleObserver& observe) {
    if (observe && !sample_every) throw std::invalid_argument("période d'échantillonnage 3D nulle");
    const auto start = Clock::now();
    const detail::Prepared prep(mesh, bc, settings, initial, steps);
    const auto g = prep.grid(mesh);
    const auto p = prep.params;
    Solution out;
    out.cells.assign(initial.begin(), initial.end());
    std::vector<State> stage(g.nc);
    std::vector<Primitive> q(g.nc);
    std::vector<detail::Slope> slopes(g.nc);
    std::vector<Flux> flux(g.nf);
    const auto loop_start = Clock::now();
    for (Index step = 0; step < steps; ++step) {
        double dt = DBL_MAX;
        for (int pass = 0; pass < 2; ++pass) {
            const bool last = pass == 1;
            const auto* input = last ? stage.data() : out.cells.data();
            auto* target = last ? out.cells.data() : stage.data();
            int bad = 0;
#if PDE_HAS_OPENMP
#pragma omp parallel
#endif
            {
#if PDE_HAS_OPENMP
#pragma omp for schedule(static)
#endif
                for (Index i = 0; i < g.nc; ++i) q[i] = primitive(input[i], p.gas);
#if PDE_HAS_OPENMP
#pragma omp for schedule(static)
#endif
                for (Index i = 0; i < g.nc; ++i) slopes[i] = detail::slope(g, i, q.data(), p);
#if PDE_HAS_OPENMP
#pragma omp for schedule(static)
#endif
                for (Index f = 0; f < g.nf; ++f)
                    flux[f] = detail::evaluate(g.face[f], q.data(), slopes.data(), p);
                if (!last) {
#if PDE_HAS_OPENMP
#pragma omp for reduction(min : dt) reduction(| : bad) schedule(static)
#endif
                    for (Index i = 0; i < g.nc; ++i) {
                        const double h = detail::local_step(g, i, flux.data(), p.cfl);
                        if (!(h > 0 && std::isfinite(h))) bad = 1;
                        dt = std::min(dt, h);
                    }
                }
#if PDE_HAS_OPENMP
#pragma omp for reduction(| : bad) schedule(static)
#endif
                for (Index i = 0; i < g.nc; ++i) {
                    const auto s =
                        detail::advance(g, i, flux.data(), dt, out.cells[i], input[i], last);
                    if (!valid(primitive(s, p.gas))) bad = 1;
                    target[i] = s;
                }
            }
            if (bad)
                throw std::runtime_error("CFL ou état invalide, pas 3D " +
                                         std::to_string(step + 1));
        }
        out.time += dt;
        const Index accepted = step + 1;
        if (observe && (accepted == steps || accepted % sample_every == 0) &&
            observe(accepted, out.time, out.cells))
            break;
    }
    const auto end = Clock::now();
    out.seconds = std::chrono::duration<double>(end - loop_start).count();
    out.total_seconds = std::chrono::duration<double>(end - start).count();
    return out;
}

Vec wall_force(const Mesh3d& mesh, const Boundaries& bc, const Settings& settings,
               std::span<const State> cells) {
    const detail::Prepared prep(mesh, bc, settings, cells, 1);
    const auto g = prep.grid(mesh);
    std::vector<Primitive> q(g.nc);
    std::vector<detail::Slope> slopes(g.nc);
    for (Index i = 0; i < g.nc; ++i) q[i] = primitive(cells[i], settings.gas);
    for (Index i = 0; i < g.nc; ++i) slopes[i] = detail::slope(g, i, q.data(), prep.params);
    Vec result{};
    for (const auto& f : prep.faces) {
        if (f.kind != Boundary::NoSlipWall && f.kind != Boundary::SlipWall) continue;
        const auto flux = detail::evaluate(f, q.data(), slopes.data(), prep.params).total;
        result.x += f.area * flux.mx;
        result.y += f.area * flux.my;
        result.z += f.area * flux.mz;
    }
    if (!std::isfinite(result.x) || !std::isfinite(result.y) || !std::isfinite(result.z))
        throw std::runtime_error("effort 3D non fini");
    return result;
}

}  // namespace pde::volume
