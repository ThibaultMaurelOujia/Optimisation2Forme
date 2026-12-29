#include "volume_section.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "prepare.hpp"

namespace pde::app {
namespace {
namespace kernel = volume::detail;

volume::Settings section_settings(IdealGas gas, TransportProperties transport, PrimitiveState ref,
                                  double length) {
    gas.validate();
    transport.validate();
    static_cast<void>(primitive_to_conservative(ref, gas));
    volume::Settings cfg;
    cfg.stationary_length = length;
    cfg.gas = {gas.heat_capacity_ratio, gas.gas_constant, transport.dynamic_viscosity,
               transport.prandtl_number};
    cfg.reference = {ref.density, ref.velocity_x, ref.velocity_y, 0.0, ref.pressure};
    return cfg;
}

void canonicalize(std::vector<Index>& indices) {
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
}

// Une pente de Green-Gauss et son limiteur ne lisent que la cellule et
// ses voisines immédiates. Les fantômes n'ajoutent aucune inconnue.
std::vector<Index> neighbourhood(const Mesh3d& mesh, Index i) {
    std::vector<Index> result{i};
    for (const auto f : mesh.faces_of_cell(i)) {
        const Index other = mesh.face_owner[f] == i ? mesh.face_neighbour[f] : mesh.face_owner[f];
        if (other != invalid_index) result.push_back(other);
    }
    canonicalize(result);
    return result;
}
}  // namespace

struct VolumeSectionOperator::Workspace {
    IdealGas gas;
    Mesh3d mesh;
    volume::Settings settings;
    volume::Boundaries boundaries;
    kernel::Prepared prepared;
    std::vector<volume::Primitive> q;
    std::vector<kernel::Slope> slopes;
    std::vector<volume::Flux> flux;
    std::vector<Index> walls;

    Workspace(const Mesh2d& section, IdealGas air, TransportProperties transport,
              PrimitiveState ref, double length)
        : gas(air),
          mesh(extrude_mesh(section, 1U, 1.0)),
          settings(section_settings(air, transport, ref, length)),
          boundaries(volume::named_boundaries(mesh)),
          prepared(mesh, boundaries, settings,
                   std::vector<volume::State>(
                       mesh.cell_count(), volume::conservative(settings.reference, settings.gas)),
                   1U),
          q(mesh.cell_count()),
          slopes(mesh.cell_count()),
          flux(mesh.face_count()) {
        for (Index f = 0; f < mesh.faces_per_layer; ++f) {
            const auto kind = prepared.faces[f].kind;
            if (kind == volume::Boundary::NoSlipWall || kind == volume::Boundary::SlipWall)
                walls.push_back(f);
        }
    }

    void convert(const Field2d& state) {
        if (state.size() != q.size())
            throw std::invalid_argument("taille d'état monocouche invalide");
        for (Index i = 0; i < q.size(); ++i) {
            q[i] = volume::primitive({state(0, i), state(1, i), state(2, i), 0.0, state(3, i)},
                                     settings.gas);
            if (!volume::valid(q[i])) throw std::runtime_error("état monocouche non physique");
        }
    }

    std::vector<Index> selected_walls(std::span<const std::int32_t> tags) const {
        if (tags.empty() && !walls.empty()) return walls;
        std::vector<Index> result;
        for (const Index f : walls) {
            if (std::find(tags.begin(), tags.end(), mesh.face_boundary_tag[f]) != tags.end())
                result.push_back(f);
        }
        if (result.empty())
            throw std::invalid_argument("la sélection ne contient aucune face de paroi");
        return result;
    }
};

VolumeSectionOperator::VolumeSectionOperator(const Mesh2d& section, IdealGas gas,
                                             TransportProperties transport, PrimitiveState ref,
                                             double length)
    : work_(std::make_unique<Workspace>(section, gas, transport, ref, length)) {}
VolumeSectionOperator::~VolumeSectionOperator() = default;
VolumeSectionOperator::VolumeSectionOperator(VolumeSectionOperator&&) noexcept = default;
VolumeSectionOperator& VolumeSectionOperator::operator=(VolumeSectionOperator&&) noexcept = default;
const Mesh3d& VolumeSectionOperator::mesh() const noexcept { return work_->mesh; }
const volume::Settings& VolumeSectionOperator::settings() const noexcept { return work_->settings; }
const volume::Boundaries& VolumeSectionOperator::boundaries() const noexcept {
    return work_->boundaries;
}

void VolumeSectionOperator::compute(const Field2d& solution, Field2d& residual) {
    auto& w = *work_;
    const auto g = w.prepared.grid(w.mesh);
    if (residual.size() != g.nc)
        throw std::invalid_argument("taille du résidu monocouche invalide");
    w.convert(solution);
    const auto p = w.prepared.params;
    int bad = 0;
#if PDE_HAS_OPENMP
#pragma omp parallel if (g.nc >= 512)
#endif
    {
#if PDE_HAS_OPENMP
#pragma omp for schedule(static)
#endif
        for (Index i = 0; i < g.nc; ++i) w.slopes[i] = kernel::slope(g, i, w.q.data(), p);
#if PDE_HAS_OPENMP
#pragma omp for schedule(static)
#endif
        for (Index f = 0; f < g.nf; ++f)
            w.flux[f] = kernel::evaluate(g.face[f], w.q.data(), w.slopes.data(), p);
#if PDE_HAS_OPENMP
#pragma omp for schedule(static) reduction(| : bad)
#endif
        for (Index i = 0; i < g.nc; ++i) {
            const auto r = kernel::integrated_residual(g, i, w.flux.data());
            if (r.mz != 0.0 || !std::isfinite(r.rho) || !std::isfinite(r.mx) ||
                !std::isfinite(r.my) || !std::isfinite(r.energy))
                bad = 1;
            residual.set_value(i, {r.rho, r.mx, r.my, r.energy});
        }
    }
    if (bad) throw std::runtime_error("résidu volumique non fini ou hors du plan de symétrie");
}

std::vector<WallFaceLoad> VolumeSectionOperator::compute_wall_face_loads(
    const Field2d& solution, std::span<const std::int32_t> boundary_tags) {
    auto& w = *work_;
    const auto selection = w.selected_walls(boundary_tags);
    const auto g = w.prepared.grid(w.mesh);
    const auto p = w.prepared.params;
    auto inviscid = p;
    inviscid.gas.mu = 0;
    w.convert(solution);
    std::vector<WallFaceLoad> result;
    result.reserve(selection.size());
    for (const Index f : selection) {
        const auto& face = g.face[f];
        // Au bord la face utilise deux fois la reconstruction du propriétaire.
        w.slopes[face.owner] = kernel::slope(g, face.owner, w.q.data(), p);
        const auto total = kernel::evaluate(face, w.q.data(), w.slopes.data(), p).total;
        const auto pressure = kernel::evaluate(face, w.q.data(), w.slopes.data(), inviscid).total;
        if (!std::isfinite(total.mx) || !std::isfinite(total.my) || !std::isfinite(pressure.mx) ||
            !std::isfinite(pressure.my))
            throw std::runtime_error("charge monocouche non finie");
        const Vec2 a{face.area * pressure.mx, face.area * pressure.my};
        const Vec2 b{face.area * total.mx, face.area * total.my};
        result.push_back({f, w.mesh.face_boundary_tag[f], a, b - a});
    }
    return result;
}

AerodynamicLoads VolumeSectionOperator::compute_aerodynamic_loads(
    const Field2d& solution, const AerodynamicReference& reference,
    std::span<const std::int32_t> boundary_tags) {
    const auto loads = compute_wall_face_loads(solution, boundary_tags);
    Vec2 pressure{}, viscous{};
    for (const auto& item : loads) {
        pressure = pressure + item.pressure_force;
        viscous = viscous + item.viscous_force;
    }
    return make_aerodynamic_loads(pressure, viscous, reference, work_->gas, loads.size());
}

std::vector<std::vector<Index>> VolumeSectionOperator::residual_state_stencil() const {
    // Une face intérieure lit les deux pentes, soit deux sauts au maximum.
    const auto count = mesh().cell_count();
    std::vector<std::vector<Index>> one_hop(count), stencil(count);
    for (Index i = 0; i < count; ++i) one_hop[i] = neighbourhood(mesh(), i);
    for (Index i = 0; i < count; ++i) {
        for (const auto j : one_hop[i])
            stencil[i].insert(stencil[i].end(), one_hop[j].begin(), one_hop[j].end());
        canonicalize(stencil[i]);
    }
    return stencil;
}

std::vector<std::vector<Index>> VolumeSectionOperator::aerodynamic_face_state_stencils(
    std::span<const std::int32_t> boundary_tags) const {
    std::vector<std::vector<Index>> result;
    for (const Index f : work_->selected_walls(boundary_tags))
        result.push_back(neighbourhood(mesh(), mesh().face_owner[f]));
    return result;
}

}  // namespace pde::app
