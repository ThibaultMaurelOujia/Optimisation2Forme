#pragma once

#include <cstdint>

#include "pde/volume/flux.hpp"

// Arithmétique commune de l'opérateur. Aucun objet propriétaire dans les vues.
namespace pde::volume::detail {

using Id = std::uint32_t;
struct Face {
    Id owner, other;
    Boundary kind;
    double area;
    Vec n, delta, offset;  // centre droit - gauche, puis face - gauche
};
struct Grid {
    Id nc, nf;
    const Id* offsets;
    const Id* faces;
    const double* volume;
    const Face* face;
};
struct Parameters {
    Gas gas;
    Primitive reference;
    double cfl;
    bool reconstruct;
    // Si non nuls, coefficients de régularisation des cinq primitives,
    // multipliés ensuite par V^(3/2) pour obtenir epsilon².
    double density_weight{}, speed_weight{}, pressure_weight{};
};

struct Slope {
    Gradient grad;
    Primitive limiter;
};

PDE_VOLUME_HD inline Primitive neighbour(const Face& f, Id i, const Primitive* q, Parameters p) {
    if (f.kind != Boundary::Interior) {
        return ghost(f.kind, q[i], p.reference, f.n, p.gas);
    }
    return q[i == f.owner ? f.other : f.owner];
}

PDE_VOLUME_HD inline Vec offset(const Face& f, Id i) {
    return i == f.owner ? f.offset : flux_detail::scaled_add(f.offset, f.delta, -1.0);
}

PDE_VOLUME_HD inline double limit(double current, double increment, double low, double high,
                                  double eps2) {
    if (increment == 0.0) return current;
    const double allowed = increment > 0 ? high : low;
    if (eps2 == 0.) return ::fmin(current, allowed / increment);
    // Limiteur de Venkatakrishnan. Les incréments sont de même signe.
    const double a2 = allowed * allowed + eps2;
    const double product = allowed * increment;
    return ::fmin(current, (a2 + 2. * product) / (a2 + product + 2. * increment * increment));
}

// Green-Gauss soustrait la valeur centrale pour annuler exactement un champ
// uniforme. Le limiteur multidimensionnel ne modifie pas les gradients visqueux.
PDE_VOLUME_HD inline Slope slope(Grid m, Id i, const Primitive* q, Parameters p) {
    const Primitive a = q[i];
    Gradient g{};
    Primitive lo{}, hi{};
    for (Id k = m.offsets[i]; k < m.offsets[i + 1]; ++k) {
        const Face& f = m.face[m.faces[k]];
        Primitive b = neighbour(f, i, q, p);
        Primitive d{b.rho - a.rho, b.u - a.u, b.v - a.v, b.w - a.w, b.p - a.p};
        const double weight = (f.owner == i ? 0.5 : -0.5) * f.area / m.volume[i];
        accumulate_gradient(g, d, f.n, weight);
        lo = {::fmin(lo.rho, d.rho), ::fmin(lo.u, d.u), ::fmin(lo.v, d.v), ::fmin(lo.w, d.w),
              ::fmin(lo.p, d.p)};
        hi = {::fmax(hi.rho, d.rho), ::fmax(hi.u, d.u), ::fmax(hi.v, d.v), ::fmax(hi.w, d.w),
              ::fmax(hi.p, d.p)};
    }
    Primitive l{1, 1, 1, 1, 1};
    if (p.reconstruct) {
        using flux_detail::dot;
        const double v = m.volume[i];
        const double weight = p.density_weight > 0 ? v * ::sqrt(v) : 0.;
        const double e_rho = weight * p.density_weight;
        const double e_speed = weight * p.speed_weight;
        const double e_p = weight * p.pressure_weight;
        for (Id k = m.offsets[i]; k < m.offsets[i + 1]; ++k) {
            Vec d = offset(m.face[m.faces[k]], i);
            l = {limit(l.rho, dot(g.rho, d), lo.rho, hi.rho, e_rho),
                 limit(l.u, dot(g.u, d), lo.u, hi.u, e_speed),
                 limit(l.v, dot(g.v, d), lo.v, hi.v, e_speed),
                 limit(l.w, dot(g.w, d), lo.w, hi.w, e_speed),
                 limit(l.p, dot(g.p, d), lo.p, hi.p, e_p)};
        }
    }
    return {g, l};
}

PDE_VOLUME_HD inline Primitive trace(Primitive a, const Slope& s, Vec d) {
    using flux_detail::dot;
    const auto& g = s.grad;
    const auto& l = s.limiter;
    return {a.rho + l.rho * dot(g.rho, d), a.u + l.u * dot(g.u, d), a.v + l.v * dot(g.v, d),
            a.w + l.w * dot(g.w, d), a.p + l.p * dot(g.p, d)};
}

PDE_VOLUME_HD inline Flux evaluate(const Face& f, const Primitive* q, const Slope* s,
                                   Parameters p) {
    const Id i = f.owner;
    const bool internal = f.kind == Boundary::Interior;
    const Id j = internal ? f.other : i;
    const Primitive b = neighbour(f, i, q, p);
    const Primitive left = p.reconstruct ? trace(q[i], s[i], f.offset) : q[i];
    const Primitive right = !p.reconstruct
                                ? b
                                : (internal ? trace(q[j], s[j], offset(f, j))
                                            : ghost(f.kind, left, p.reference, f.n, p.gas));
    return face_flux_reconstructed(f.kind, q[i], b, s[i].grad, s[j].grad, f.n, f.delta, p.gas, left,
                                   right);
}

// Chaque flux est calculé une fois. Le rassemblement en ordre CSR évite
// toute addition atomique dans les résidus.
PDE_VOLUME_HD inline double local_step(Grid m, Id i, const Flux* flux, double cfl) {
    double sum = 0;
    for (Id k = m.offsets[i]; k < m.offsets[i + 1]; ++k) {
        const Id face = m.faces[k];
        sum += m.face[face].area * flux[face].lambda;
    }
    return cfl * m.volume[i] / sum;
}

PDE_VOLUME_HD inline State integrated_residual(Grid m, Id i, const Flux* flux) {
    State r{};
    for (Id k = m.offsets[i]; k < m.offsets[i + 1]; ++k) {
        const Id face = m.faces[k];
        const Face& f = m.face[face];
        const State v = flux[face].total;
        const double sign = f.owner == i ? -f.area : f.area;
        r.rho += sign * v.rho;
        r.mx += sign * v.mx;
        r.my += sign * v.my;
        r.mz += sign * v.mz;
        r.energy += sign * v.energy;
    }
    return r;
}

PDE_VOLUME_HD inline State advance(Grid m, Id i, const Flux* flux, double dt, State base,
                                   State input, bool last) {
    const State r = integrated_residual(m, i, flux);
    const double a = dt / m.volume[i];
    State e{input.rho + a * r.rho, input.mx + a * r.mx, input.my + a * r.my, input.mz + a * r.mz,
            input.energy + a * r.energy};
    if (!last) return e;
    return {0.5 * (base.rho + e.rho), 0.5 * (base.mx + e.mx), 0.5 * (base.my + e.my),
            0.5 * (base.mz + e.mz), 0.5 * (base.energy + e.energy)};
}

}  // namespace pde::volume::detail
