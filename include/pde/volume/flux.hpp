#pragma once

#include <cfloat>
#include <cmath>

// Noyau sans allocation ni exception, partagé par les boucles de faces.
#if defined(__CUDACC__)
#define PDE_VOLUME_HD __host__ __device__
#else
#define PDE_VOLUME_HD
#endif

namespace pde::volume {

struct Vec {
    double x, y, z;
};

struct State {
    double rho, mx, my, mz, energy;
};

struct Primitive {
    double rho, u, v, w, p;
};

struct Gas {
    double gamma = 1.4;
    double R = 287.05;
    double mu = 0.0;
    double prandtl = 0.72;
};

struct Gradient {
    Vec rho, u, v, w, p;
};

enum class Boundary : unsigned char {
    Interior,
    Symmetry,
    SlipWall,
    NoSlipWall,
    Farfield,
    Inlet,
    Extrapolation
};

struct Flux {
    State total;    // Par unité d'aire, normale sortant du propriétaire.
    double lambda;  // Vitesse spectrale avec diffusion.
};

namespace flux_detail {
PDE_VOLUME_HD inline bool finite(double value) { return value >= -DBL_MAX && value <= DBL_MAX; }

PDE_VOLUME_HD inline double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

PDE_VOLUME_HD inline double normal_velocity(Primitive q, Vec n) {
    return q.u * n.x + q.v * n.y + q.w * n.z;
}

PDE_VOLUME_HD inline Vec scaled_add(Vec a, Vec b, double scale) {
    return {a.x + scale * b.x, a.y + scale * b.y, a.z + scale * b.z};
}

PDE_VOLUME_HD inline bool same(Primitive a, Primitive b) {
    return a.rho == b.rho && a.u == b.u && a.v == b.v && a.w == b.w && a.p == b.p;
}

PDE_VOLUME_HD inline Flux invalid_flux() { return {{NAN, NAN, NAN, NAN, NAN}, NAN}; }
}  // namespace flux_detail

PDE_VOLUME_HD inline bool valid(Gas gas) {
    return gas.gamma > 1.0 && gas.R > 0.0 && gas.mu >= 0.0 && gas.prandtl > 0.0 &&
           flux_detail::finite(gas.gamma) && flux_detail::finite(gas.R) &&
           flux_detail::finite(gas.mu) && flux_detail::finite(gas.prandtl);
}

PDE_VOLUME_HD inline bool valid(Primitive q) {
    return q.rho > 0.0 && q.p > 0.0 && flux_detail::finite(q.rho) && flux_detail::finite(q.p) &&
           flux_detail::finite(q.u) && flux_detail::finite(q.v) && flux_detail::finite(q.w);
}

PDE_VOLUME_HD inline State conservative(Primitive q, Gas gas) {
    const double kinetic = 0.5 * q.rho * (q.u * q.u + q.v * q.v + q.w * q.w);
    return {q.rho, q.rho * q.u, q.rho * q.v, q.rho * q.w, q.p / (gas.gamma - 1.0) + kinetic};
}

PDE_VOLUME_HD inline Primitive primitive(State s, Gas gas) {
    if (!(s.rho > 0.0)) {
        return {};
    }
    const double u = s.mx / s.rho;
    const double v = s.my / s.rho;
    const double w = s.mz / s.rho;
    const double kinetic = 0.5 * s.rho * (u * u + v * v + w * w);
    return {s.rho, u, v, w, (gas.gamma - 1.0) * (s.energy - kinetic)};
}

PDE_VOLUME_HD inline double sound_speed(Primitive q, Gas gas) {
    return ::sqrt(gas.gamma * q.p / q.rho);
}

PDE_VOLUME_HD inline Primitive average(Primitive a, Primitive b) {
    return {0.5 * (a.rho + b.rho), 0.5 * (a.u + b.u), 0.5 * (a.v + b.v), 0.5 * (a.w + b.w),
            0.5 * (a.p + b.p)};
}

PDE_VOLUME_HD inline void accumulate_gradient(Gradient& g, Primitive value, Vec outward,
                                              double area_over_volume) {
    g.rho = flux_detail::scaled_add(g.rho, outward, area_over_volume * value.rho);
    g.u = flux_detail::scaled_add(g.u, outward, area_over_volume * value.u);
    g.v = flux_detail::scaled_add(g.v, outward, area_over_volume * value.v);
    g.w = flux_detail::scaled_add(g.w, outward, area_over_volume * value.w);
    g.p = flux_detail::scaled_add(g.p, outward, area_over_volume * value.p);
}

// État en vis-à-vis pour le flux et la moyenne de Green–Gauss.
// Une condition impossible renvoie une primitive invalide, sans plancher.
PDE_VOLUME_HD inline Primitive ghost(Boundary kind, Primitive a, Primitive ref, Vec n, Gas gas) {
    using namespace flux_detail;
    const double un = normal_velocity(a, n);
    switch (kind) {
        case Boundary::Inlet:
            return ref;
        case Boundary::Extrapolation:
            return a;
        case Boundary::NoSlipWall:
            return {a.rho, -a.u, -a.v, -a.w, a.p};
        case Boundary::Symmetry:
        case Boundary::SlipWall:
            return {a.rho, a.u - 2.0 * un * n.x, a.v - 2.0 * un * n.y, a.w - 2.0 * un * n.z, a.p};
        case Boundary::Farfield:
            break;
        default:
            return {};
    }

    const double sound = sound_speed(a, gas);
    if (un >= sound || same(a, ref)) {
        return a;
    }
    if (un <= -sound) {
        return ref;
    }
    const double gm = gas.gamma - 1.0;
    const double outgoing = un + 2.0 * sound / gm;
    const double incoming = normal_velocity(ref, n) - 2.0 * sound_speed(ref, gas) / gm;
    const double ub = 0.5 * (outgoing + incoming);
    const double ab = 0.25 * gm * (outgoing - incoming);
    if (!(ab > 0.0)) {
        return {};
    }
    // Le signe reconstruit décide de l'origine de l'entropie et des deux
    // composantes tangentielles de vitesse.
    const Primitive source = ub < 0.0 ? ref : a;
    const double entropy = source.p / ::pow(source.rho, gas.gamma);
    const double rho = ::pow(ab * ab / (gas.gamma * entropy), 1.0 / gm);
    const double jump = ub - normal_velocity(source, n);
    return {rho, source.u + jump * n.x, source.v + jump * n.y, source.w + jump * n.z,
            entropy * ::pow(rho, gas.gamma)};
}

namespace flux_detail {

PDE_VOLUME_HD inline State euler(Primitive q, State s, Vec n, double un) {
    return {s.rho * un, s.mx * un + q.p * n.x, s.my * un + q.p * n.y, s.mz * un + q.p * n.z,
            (s.energy + q.p) * un};
}

PDE_VOLUME_HD inline State jump_flux(State f, State a, State b, double speed) {
    return {f.rho + speed * (b.rho - a.rho), f.mx + speed * (b.mx - a.mx),
            f.my + speed * (b.my - a.my), f.mz + speed * (b.mz - a.mz),
            f.energy + speed * (b.energy - a.energy)};
}

PDE_VOLUME_HD inline State rusanov(State fa, State fb, State a, State b, double radius) {
    const State mean{0.5 * (fa.rho + fb.rho), 0.5 * (fa.mx + fb.mx), 0.5 * (fa.my + fb.my),
                     0.5 * (fa.mz + fb.mz), 0.5 * (fa.energy + fb.energy)};
    return jump_flux(mean, a, b, -0.5 * radius);
}

// HLLC avec vitesses de Davis. Le repli Rusanov est symétrique en cas de
// dénominateur singulier ou d'état étoile non physique.
PDE_VOLUME_HD inline State hllc(Primitive a, Primitive b, Vec n, Gas gas, double ua, double ub,
                                double ca, double cb, double radius) {
    const State sa = conservative(a, gas);
    const State fa = euler(a, sa, n, ua);
    const double sl = ::fmin(ua - ca, ub - cb);
    if (sl >= 0.0 || same(a, b)) {
        return fa;
    }
    const State sb = conservative(b, gas);
    const State fb = euler(b, sb, n, ub);
    const double sr = ::fmax(ua + ca, ub + cb);
    if (sr <= 0.0) {
        return fb;
    }
    const double wa = a.rho * (sl - ua);
    const double wb = b.rho * (sr - ub);
    const double scale = a.rho * (::fabs(sl) + ::fabs(ua)) + b.rho * (::fabs(sr) + ::fabs(ub));
    if (::fabs(wa - wb) <= 1.0e-14 * ::fmax(1.0, scale)) {
        return rusanov(fa, fb, sa, sb, radius);
    }
    const double contact = (b.p - a.p + ua * wa - ub * wb) / (wa - wb);
    const bool left = contact >= 0.0;
    const double speed = left ? sl : sr;
    const double mass = left ? wa : wb;
    if (::fabs(speed - contact) <= 1.0e-14 || mass == 0.0) {
        return rusanov(fa, fb, sa, sb, radius);
    }
    const Primitive q = left ? a : b;
    const State s = left ? sa : sb;
    const double rho = mass / (speed - contact);
    const double du = contact - (left ? ua : ub);
    const State star{rho, rho * (q.u + du * n.x), rho * (q.v + du * n.y), rho * (q.w + du * n.z),
                     rho * (s.energy / q.rho + du * (contact + q.p / mass))};
    const State result = jump_flux(left ? fa : fb, s, star, speed);
    if (!valid(primitive(star, gas)) || !finite(result.rho) || !finite(result.mx) ||
        !finite(result.my) || !finite(result.mz) || !finite(result.energy)) {
        return rusanov(fa, fb, sa, sb, radius);
    }
    return result;
}

PDE_VOLUME_HD inline Vec corrected(Vec a, Vec b, double jump, Vec d, double inverse_square) {
    const Vec mean{0.5 * (a.x + b.x), 0.5 * (a.y + b.y), 0.5 * (a.z + b.z)};
    return scaled_add(mean, d, (jump - dot(mean, d)) * inverse_square);
}

PDE_VOLUME_HD inline Vec temperature_gradient(Primitive q, const Gradient& g, Gas gas) {
    const double factor = 1.0 / (gas.R * q.rho * q.rho);
    return {(q.rho * g.p.x - q.p * g.rho.x) * factor, (q.rho * g.p.y - q.p * g.rho.y) * factor,
            (q.rho * g.p.z - q.p * g.rho.z) * factor};
}

PDE_VOLUME_HD inline Vec traction(Vec u, Vec v, Vec w, Vec n, double mu) {
    const double trace = (2.0 / 3.0) * (u.x + v.y + w.z);
    const double xy = u.y + v.x;
    const double xz = u.z + w.x;
    const double yz = v.z + w.y;
    return {mu * ((2.0 * u.x - trace) * n.x + xy * n.y + xz * n.z),
            mu * (xy * n.x + (2.0 * v.y - trace) * n.y + yz * n.z),
            mu * (xz * n.x + yz * n.y + (2.0 * w.z - trace) * n.z)};
}
}  // namespace flux_detail

// a et b sont centrés. Les traces qa et qb ne modifient que le flux
// convectif et la vitesse du travail visqueux. d va du centre gauche
// au centre droit (au bord, prolonger le segment centre-face d'un facteur 2).
PDE_VOLUME_HD inline Flux face_flux_reconstructed(Boundary kind, Primitive a, Primitive b,
                                                  const Gradient& ga, const Gradient& gb, Vec n,
                                                  Vec d, Gas gas, Primitive qa, Primitive qb) {
    using namespace flux_detail;
    if (!valid(qa) || !valid(qb) || !valid(a) || !valid(b) || kind > Boundary::Extrapolation) {
        return invalid_flux();
    }
    const double ua = normal_velocity(qa, n);
    const double ub = normal_velocity(qb, n);
    const double ca = sound_speed(qa, gas);
    const double cb = sound_speed(qb, gas);
    const double wave = ::fmax(::fabs(ua) + ca, ::fabs(ub) + cb);
    const bool mirror = kind == Boundary::Symmetry || kind == Boundary::SlipWall;
    const bool wall = mirror || kind == Boundary::NoSlipWall;
    const State convective = wall ? State{0.0, qa.p * n.x, qa.p * n.y, qa.p * n.z, 0.0}
                                  : hllc(qa, qb, n, gas, ua, ub, ca, cb, wave);
    if (gas.mu == 0.0) {
        return {convective, wave};
    }

    const double distance = dot(d, n);
    if (!(distance > 0.0)) {
        return invalid_flux();
    }
    const double inverse_square = 1.0 / dot(d, d);
    const Vec u = corrected(ga.u, gb.u, b.u - a.u, d, inverse_square);
    const Vec v = corrected(ga.v, gb.v, b.v - a.v, d, inverse_square);
    const Vec w = corrected(ga.w, gb.w, b.w - a.w, d, inverse_square);
    Vec stress = traction(u, v, w, n, gas.mu);
    if (mirror) {
        // Au plan de symétrie seule la contrainte normale subsiste.
        const double normal_stress = dot(stress, n);
        stress = {normal_stress * n.x, normal_stress * n.y, normal_stress * n.z};
    }

    // Sur une paroi fixe adiabatique la puissance et le flux normal de
    // chaleur sont nuls, y compris si le segment centre-face est oblique.
    double energy = convective.energy;
    if (!wall) {
        const double jump = (b.p / b.rho - a.p / a.rho) / gas.R;
        const Vec grad_t = corrected(temperature_gradient(a, ga, gas),
                                     temperature_gradient(b, gb, gas), jump, d, inverse_square);
        const double k = gas.mu * gas.gamma * gas.R / ((gas.gamma - 1.0) * gas.prandtl);
        const Primitive q = average(qa, qb);
        energy -= q.u * stress.x + q.v * stress.y + q.w * stress.z + k * dot(grad_t, n);
    }

    const double diffusivity =
        ::fmax(4.0 / 3.0, gas.gamma / gas.prandtl) * gas.mu / ::fmin(a.rho, b.rho);
    return {{convective.rho, convective.mx - stress.x, convective.my - stress.y,
             convective.mz - stress.z, energy},
            wave + 4.0 * diffusivity / distance};
}

PDE_VOLUME_HD inline Flux face_flux(Boundary kind, Primitive a, Primitive b, const Gradient& ga,
                                    const Gradient& gb, Vec n, Vec d, Gas gas) {
    return face_flux_reconstructed(kind, a, b, ga, gb, n, d, gas, a, b);
}

}  // namespace pde::volume
