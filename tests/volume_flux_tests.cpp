#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "pde/physics/compressible_flow.hpp"
#include "pde/volume/flux.hpp"

namespace {
using namespace pde::volume;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Les entrées de ces tests ont une amplitude de l'ordre de l'unité.
// La marge couvre les conversions et les opérations sur les états étoiles.
void near(double value, double exact) {
    if (!(std::abs(value - exact) <= 5.0e-13 * std::max(1.0, std::abs(exact)))) {
        std::cerr << "obtenu = " << value << ", attendu = " << exact << '\n';
        throw std::runtime_error("écart sur le flux volumique");
    }
}

void compare(State value, State exact) {
    near(value.rho, exact.rho);
    near(value.mx, exact.mx);
    near(value.my, exact.my);
    near(value.mz, exact.mz);
    near(value.energy, exact.energy);
}

void thermodynamics() {
    const Gas gas{};
    const Primitive q{2, 1, -2, 3, 5};
    const State s = conservative(q, gas);
    compare(s, {2, 2, -4, 6, 26.5});
    const Primitive restored = primitive(s, gas);
    near(restored.rho, q.rho);
    near(restored.u, q.u);
    near(restored.v, q.v);
    near(restored.w, q.w);
    near(restored.p, q.p);
    near(sound_speed(q, gas), std::sqrt(3.5));
    check(!valid(primitive({1, 0, 0, 2, 1}, gas)), "pression négative acceptée");
    check(!valid(primitive({0, 1, 2, 3, 4}, gas)), "densité nulle acceptée");
    check(!valid(Primitive{1, 0, 0, std::numeric_limits<double>::infinity(), 2}),
          "vitesse non finie acceptée");
    check(!valid(Gas{1, 287, 1, 1}) && !valid(Gas{1.4, 287, -1, 1}) && !valid(Gas{1.4, 287, 1, 0}),
          "gaz ou transport non physique accepté");
    const Flux invalid = face_flux(Boundary::Interior, {}, q, {}, {}, {1, 0, 0}, {1, 0, 0}, gas);
    check(!std::isfinite(invalid.lambda) && !std::isfinite(invalid.total.rho),
          "flux invalide non signalé");
}

void riemann() {
    const Vec z{0, 0, 1};
    const auto normal_flux = [z](Primitive a, Primitive b) {
        return face_flux(Boundary::Interior, a, b, {}, {}, z, z, {});
    };
    const Primitive q{2, 1, -2, 3, 5};
    compare(normal_flux(q, q).total, {6, 6, -12, 23, 94.5});
    // Les deux vitesses normales sont supersoniques dans le même sens.
    const Primitive fast{1, 2, 2, 4, 1};
    compare(normal_flux(q, fast).total, {6, 6, -12, 23, 94.5});
    compare(normal_flux({1, 2, 2, -4, 1}, {2, 1, -2, -3, 5}).total, {-6, -6, 12, 23, -94.5});

    // Tube de Sod à t = 0, HLLC avec vitesses de Davis ±sqrt(1,4).
    // s* = 0,8/sqrt(1,4), rho*_g = 7/11, énergie volumique*_g = 16,7/11.
    const double c = std::sqrt(1.4);
    const Flux sod = normal_flux({1, 0, 0, 0, 1}, {0.125, 0, 0, 0, 0.1});
    compare(sod.total, {4 * c / 11, 0, 0, 5.4 / 11, 10.8 * c / 11});
    near(sod.lambda, c);
    compare(normal_flux({1, 2, -3, 0, 1}, {0.8, -4, 2, 0, 1}).total, {0, 0, 0, 1, 0});

    // Pour w=0, la réduction plane doit retrouver l'oracle 2D à traces égales.
    const Vec n{0.6, 0.8, 0};
    const Primitive a{1, 0.12, -0.07, 0, 0.9};
    const Primitive b{0.8, -0.4, 0.3, 0, 0.65};
    const auto reference =
        pde::hllc_flux({a.rho, a.u, a.v, a.p}, {b.rho, b.u, b.v, b.p}, {n.x, n.y}, {});
    compare(face_flux(Boundary::Interior, a, b, {}, {}, n, n, {}).total,
            {reference[0], reference[1], reference[2], 0, reference[3]});
}

void boundaries() {
    const Vec n{0, 0, 1};
    const Primitive a{2, 0.3, -0.7, 0.2, 1.2};
    const Primitive b{2, 1.2, 0.2, -0.6, 1.2};
    const Primitive slip = ghost(Boundary::SlipWall, a, b, n, {});
    near(slip.w, -a.w);
    near(slip.u, a.u);
    near(slip.v, a.v);
    compare(face_flux(Boundary::SlipWall, a, slip, {}, {}, n, n, {}).total, {0, 0, 0, 1.2, 0});
    const Primitive in = ghost(Boundary::Farfield, a, b, n, {});
    near(in.w, -0.2);
    near(in.v, b.v);
    near(in.u, b.u);
    const double ab = sound_speed(a, Gas{}) + 0.08;
    near(in.p, a.p * std::pow(ab / sound_speed(a, Gas{}), 7.0));
    near(ghost(Boundary::Inlet, a, b, n, {}).w, b.w);
    near(ghost(Boundary::Extrapolation, a, b, n, {}).w, a.w);
    near(ghost(Boundary::Farfield, {1, 0, 0, 5, 1}, b, n, {}).w, 5);
    near(ghost(Boundary::Farfield, {1, 0, 0, -5, 1}, b, n, {}).w, b.w);
    check(!valid(ghost(Boundary::Farfield, a, {1, 0, 0, 100, 1}, n, {})),
          "farfield non physique accepté");
    check(!valid(ghost(Boundary::Interior, a, b, n, {})), "état fantôme interne créé");

    // La trace convective intérieure fixe la pression exercée sur la paroi.
    const Primitive trace{2, 0.3, -0.7, 0.1, 1.4};
    compare(face_flux_reconstructed(Boundary::SlipWall, a, slip, {}, {}, n, n, {}, trace,
                                    ghost(Boundary::SlipWall, trace, b, n, {}))
                .total,
            {0, 0, 0, 1.4, 0});
}

void viscous_flux() {
    const Gas gas{1.4, 287, 0.12, 0.7};
    const Vec above{0, 0, 1};
    const Vec below{0, 0, -1};
    const Primitive a{2, 0.75, -0.375, 0, 1};
    const Primitive wall = ghost(Boundary::NoSlipWall, a, {}, below, gas);
    near(wall.u, -a.u);
    near(wall.v, -a.v);
    near(wall.w, -a.w);
    // Couette sur deux tangentes, u = 1,5 z et v = -0,75 z au-dessus de z = 0.
    const Flux load = face_flux(Boundary::NoSlipWall, a, wall, {}, {}, below, below, gas);
    compare(load.total, {0, 0.18, -0.09, -1, 0});
    near(load.lambda, sound_speed(a, gas) + 4.0 * 0.12);
    // Le flux de chaleur traversant deux cellules immobiles à pression
    // différente est isolé en soustrayant la contribution convective.
    const Primitive hot{2, 0, 0, 0, 5};
    const Primitive cold{2, 0, 0, 0, 1};
    const Vec d{0, 0, 2};
    const Flux full = face_flux(Boundary::Interior, cold, hot, {}, {}, above, d, gas);
    const Flux inviscid = face_flux(Boundary::Interior, cold, hot, {}, {}, above, d, {});
    near(full.total.energy - inviscid.total.energy, -0.6);

    // Les deux plans de symétrie se compensent sur une couche, y compris
    // la contrainte normale déviatorique due à la dilatation dans le plan.
    Gradient g{};
    g.u.x = 2.0;
    g.v.y = 1.0;
    g.w.y = 3.0;
    const auto lower = face_flux(Boundary::Symmetry, a, a, g, g, below, below, gas);
    const auto upper = face_flux(Boundary::Symmetry, a, a, g, g, above, above, gas);
    compare(lower.total, {0, 0, 0, -1.24, 0});
    compare(upper.total, {0, 0, 0, 1.24, 0});

    const Vec n{0, 0.6, 0.8};
    const Vec delta{0.2, 0.5, 1.3};
    const Primitive b{1.4, -0.2, 0.5, -0.6, 1.2};
    const auto f = face_flux(Boundary::Interior, a, b, g, {}, n, delta, gas);
    const auto reverse =
        face_flux(Boundary::Interior, b, a, {}, g, {0, -0.6, -0.8}, {-0.2, -0.5, -1.3}, gas);
    compare(reverse.total, {-f.total.rho, -f.total.mx, -f.total.my, -f.total.mz, -f.total.energy});
    near(f.lambda, reverse.lambda);
    check(!std::isfinite(face_flux(Boundary::Interior, a, b, {}, {}, n, {}, gas).lambda),
          "distance de diffusion nulle acceptée");
}

void gradients() {
    Gradient g{};
    const Primitive a{1, 2, 4, 6, 8};
    const Primitive b{2, 1, 6, 9, 8};
    accumulate_gradient(g, a, {0, 0, -1}, 0.5);
    accumulate_gradient(g, b, {0, 0, 1}, 0.5);
    near(g.rho.z, 0.5);
    near(g.u.z, -0.5);
    near(g.v.z, 1);
    near(g.w.z, 1.5);
    near(g.p.z, 0);
    near(g.rho.x, 0);
    near(g.v.y, 0);
}

}  // namespace

int main() {
    try {
        thermodynamics();
        riemann();
        boundaries();
        viscous_flux();
        gradients();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
