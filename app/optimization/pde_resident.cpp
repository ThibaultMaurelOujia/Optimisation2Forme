#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "free_form_output.hpp"
#include "gmsh_naca_runner.hpp"
#include "prepare.hpp"
#include "resident.hpp"
#include "resident_basis.hpp"
#include "strict_cli_parse.hpp"

namespace {
namespace fs = std::filesystem;
using namespace pde;
using namespace pde::app;
using volume::resident::Record;
using volume::resident::Sample;
struct Config {
    fs::path dir, geometry = "meshes/naca2412_multiblock.geo";
#ifdef PDE_DEFAULT_GMSH_EXE
    fs::path gmsh = PDE_DEFAULT_GMSH_EXE;
#else
    fs::path gmsh = "gmsh";
#endif
    unsigned controls = 25;
    double resolution = 1., wall = 0.;
    bool snapshot = false;
    volume::resident::Options opt;
};

Config parse(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--smooth-directions") {
            c.opt.smooth_directions = true;
            continue;
        }
        if (k == "--validation-snapshot") {
            c.snapshot = true;
            continue;
        }
        if (++i >= argc) throw std::invalid_argument("valeur manquante pour " + k);
        std::string v = argv[i];
        if (k == "--work-directory")
            c.dir = v;
        else if (k == "--geometry")
            c.geometry = v;
        else if (k == "--gmsh")
            c.gmsh = v;
        else if (k == "--controls")
            c.controls = parse_unsigned_integer<unsigned>(v, k);
        else if (k == "--resolution")
            c.resolution = parse_finite_double(v, k);
        else if (k == "--wall-resolution")
            c.wall = parse_finite_double(v, k);
        else if (k == "--smoothing-lambda") {
            c.opt.smoothing_lambda = parse_finite_double(v, k);
            if (c.opt.smoothing_lambda < 0.)
                throw std::invalid_argument("poids de lissage négatif");
        } else if (k == "--max-steps")
            c.opt.max_steps = parse_unsigned_integer<unsigned>(v, k);
        else if (k == "--iterations")
            c.opt.iterations = parse_unsigned_integer<unsigned>(v, k);
        else
            throw std::invalid_argument("option inconnue " + k);
    }
    if (c.dir.empty() || !c.opt.iterations || c.opt.iterations > 200 || !c.opt.max_steps ||
        c.opt.max_steps > 10000000 || c.controls < 3 || c.controls > 100 || c.resolution < .5 ||
        c.resolution > 4 || std::floor(c.resolution * 2) != c.resolution * 2 ||
        (c.wall != 0 &&
         (c.wall < c.resolution || c.wall > 4 || std::floor(c.wall * 2) != c.wall * 2)))
        throw std::invalid_argument(
            "répertoire, résolution, nombre de contrôles ou limites invalides");
    if (c.opt.smooth_directions && !(c.opt.smoothing_lambda > 0.))
        throw std::invalid_argument("--smooth-directions exige --smoothing-lambda > 0");
    c.wall = std::max({c.resolution, c.wall, .5 * std::ceil((c.controls + 1) / 30.)});
    return c;
}
std::ofstream file(const fs::path& path) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(17);
    return out;
}
struct Output {
    const Config& cfg;

    std::ofstream progress, accepted, report, gradient, variables;
    explicit Output(const Config& c)
        : cfg(c),

          progress(file(c.dir / "progress.csv")),
          accepted(file(c.dir / "accepted.csv")),
          report(file(c.dir / "timings.csv")),
          gradient(file(c.dir / "gradient.csv")),
          variables(file(c.dir / "controls.csv")) {
        if (c.opt.smooth_directions) file(c.dir / "direction.txt") << "smooth\n";
        file(c.dir / "backend.txt") << "resident\n";
        file(c.dir / "adjoint_backend.txt") << "cuda\n";
        progress << "evaluation,step,residual_maximum,cl,cd" << std::endl;
        accepted << "iteration,evaluation,objective,cl,cd";
        if (cfg.opt.smoothing_lambda > 0.)
            accepted << ",aerodynamic_objective,roughness,penalty,smoothing_lambda";
        accepted << std::endl;
        report << "evaluation,steps,converged,accepted,geometry_error,objective,cl,cd,residual,cfd_"
                  "s,assembly_s,linear_s,shape_s,total_elapsed_s,relative_residual,direction_error,"
                  "state_step,state_calls,shapes,projected_gradient";
        if (cfg.opt.smoothing_lambda > 0.)
            report << ",aerodynamic_objective,roughness,penalty,smoothing_lambda";
        report << std::endl;
        for (auto* f : {&gradient, &variables}) {
            *f << "evaluation";
            for (unsigned i = 0; i < 2 * c.controls; ++i) *f << ",v" << i;
            *f << std::endl;
        }
    }
    static void shape(void* ptr, unsigned id, const double* x, const double* coords,
                      unsigned count) {
        auto& self = *static_cast<Output*>(ptr);
        const std::span<const double> controls{x, 2 * self.cfg.controls};
        self.variables << id;
        for (auto v : controls) self.variables << ',' << v;
        self.variables << std::endl;
        std::vector<Vec2> view(count);
        for (unsigned j = 0; j < count; ++j) view[j] = {coords[2 * j], coords[2 * j + 1]};
        const std::span<const Vec2> data(view);
        std::ostringstream stem;
        stem << "evaluation_" << std::setfill('0') << std::setw(6) << id;
        write_free_form_controls(data.first(controls.size()),
                                 self.cfg.dir / (stem.str() + "_controls.csv"));
        write_free_form_controls(data.subspan(controls.size()),
                                 self.cfg.dir / (stem.str() + "_contour.csv"));
    }
    static void snapshot(void* ptr, const volume::State* state, unsigned n) {
        auto& self = *static_cast<Output*>(ptr);
        std::ofstream f(self.cfg.dir / "initial.bin", std::ios::binary);
        f.exceptions(std::ios::failbit | std::ios::badbit);
        f.write(reinterpret_cast<const char*>(state),
                static_cast<std::streamsize>(n * sizeof(volume::State)));
    }
    static void sample(void* ptr, unsigned id, unsigned k, const Sample& s) {
        auto& self = *static_cast<Output*>(ptr);
        self.progress << id << ',' << k << ',' << s.residual << ',' << s.cl << ',' << s.cd
                      << std::endl;
    }
    void finish_row(std::ostream& out, const Record& r) const {
        if (cfg.opt.smoothing_lambda > 0.)
            out << ',' << r.sample.objective << ',' << r.roughness << ',' << r.penalty << ','
                << cfg.opt.smoothing_lambda;
        out << std::endl;
    }
    static void record(void* ptr, const Record& r, const double* gradient) {
        auto& self = *static_cast<Output*>(ptr);
        self.report << r.evaluation << ',' << r.step << ',' << r.converged << ',' << r.accepted
                    << ',' << r.geometry_error << ',' << r.objective << ',' << r.sample.cl << ','
                    << r.sample.cd << ',' << r.sample.residual << ',' << r.cfd_seconds << ','
                    << r.assembly_seconds << ',' << r.linear_seconds << ',' << r.shape_seconds
                    << ',' << r.elapsed << ',' << r.relative_residual << ',' << r.direction_error
                    << ',' << r.state_step << ',' << r.calls << ',' << r.shapes << ','
                    << r.projected_gradient;
        self.finish_row(self.report, r);
        if (!r.accepted) return;
        self.gradient << r.evaluation;
        for (unsigned j = 0; j < 2 * self.cfg.controls; ++j) self.gradient << ',' << gradient[j];
        self.gradient << std::endl;
        self.accepted << r.iteration << ',' << r.evaluation << ',' << r.objective << ','
                      << r.sample.cl << ',' << r.sample.cd;
        self.finish_row(self.accepted, r);
        std::cout << "Itération " << r.iteration << " — J = " << r.objective
                  << ", Cl = " << r.sample.cl << ", Cd = " << r.sample.cd << std::endl;
    }
};
int run(const Config& c) {
    GmshNacaMeshRequest request{
        c.gmsh,
        c.geometry,
        c.dir / "reference.msh",
        {0., .4, .12, 0., c.resolution, 0., c.wall > c.resolution ? c.wall : 0.}};
    const auto section = generate_naca_multiblock_mesh(request);
    const auto mesh = extrude_mesh(section, 1, 1.);
    const FreeFormProfile profile(section, c.controls, .02);
    auto basis = make_geometry_input(profile);
    if (c.opt.smoothing_lambda > 0.) basis.roughness_matrix = profile.roughness_matrix();
    const auto bc = volume::named_boundaries(mesh);
    volume::Settings settings;
    settings.cfl = .83;
    settings.gas.mu = 1.8e-5;
    settings.stationary_length = 1.;
    settings.reference.u = .3 * volume::sound_speed(settings.reference, settings.gas);
    const std::vector<volume::State> initial(
        mesh.cell_count(), volume::conservative(settings.reference, settings.gas));
    const volume::detail::Prepared prep(mesh, bc, settings, initial, c.opt.max_steps);
    Output out(c);
    std::cout << section.node_count() << " nœuds, " << section.cell_count() << " cellules, "
              << 2 * c.controls << " coefficients, NACA 0012, Mach 0,3, incidence 0°" << std::endl;
    if (c.opt.smoothing_lambda > 0.)
        std::cout << "Lissage de la déformation, lambda = " << c.opt.smoothing_lambda << std::endl;
    if (c.opt.smooth_directions)
        std::cout << "Directions L-BFGS préconditionnées par le lissage" << std::endl;
    const char* status =
        volume::resident::optimize(prep.grid(mesh), prep.params, basis, c.opt,
                                   {&out, c.snapshot ? &Output::snapshot : nullptr, &Output::shape,
                                    &Output::sample, &Output::record});
    file(c.dir / "result.csv") << "status\n" << status << std::endl;
    return std::string_view(status) == "non_converged" ||
                   std::string_view(status) == "line_search_failed"
               ? 2
               : 0;
}
}  // namespace
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "NACA 0012 à 0°, Mach 0,3, objectif Cd + 10 (Cl - 0,2)^2 + lambda R\n"
                         "pde_resident --work-directory NOUVEAU [--controls 25] [--resolution 1]\n"
                         " [--wall-resolution 1] [--iterations 20] [--max-steps 160000]\n"
                         " [--smoothing-lambda 0] (R = intégrale du carré des dérivées secondes du "
                         "déplacement vertical)\n"
                         " [--smooth-directions] (préconditionnement avec lambda positif)\n"
                         " [--geometry fichier.geo] [--gmsh chemin] [--validation-snapshot]\n";
            return 0;
        }
        const auto c = parse(argc, argv);
        if (!fs::create_directories(c.dir))
            throw std::invalid_argument("choisir un dossier de résultats neuf");
        try {
            return run(c);
        } catch (...) {
            file(c.dir / "result.csv") << "status\nerror\n";
            throw;
        }
    } catch (const std::exception& e) {
        std::cerr << "pde_resident : " << e.what() << std::endl;
        return 1;
    }
}
