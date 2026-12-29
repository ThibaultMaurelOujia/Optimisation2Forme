#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pde/core/parallel.hpp"
#include "pde/io/gmsh_reader.hpp"
#include "pde/io/volume_vtk.hpp"
#include "pde/volume/flow.hpp"
#include "strict_cli_parse.hpp"

namespace {
using namespace pde::volume;
using pde::Index;

struct Options {
    std::filesystem::path mesh, vtk;
    Index nx = 8, layers = 1, steps = 1, threads = 0, repeat = 1;
    double mach = 0.3, depth = 1.0, viscosity = 1.8e-5, cfl = 0.45;
    bool first_order = false, pulse = false;
    std::string backend = "cpu";
};

void help() {
    std::cout << "pde_flow3d [--mesh section.msh | --nx 8] [--layers 1] [--depth 1]\n"
                 "  [--steps 1] [--mach 0.3] [--viscosity 1.8e-5] [--cfl 0.45]\n"
                 "  [--threads 0] [--first-order] [--pulse] [--vtk sortie.vtk] [--backend "
                 "cpu|cuda|compare] [--repeat 1]\n";
}
Options parse(int argc, char** argv) {
    Options o;
    bool explicit_nx = false;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--first-order") {
            o.first_order = true;
            continue;
        }
        if (key == "--pulse") {
            o.pulse = true;
            continue;
        }
        if (++i >= argc) throw std::invalid_argument("valeur manquante pour " + key);
        const std::string value = argv[i];
        if (value.empty()) throw std::invalid_argument("valeur vide pour " + key);
        if (key == "--mesh")
            o.mesh = value;
        else if (key == "--vtk")
            o.vtk = value;
        else if (key == "--backend")
            o.backend = value;
        else if (key == "--nx") {
            o.nx = pde::app::parse_unsigned_integer<Index>(value, key);
            explicit_nx = true;
        } else if (key == "--steps")
            o.steps = pde::app::parse_unsigned_integer<Index>(value, key);
        else if (key == "--repeat")
            o.repeat = pde::app::parse_unsigned_integer<Index>(value, key);
        else if (key == "--layers")
            o.layers = pde::app::parse_unsigned_integer<Index>(value, key);
        else if (key == "--threads")
            o.threads = pde::app::parse_unsigned_integer<Index>(value, key);
        else if (key == "--mach")
            o.mach = pde::app::parse_finite_double(value, key);
        else if (key == "--depth")
            o.depth = pde::app::parse_finite_double(value, key);
        else if (key == "--viscosity")
            o.viscosity = pde::app::parse_finite_double(value, key);
        else if (key == "--cfl")
            o.cfl = pde::app::parse_finite_double(value, key);
        else
            throw std::invalid_argument("option inconnue : " + key);
    }
    if (!o.mesh.empty() && (explicit_nx || o.pulse))
        throw std::invalid_argument("--nx et --pulse réservés au carré");
    if (o.nx == 0 || o.nx > 8192 || o.layers == 0 || o.steps == 0 || !(o.depth > 0) ||
        o.viscosity < 0 || !(o.mach > 0) || !(o.cfl > 0 && o.cfl <= 1))
        throw std::invalid_argument("paramètres hors domaine");
    if (!o.vtk.empty() && o.vtk.extension() != ".vtk")
        throw std::invalid_argument("extension .vtk attendue");
    if (!o.repeat) throw std::invalid_argument("--repeat doit être strictement positif");
    if (o.backend != "cpu" && o.backend != "cuda" && o.backend != "compare")
        throw std::invalid_argument("choisir --backend cpu, cuda ou compare");
#if !PDE_HAS_CUDA
    if (o.backend != "cpu") throw std::invalid_argument("CUDA absent de cette compilation");
#endif
    return o;
}

void write_field(const std::filesystem::path& path, const pde::Mesh3d& mesh, const Solution& result,
                 Gas gas) {
    const auto n = mesh.cell_count();
    std::vector<double> rho(n), u(n), v(n), w(n);
    for (Index i = 0; i < n; ++i) {
        const auto q = primitive(result.cells[i], gas);
        rho[i] = q.rho;
        u[i] = q.u;
        v[i] = q.v;
        w[i] = q.w;
    }
    pde::write_volume_vtk(path, mesh, {}, {"density", rho, "velocity", u, v, w});
}

struct Samples {
    Solution last;
    std::vector<double> loops, totals;
    void append(Solution s) {
        loops.push_back(s.seconds);
        totals.push_back(s.total_seconds);
        last = std::move(s);
    }
    static double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
    }
};

double scaled_error(const Solution& cpu, const Solution& gpu) {
    double worst = 0;
    const auto error = [&](double x, double y) {
        if (!std::isfinite(x) || !std::isfinite(y))
            throw std::runtime_error("valeur non finie pendant la comparaison");
        worst = std::max(worst, std::abs(x - y) / std::max({1.0, std::abs(x), std::abs(y)}));
    };
    if (cpu.cells.size() != gpu.cells.size())
        throw std::runtime_error("dimensions des champs différentes");
    for (std::size_t i = 0; i < cpu.cells.size(); ++i) {
        const auto a = cpu.cells[i], b = gpu.cells[i];
        error(a.rho, b.rho);
        error(a.mx, b.mx);
        error(a.my, b.my);
        error(a.mz, b.mz);
        error(a.energy, b.energy);
    }
    return worst;
}

void emit(const char* label, const Samples& series, Vec force, double scale) {
    std::cout << ",\"" << label << "_seconds\":" << Samples::median(series.loops) << ",\"" << label
              << "_total_seconds\":" << Samples::median(series.totals) << ",\"" << label
              << "_time\":" << series.last.time << ",\"" << label << "_cl\":" << force.y / scale
              << ",\"" << label << "_cd\":" << force.x / scale;
}

void run(const Options& o) {
    pde::configure_parallel_execution(o.threads);
    const auto mesh =
        pde::extrude_mesh(o.mesh.empty() ? pde::make_unit_square_triangular_mesh(o.nx, o.nx)
                                         : pde::GmshReader::read(o.mesh),
                          o.layers, o.depth);
    const auto bc = o.mesh.empty() ? Boundaries{{1, Boundary::Farfield},
                                                {2, Boundary::Farfield},
                                                {3, Boundary::Farfield},
                                                {4, Boundary::Farfield},
                                                {pde::z_min_tag, Boundary::Symmetry},
                                                {pde::z_max_tag, Boundary::Symmetry}}
                                   : named_boundaries(mesh);
    Settings p;
    p.gas.mu = o.viscosity;
    p.cfl = o.cfl;
    p.reconstruct = !o.first_order;
    p.reference.u = o.mach * sound_speed(p.reference, p.gas);
    std::vector<State> initial(mesh.cell_count(), conservative(p.reference, p.gas));
    if (o.pulse) {
        for (Index i = 0; i < mesh.cell_count(); ++i) {
            const double x = mesh.cell_x[i] - 0.5, y = mesh.cell_y[i] - 0.5,
                         z = mesh.cell_z[i] / o.depth - 0.5;
            auto q = p.reference;
            q.p *= 1.0 + 0.01 * std::exp(-64.0 * (x * x + y * y + z * z));
            initial[i] = conservative(q, p.gas);
        }
    }
    const double scale = 0.5 * p.reference.rho * p.reference.u * p.reference.u * mesh.depth;
    if (!(scale > 0 && std::isfinite(scale)))
        throw std::invalid_argument("échelle de force invalide");
    const bool compare = o.backend == "compare";
    Samples cpu, gpu;
    double max_error = 0;
    const auto on_cpu = [&]() { cpu.append(solve_cpu(mesh, bc, p, initial, o.steps)); };
#if PDE_HAS_CUDA
    const auto on_gpu = [&]() { gpu.append(solve_cuda(mesh, bc, p, initial, o.steps)); };
    if (compare) {
        // Amorcer les deux runtimes hors chronométrage sans réutiliser l'état.
        (void)solve_cpu(mesh, bc, p, initial, 1);
        (void)solve_cuda(mesh, bc, p, initial, 1);
    }
#endif
    for (Index sample = 0; sample < o.repeat; ++sample) {
#if PDE_HAS_CUDA
        if (o.backend == "cuda" || (compare && sample % 2 == 1)) on_gpu();
#endif
        if (o.backend != "cuda") on_cpu();
#if PDE_HAS_CUDA
        if (compare && sample % 2 == 0) on_gpu();
#endif
        if (compare) max_error = std::max(max_error, scaled_error(cpu.last, gpu.last));
    }
    if (!o.vtk.empty()) write_field(o.vtk, mesh, o.backend == "cpu" ? cpu.last : gpu.last, p.gas);
    std::cout << std::setprecision(17) << "{\"cells\":" << mesh.cell_count()
              << ",\"layers\":" << o.layers << ",\"steps\":" << o.steps
              << ",\"threads\":" << pde::parallel_thread_count() << ",\"repeat\":" << o.repeat;
    if (!cpu.loops.empty()) emit("cpu", cpu, wall_force(mesh, bc, p, cpu.last.cells), scale);
    if (!gpu.loops.empty()) emit("cuda", gpu, wall_force(mesh, bc, p, gpu.last.cells), scale);
    if (compare) std::cout << ",\"max_scaled_error\":" << max_error;
    std::cout << "}\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            help();
            return 0;
        }
        run(parse(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "pde_flow3d : " << e.what() << '\n';
        return 1;
    }
}
