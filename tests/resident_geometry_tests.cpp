#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "gmsh_naca_runner.hpp"
#include "prepare.hpp"
#include "resident_basis.hpp"

namespace pde::volume::detail {
void exercise_resident_geometry(
    const GeometryInput&, Grid,
    const std::function<void(const std::vector<double>&, const std::vector<double>&,
                             const std::vector<double>&, Grid)>&);
}  // namespace pde::volume::detail

namespace {
namespace fs = std::filesystem;
using namespace pde;
using namespace pde::volume;
using namespace pde::volume::detail;

Mesh2d section(const char* gmsh, const char* geometry_path) {
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("pde-geometry-" + std::to_string(id));
    const auto file = dir / "naca0012.msh";
    if (!fs::create_directory(dir)) throw std::runtime_error("dossier temporaire déjà utilisé");
    struct Cleanup {
        const fs::path& path;
        ~Cleanup() {
            std::error_code error;
            fs::remove(path, error);
            fs::remove(path.parent_path(), error);
        }
    } cleanup{file};
    return app::generate_naca_multiblock_mesh({gmsh, geometry_path, file, {0., .4, .12, 0., 1.}});
}

void close(double a, double b) {
    if (!(std::abs(a - b) <= 1.e-12))
        throw std::runtime_error("géométrie déformée différente sur CPU et GPU");
}
void close(Vec a, Vec b) {
    close(a.x, b.x);
    close(a.y, b.y);
    close(a.z, b.z);
}

void test(const Mesh2d& mesh) {
    const app::FreeFormProfile profile(mesh, 25, .02);
    const auto input = app::make_geometry_input(profile);
    const auto base = extrude_mesh(mesh, 1, 1.);
    const Settings p{};
    const auto bc = named_boundaries(base);
    const std::vector<State> initial(base.cell_count(), conservative(p.reference, p.gas));
    const Prepared prep(base, bc, p, initial, 1);
    bool rejected = false;
    try {
        static_cast<void>(profile.deform(std::vector<double>(50, 0.)));
    } catch (const app::FreeFormInfeasible&) {
        rejected = true;
    }
    if (!rejected) throw std::runtime_error("cas de refus du profil CPU devenu admissible");
    const auto oracle = [&](const std::vector<double>& trial, const std::vector<double>& x,
                            const std::vector<double>& y, Grid actual) {
        const auto shape = profile.deform(trial);
        const auto volume = extrude_mesh(shape, 1, 1.);
        const Prepared ref(volume, bc, p, initial, 1);
        for (Index i = 0; i < shape.node_count(); ++i) {
            close(x.at(i), shape.node_x[i]);
            close(y.at(i), shape.node_y[i]);
        }
        for (Index i = 0; i < actual.nc; ++i) close(actual.volume[i], volume.cell_volume.at(i));
        for (Index i = 0; i < actual.nf; ++i) {
            const auto& a = actual.face[i];
            const auto& b = ref.faces.at(i);
            if (a.owner != b.owner || a.other != b.other || a.kind != b.kind)
                throw std::runtime_error("topologie ou condition de face CUDA incorrecte");
            close(a.area, b.area);
            close(a.n, b.n);
            close(a.offset, b.offset);
            close(a.delta, b.delta);
        }
    };
    exercise_resident_geometry(input, prep.grid(base), oracle);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("exécutable Gmsh et géométrie NACA requis");
        test(section(argv[1], argv[2]));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
