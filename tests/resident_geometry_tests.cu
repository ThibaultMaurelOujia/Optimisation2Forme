#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

#include "../src/volume/resident_geometry.cuh"

namespace pde::volume::detail {
namespace {
template <class T>
void download(std::vector<T>& dst, const T* src) {
    geometry::checked(cudaMemcpy(dst.data(), src, dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
}
}  // namespace

// Les lectures des champs complets sont réservées au test de l'oracle CPU.
// Réutiliser les mêmes allocations pour contrôler les transitions entre formes.
void exercise_resident_geometry(
    const GeometryInput& input, Grid ref,
    const std::function<void(const std::vector<double>&, const std::vector<double>&,
                             const std::vector<double>&, Grid)>& compare) {
    geometry::Storage memory;
    const Grid device{ref.nc,
                      ref.nf,
                      memory.upload(std::vector<Id>(ref.offsets, ref.offsets + ref.nc + 1)),
                      memory.upload(std::vector<Id>(ref.faces, ref.faces + ref.offsets[ref.nc])),
                      memory.upload(std::vector<double>(ref.volume, ref.volume + ref.nc)),
                      memory.upload(std::vector<Face>(ref.face, ref.face + ref.nf))};
    ResidentGeometry geo(input, device);
    std::vector<double> design(2 * input.controls_per_side, .5);
    auto* controls = memory.allocate<double>(design.size());
    auto* invalid = memory.allocate<int>(1);
    std::vector<double> x(input.x.size()), y(input.y.size()), volume(ref.nc);
    std::vector<Face> faces(ref.nf);
    const auto test = [&](int j, double h, int expected) {
        geometry::checked(cudaMemcpy(controls, design.data(), design.size() * sizeof(double),
                                     cudaMemcpyHostToDevice));
        geo.update(controls, invalid, j, h);
        int status = -1;
        geometry::checked(cudaMemcpy(&status, invalid, sizeof(status), cudaMemcpyDeviceToHost));
        if (expected) {
            if (!(status & expected)) throw std::runtime_error("motif de refus CUDA absent");
            return;
        }
        if (status) throw std::runtime_error("forme valide rejetée sur GPU");
        const auto g = geo.grid();
        if (g.nc != ref.nc || g.nf != ref.nf || g.offsets != device.offsets ||
            g.faces != device.faces)
            throw std::runtime_error("connectivité de la grille CUDA modifiée");
        download(x, geo.x());
        download(y, geo.y());
        download(volume, g.volume);
        download(faces, g.face);
        auto trial = design;
        if (j >= 0) trial[static_cast<std::size_t>(j)] += h;
        compare(trial, x, y, {ref.nc, ref.nf, ref.offsets, ref.faces, volume.data(), faces.data()});
    };
    test(-1, 0., 0);
    test(0, .002, 0);
    test(static_cast<int>(design.size()) - 1, -.002, 0);
    for (std::size_t i = 0; i < design.size(); ++i)
        design[i] = .5 + .01 * std::sin(.92 * static_cast<double>(i));
    test(-1, 0., 0);
    std::fill(design.begin(), design.end(), 0.);
    test(-1, 0., bad_thickness);
    std::fill(design.begin(), design.end(), .5);
    test(2, .6, bad_controls);
    // Après deux refus, aucune coordonnée ni aucun bit de refus résiduel.
    test(-1, 0., 0);
}
}  // namespace pde::volume::detail
