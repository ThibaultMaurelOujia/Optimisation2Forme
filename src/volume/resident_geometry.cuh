#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "resident_geometry.hpp"

namespace pde::volume::detail {
namespace geometry {

inline void checked(cudaError_t code) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string("géométrie CUDA : ") + cudaGetErrorString(code));
}

// Propriété des allocations, y compris si la préparation lève une exception.
class Storage {
    std::vector<void*> allocations_;

   public:
    Storage() = default;
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    ~Storage() {
        for (void* p : allocations_) cudaFree(p);
    }
    template <class T>
    T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        allocations_.push_back(nullptr);
        checked(cudaMalloc(&allocations_.back(), n * sizeof(T)));
        return static_cast<T*>(allocations_.back());
    }
    template <class T>
    T* upload(const std::vector<T>& src) {
        T* dst = allocate<T>(src.size());
        if (dst)
            checked(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
        return dst;
    }
};

struct Section {
    Id count, nw, ne, nu, nl;
    const Id *upper, *lower;
    const GeometryInput::Wall* wall;
    const GeometryInput::Extension* extension;
    const double *basis, *x0, *y0;
    double *x, *y, *controls;
    int* neutral;
};

struct Metrics {
    const Id *quads, *a, *b;
    double *cx, *cy, *volume;
    Face* face;
    double min_quality, min_cosine, max_skewness, max_expansion;
};

constexpr Id block_size = 128;
inline Id groups(Id n) { return 1U + (n - 1U) / block_size; }

static __global__ void prepare_controls(Section s, const double* design, int j, double h,
                                        int* invalid) {
    const Id i = threadIdx.x;
    const bool active = i < 2 * s.count;
    double value = 0.5;
    if (active) {
        value = design[i] + (static_cast<int>(i) == j ? h : 0.0);
        s.controls[i] = value;
    }
    const int changed = __syncthreads_or(value != 0.5);
    const int bad = __syncthreads_or(!(value >= 0.0 && value <= 1.0));
    if (i == 0) {
        *invalid = bad ? bad_controls : 0;
        *s.neutral = !changed;
    }
}

static __global__ void move_wall(Section s) {
    const Id i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.nw) return;
    const auto w = s.wall[i];
    double amplitude = 0.0;
    const auto start = static_cast<std::size_t>(i) * s.count;
    for (Id j = 0; j < s.count; ++j)
        amplitude += s.basis[start + j] * (2.0 * s.controls[w.offset + j] - 1.0);
    s.x[w.node] = s.x0[w.node] + amplitude * w.nx;
    s.y[w.node] = s.y0[w.node] + amplitude * w.ny;
}

// Le profil de référence peut avoir un bord de fuite incliné. Au-delà du
// dernier point du côté le plus court, interpoler sur le segment de fermeture.
static __device__ double height(const Id* side, Id n, const double* x, const double* y, Id tip,
                                double station) {
    Id left = 0, right = n - 1;
    while (right - left > 1) {
        const Id mid = left + (right - left) / 2;
        if (x[side[mid]] < station)
            left = mid;
        else
            right = mid;
    }
    const bool closing = station > x[side[n - 1]];
    const Id a = closing ? side[n - 1] : side[left];
    const Id b = closing ? tip : side[right];
    const double t = (station - x[a]) / (x[b] - x[a]);
    if (t == 1.0) return y[b];
    if ((y[a] <= 0.0 && y[b] >= 0.0) || (y[a] >= 0.0 && y[b] <= 0.0))
        return (1.0 - t) * y[a] + t * y[b];
    return y[a] + t * (y[b] - y[a]);
}

static __device__ double thickness(Section s, const double* x, const double* y, Id tip,
                                   double station) {
    return height(s.upper, s.nu, x, y, tip, station) - height(s.lower, s.nl, x, y, tip, station);
}

// Les déplacements du fluide et le contrôle de l'épaisseur lisent exclusivement
// des nœuds de paroi. Aucun des deux ne dépend d'un autre nœud intérieur.
static __global__ void extend_and_check(Section s, int* invalid) {
    const Id i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.ne) {
        const auto e = s.extension[i];
        s.x[e.node] =
            s.x0[e.node] + (e.wa * (s.x[e.a] - s.x0[e.a]) + e.wb * (s.x[e.b] - s.x0[e.b]));
        s.y[e.node] =
            s.y0[e.node] + (e.wa * (s.y[e.a] - s.y0[e.a]) + e.wb * (s.y[e.b] - s.y0[e.b]));
    }
    if (i >= s.nu + s.nl) return;
    const Id* side = i < s.nu ? s.upper : s.lower;
    const Id k = i < s.nu ? i : i - s.nu;
    const Id node = side[k];
    if (k && !(s.x[node] > s.x[side[k - 1]])) atomicOr(invalid, bad_order);
    const Id u = s.upper[s.nu - 1], l = s.lower[s.nl - 1];
    const Id tip = s.x0[u] > s.x0[l] ? u : l;
    // L'écart entre les deux épaisseurs est affine par morceaux, vérifier
    // les abscisses des sommets initiaux ET déformés de chaque côté.
    for (int p = 0; p < 2; ++p) {
        const double station = p ? s.x[node] : s.x0[node];
        if (station <= s.x0[s.upper[0]] || station >= s.x0[tip]) continue;
        const double base = thickness(s, s.x0, s.y0, tip, station);
        const double current = thickness(s, s.x, s.y, tip, station);
        if (!(base > 0.0 && current >= 0.5 * base)) atomicOr(invalid, bad_thickness);
    }
}

static __global__ void cells(Section s, Metrics m, Grid ref, int* invalid) {
    const Id i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ref.nc) return;
    const Id* nodes = m.quads + 4U * i;
    double twice_area = 0, sx = 0, sy = 0;
    bool valid = true;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const Id a = nodes[k], b = nodes[(k + 1) % 4], c = nodes[(k + 2) % 4];
        const double ux = s.x[b] - s.x[a], uy = s.y[b] - s.y[a];
        const double vx = s.x[c] - s.x[b], vy = s.y[c] - s.y[b];
        const double jac = ux * vy - uy * vx;
        valid = valid && jac > 0.0 && jac / (hypot(ux, uy) * hypot(vx, vy)) >= m.min_quality;
        const double cross = s.x[a] * s.y[b] - s.x[b] * s.y[a];
        twice_area += cross;
        sx += (s.x[a] + s.x[b]) * cross;
        sy += (s.y[a] + s.y[b]) * cross;
    }
    valid = valid && twice_area > 1.e-15 && isfinite(twice_area) && isfinite(sx) && isfinite(sy);
    if (!valid) atomicOr(invalid, bad_quad);
    m.cx[i] = valid ? sx / (3.0 * twice_area) : 0.0;
    m.cy[i] = valid ? sy / (3.0 * twice_area) : 0.0;
    // La forme neutre reprend le maillage Gmsh exact, dont les cellules
    // orientées à l'origine en sens inverse ont une somme arrondie différente.
    m.volume[i] = (*s.neutral || !valid) ? ref.volume[i] : 0.5 * twice_area;
}

static __global__ void faces(Section s, Metrics m, Grid ref, int* invalid) {
    const Id f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= ref.nf) return;
    Face face = ref.face[f];
    const Id i = face.owner, j = face.other;
    if (f >= ref.nf - 2 * ref.nc) {
        // Les deux plans de symétrie gardent leurs normales, leur hauteur
        // et leurs décalages purement verticaux sur la couche d'épaisseur 1.
        face.area = m.volume[i];
        m.face[f] = face;
        return;
    }
    const Id a = m.a[f], b = m.b[f];
    const double dx = s.x[b] - s.x[a], dy = s.y[b] - s.y[a];
    const double fx = 0.5 * (s.x[a] + s.x[b]), fy = 0.5 * (s.y[a] + s.y[b]);
    const bool interior = face.kind == Boundary::Interior;
    if (!*s.neutral) {
        const double length = hypot(dx, dy);
        face.area = length;
        face.n = {dy / length, -dx / length, 0.0};
        face.offset = {fx - m.cx[i], fy - m.cy[i], 0.0};
        face.delta = interior ? Vec{m.cx[j] - m.cx[i], m.cy[j] - m.cy[i], 0.0}
                              : Vec{2.0 * face.offset.x, 2.0 * face.offset.y, 0.0};
    }
    const Vec n = face.n, d = face.delta;
    const double distance = n.x * d.x + n.y * d.y;
    if (!(distance > 0.0 && face.area > 0.0 && isfinite(distance))) {
        atomicOr(invalid, bad_distance);
        m.face[f] = ref.face[f];
        return;
    }
    if (interior) {
        if (distance < m.min_cosine * hypot(n.x, n.y) * hypot(d.x, d.y))
            atomicOr(invalid, bad_angle);
        const double t = (n.x * face.offset.x + n.y * face.offset.y) / distance;
        const double x = *s.neutral ? fx - face.offset.x : m.cx[i];
        const double y = *s.neutral ? fy - face.offset.y : m.cy[i];
        if (hypot(x + t * d.x - fx, y + t * d.y - fy) / face.area > m.max_skewness)
            atomicOr(invalid, bad_skewness);
        const double ai = m.volume[i], aj = m.volume[j];
        if (fmax(ai, aj) / fmin(ai, aj) > m.max_expansion) atomicOr(invalid, bad_expansion);
    }
    m.face[f] = face;
}

}  // namespace geometry

// Une seule section quadrangulaire extrudée à profondeur unitaire. Le Grid
// initial et ses tableaux CUDA doivent survivre à l'objet. Les appels update
// successifs réemploient le même espace et sont ordonnés sur le même flux.
class ResidentGeometry {
    geometry::Storage storage_;
    geometry::Section s_{};
    geometry::Metrics m_{};
    Grid ref_;

   public:
    ResidentGeometry(const GeometryInput& input, Grid reference_device_grid)
        : ref_(reference_device_grid) {
        const auto nodes = input.x.size();
        if (!ref_.nc || !ref_.face || !ref_.volume || !ref_.offsets || !ref_.faces ||
            input.controls_per_side < 3 || input.controls_per_side > 100 || !nodes ||
            input.y.size() != nodes || input.upper.size() < 3 || input.lower.size() < 3 ||
            input.wall.empty() ||
            input.basis.size() != input.wall.size() * input.controls_per_side ||
            input.quads.size() != 4ULL * ref_.nc || input.face_a.size() != input.face_b.size() ||
            input.face_a.size() + 2ULL * ref_.nc != ref_.nf ||
            !(input.min_quality > 0.0 && input.min_quality <= 1.0 &&
              input.max_nonorthogonality_degrees > 0.0 &&
              input.max_nonorthogonality_degrees < 90.0 && input.max_skewness > 0.0 &&
              input.max_expansion >= 1.0 && std::isfinite(input.max_skewness) &&
              std::isfinite(input.max_expansion)))
            throw std::invalid_argument("paramètres de géométrie CUDA incompatibles");
        auto& d = storage_;
        s_ = {input.controls_per_side,
              static_cast<Id>(input.wall.size()),
              static_cast<Id>(input.extension.size()),
              static_cast<Id>(input.upper.size()),
              static_cast<Id>(input.lower.size()),
              d.upload(input.upper),
              d.upload(input.lower),
              d.upload(input.wall),
              d.upload(input.extension),
              d.upload(input.basis),
              d.upload(input.x),
              d.upload(input.y),
              d.upload(input.x),
              d.upload(input.y),
              d.allocate<double>(2 * input.controls_per_side),
              d.allocate<int>(1)};
        const double min_cosine =
            std::cos(input.max_nonorthogonality_degrees * (std::acos(-1.0) / 180.0));
        m_ = {d.upload(input.quads),       d.upload(input.face_a),      d.upload(input.face_b),
              d.allocate<double>(ref_.nc), d.allocate<double>(ref_.nc), d.allocate<double>(ref_.nc),
              d.allocate<Face>(ref_.nf),   input.min_quality,           min_cosine,
              input.max_skewness,          input.max_expansion};
    }

    // Aucun aller-retour CPU. Le masque device *invalid est remis à zéro par
    // le premier noyau. Il doit être pris en compte avant d'exploiter l'état.
    void update(const double* controls, int* invalid, int j = -1, double h = 0.0,
                cudaStream_t stream = nullptr) {
        if (!controls || !invalid || j < -1 || j >= static_cast<int>(2 * s_.count) ||
            !std::isfinite(h) || (j < 0 && h != 0.0))
            throw std::invalid_argument("perturbation du maillage CUDA invalide");
        constexpr auto b = geometry::block_size;
        const Id n = s_.ne > s_.nu + s_.nl ? s_.ne : s_.nu + s_.nl;
        geometry::prepare_controls<<<1, 256, 0, stream>>>(s_, controls, j, h, invalid);
        geometry::checked(cudaGetLastError());
        geometry::move_wall<<<geometry::groups(s_.nw), b, 0, stream>>>(s_);
        geometry::checked(cudaGetLastError());
        geometry::extend_and_check<<<geometry::groups(n), b, 0, stream>>>(s_, invalid);
        geometry::checked(cudaGetLastError());
        geometry::cells<<<geometry::groups(ref_.nc), b, 0, stream>>>(s_, m_, ref_, invalid);
        geometry::checked(cudaGetLastError());
        geometry::faces<<<geometry::groups(ref_.nf), b, 0, stream>>>(s_, m_, ref_, invalid);
        geometry::checked(cudaGetLastError());
    }

    [[nodiscard]] Grid grid() const {
        return {ref_.nc, ref_.nf, ref_.offsets, ref_.faces, m_.volume, m_.face};
    }
    [[nodiscard]] const double* x() const { return s_.x; }
    [[nodiscard]] const double* y() const { return s_.y; }
};

}  // namespace pde::volume::detail
