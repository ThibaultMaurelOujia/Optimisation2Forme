#include "pde/coupling/fluid_structure.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pde {
namespace {

struct BucketKey {
    std::int64_t x{0};
    std::int64_t y{0};

    [[nodiscard]] bool operator==(const BucketKey&) const noexcept = default;
};

struct BucketHash {
    [[nodiscard]] std::size_t operator()(const BucketKey& key) const noexcept {
        const auto x = static_cast<std::uint64_t>(key.x);
        const auto y = static_cast<std::uint64_t>(key.y);
        const std::uint64_t mixed = x ^ (y + 0x9e3779b97f4a7c15ULL + (x << 6U) + (x >> 2U));
        return static_cast<std::size_t>(mixed);
    }
};

struct StructuralFace {
    Index face{invalid_index};
    bool matched{false};
};

bool contains_tag(std::span<const std::int32_t> tags, std::int32_t tag) {
    return tags.empty() || std::find(tags.begin(), tags.end(), tag) != tags.end();
}

void validate_vector(Vec2 value, const char* description) {
    if (!std::isfinite(value.x) || !std::isfinite(value.y)) {
        throw std::invalid_argument(std::string(description) + " non finie");
    }
}

std::int64_t bucket_coordinate(double value, double tolerance) {
    const double scaled = std::floor(value / tolerance);
    constexpr double safe_limit = static_cast<double>(std::numeric_limits<std::int64_t>::max() / 4);
    if (!std::isfinite(scaled) || std::abs(scaled) > safe_limit) {
        throw std::invalid_argument("coordonnée incompatible avec la tolérance de transfert");
    }
    return static_cast<std::int64_t>(scaled);
}

BucketKey face_bucket(const Mesh2d& mesh, Index face, double tolerance) {
    return {bucket_coordinate(mesh.face_x[face], tolerance),
            bucket_coordinate(mesh.face_y[face], tolerance)};
}

double endpoint_gap(const Mesh2d& fluid_mesh, Index fluid_face, const Mesh2d& structural_mesh,
                    Index structural_face) {
    const Index fluid_a = fluid_mesh.face_node_a[fluid_face];
    const Index fluid_b = fluid_mesh.face_node_b[fluid_face];
    const Index structural_a = structural_mesh.face_node_a[structural_face];
    const Index structural_b = structural_mesh.face_node_b[structural_face];
    const Vec2 fa{fluid_mesh.node_x[fluid_a], fluid_mesh.node_y[fluid_a]};
    const Vec2 fb{fluid_mesh.node_x[fluid_b], fluid_mesh.node_y[fluid_b]};
    const Vec2 sa{structural_mesh.node_x[structural_a], structural_mesh.node_y[structural_a]};
    const Vec2 sb{structural_mesh.node_x[structural_b], structural_mesh.node_y[structural_b]};
    const double direct = std::max(norm(fa - sa), norm(fb - sb));
    const double reversed = std::max(norm(fa - sb), norm(fb - sa));
    return std::min(direct, reversed);
}

double moment_z(Vec2 position, Vec2 force) noexcept {
    return position.x * force.y - position.y * force.x;
}

void require_conservation(double actual, double expected, double scale,
                          double geometric_error_bound, const char* description) {
    const double tolerance = geometric_error_bound +
                             2048.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, scale);
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string("transfert non conservatif : ") + description);
    }
}

}  // namespace

ConformalInterfaceMap build_conformal_interface_map(
    const Mesh2d& fluid_mesh, std::span<const WallFaceLoad> fluid_loads,
    const Mesh2d& structural_mesh, std::span<const std::int32_t> structural_boundary_tags,
    double coordinate_tolerance) {
    fluid_mesh.validate();
    structural_mesh.validate();
    if (fluid_loads.empty()) {
        throw std::invalid_argument("le transfert exige au moins une charge de paroi");
    }
    if (!(coordinate_tolerance > 0.0) || !std::isfinite(coordinate_tolerance)) {
        throw std::invalid_argument("tolérance de transfert non positive ou non finie");
    }

    std::vector<StructuralFace> structural_faces;
    structural_faces.reserve(structural_mesh.face_count());
    std::unordered_map<BucketKey, std::vector<std::size_t>, BucketHash> faces_by_bucket;
    for (Index face = 0; face < structural_mesh.face_count(); ++face) {
        if (structural_mesh.face_neighbour[face] != invalid_index ||
            !contains_tag(structural_boundary_tags, structural_mesh.face_boundary_tag[face])) {
            continue;
        }
        const std::size_t local_face = structural_faces.size();
        structural_faces.push_back({face, false});
        faces_by_bucket[face_bucket(structural_mesh, face, coordinate_tolerance)].push_back(
            local_face);
    }
    if (structural_faces.size() != fluid_loads.size()) {
        throw std::invalid_argument(
            "interfaces fluide et structure non conformes : nombres d'arêtes différents");
    }

    ConformalInterfaceMap interface_map;
    interface_map.face_pairs.reserve(fluid_loads.size());
    interface_map.fluid_face_count = fluid_mesh.face_count();
    interface_map.structural_face_count = structural_mesh.face_count();
    interface_map.structural_node_count = structural_mesh.node_count();
    interface_map.coordinate_tolerance = coordinate_tolerance;
    for (const WallFaceLoad& load : fluid_loads) {
        if (load.face >= fluid_mesh.face_count() ||
            fluid_mesh.face_neighbour[load.face] != invalid_index ||
            fluid_mesh.face_boundary_tag[load.face] != load.boundary_tag) {
            throw std::invalid_argument("charge de face fluide incohérente avec le maillage");
        }
        validate_vector(load.pressure_force, "force de pression");
        validate_vector(load.viscous_force, "force visqueuse");
        const Vec2 force = load.total_force();
        validate_vector(force, "force totale");

        const BucketKey fluid_bucket = face_bucket(fluid_mesh, load.face, coordinate_tolerance);
        std::size_t best_local_face = structural_faces.size();
        double best_gap = std::numeric_limits<double>::infinity();
        bool ambiguous = false;
        for (std::int64_t offset_y = -1; offset_y <= 1; ++offset_y) {
            for (std::int64_t offset_x = -1; offset_x <= 1; ++offset_x) {
                const auto bucket =
                    faces_by_bucket.find({fluid_bucket.x + offset_x, fluid_bucket.y + offset_y});
                if (bucket == faces_by_bucket.end()) {
                    continue;
                }
                for (const std::size_t local_face : bucket->second) {
                    const double gap = endpoint_gap(fluid_mesh, load.face, structural_mesh,
                                                    structural_faces[local_face].face);
                    if (gap < best_gap) {
                        ambiguous = false;
                        best_gap = gap;
                        best_local_face = local_face;
                    } else if (gap <= coordinate_tolerance &&
                               std::abs(gap - best_gap) <=
                                   64.0 * std::numeric_limits<double>::epsilon() *
                                       coordinate_tolerance) {
                        ambiguous = true;
                    }
                }
            }
        }
        if (best_local_face == structural_faces.size() || best_gap > coordinate_tolerance) {
            throw std::invalid_argument(
                "interfaces fluide et structure non conformes : arête sans correspondance");
        }
        if (ambiguous || structural_faces[best_local_face].matched) {
            throw std::invalid_argument(
                "interfaces fluide et structure ambiguës : correspondance non bijective");
        }
        structural_faces[best_local_face].matched = true;
        const Index structural_face = structural_faces[best_local_face].face;
        interface_map.face_pairs.push_back({load.face, structural_face, best_gap});
        interface_map.maximum_endpoint_gap = std::max(interface_map.maximum_endpoint_gap, best_gap);
    }

    if (std::any_of(structural_faces.begin(), structural_faces.end(),
                    [](const StructuralFace& face) { return !face.matched; })) {
        throw std::invalid_argument(
            "interfaces fluide et structure non conformes : arête structure non chargée");
    }
    return interface_map;
}

static ConformalLoadTransferResult transfer_conformal_wall_loads_impl(
    const Mesh2d& fluid_mesh, std::span<const WallFaceLoad> fluid_loads,
    const Mesh2d& structural_mesh, const ConformalInterfaceMap& interface_map,
    const QuadraticInterfaceDofs* quadratic_dofs) {
    if (interface_map.fluid_face_count != fluid_mesh.face_count() ||
        interface_map.structural_face_count != structural_mesh.face_count() ||
        interface_map.structural_node_count != structural_mesh.node_count() ||
        interface_map.face_pairs.size() != fluid_loads.size() ||
        !(interface_map.coordinate_tolerance > 0.0) ||
        !std::isfinite(interface_map.coordinate_tolerance) ||
        !(interface_map.maximum_endpoint_gap >= 0.0) ||
        !std::isfinite(interface_map.maximum_endpoint_gap)) {
        throw std::invalid_argument("appariement conforme incompatible avec les maillages");
    }

    std::size_t structural_node_count = structural_mesh.node_count();
    if (quadratic_dofs != nullptr) {
        if (quadratic_dofs->face_midpoint_node.size() != structural_mesh.face_count() ||
            quadratic_dofs->node_x.size() != quadratic_dofs->node_y.size() ||
            quadratic_dofs->node_x.size() <= structural_mesh.node_count()) {
            throw std::invalid_argument(
                "ddl quadratiques incompatibles avec le maillage structure");
        }
        structural_node_count = quadratic_dofs->node_x.size();
        for (std::size_t node = 0U; node < structural_node_count; ++node) {
            if (!std::isfinite(quadratic_dofs->node_x[node]) ||
                !std::isfinite(quadratic_dofs->node_y[node])) {
                throw std::invalid_argument("coordonnée de ddl quadratique non finie");
            }
        }
    }

    ConformalLoadTransferResult result;
    result.nodal_force = Field<2U>(structural_node_count, 0.0);
    result.maximum_endpoint_gap = interface_map.maximum_endpoint_gap;
    double force_scale_x = 0.0;
    double force_scale_y = 0.0;
    double force_norm_scale = 0.0;
    double moment_scale = 0.0;
    for (std::size_t pair_index = 0U; pair_index < interface_map.face_pairs.size(); ++pair_index) {
        const ConformalInterfaceFacePair& pair = interface_map.face_pairs[pair_index];
        const WallFaceLoad& load = fluid_loads[pair_index];
        if (pair.fluid_face >= fluid_mesh.face_count() ||
            pair.structural_face >= structural_mesh.face_count() || pair.endpoint_gap < 0.0 ||
            !std::isfinite(pair.endpoint_gap) ||
            pair.endpoint_gap > interface_map.coordinate_tolerance ||
            load.face != pair.fluid_face || fluid_mesh.face_neighbour[load.face] != invalid_index ||
            fluid_mesh.face_boundary_tag[load.face] != load.boundary_tag ||
            structural_mesh.face_neighbour[pair.structural_face] != invalid_index) {
            throw std::invalid_argument(
                "charges ou appariement incohérents avec l'interface conforme");
        }
        validate_vector(load.pressure_force, "force de pression");
        validate_vector(load.viscous_force, "force visqueuse");
        const Vec2 force = load.total_force();
        validate_vector(force, "force totale");

        const Index node_a = structural_mesh.face_node_a[pair.structural_face];
        const Index node_b = structural_mesh.face_node_b[pair.structural_face];
        if (quadratic_dofs == nullptr) {
            const Vec2 half_force = 0.5 * force;
            result.nodal_force(0U, node_a) += half_force.x;
            result.nodal_force(1U, node_a) += half_force.y;
            result.nodal_force(0U, node_b) += half_force.x;
            result.nodal_force(1U, node_b) += half_force.y;
        } else {
            const Index midpoint = quadratic_dofs->face_midpoint_node[pair.structural_face];
            if (midpoint >= structural_node_count || midpoint == node_a || midpoint == node_b) {
                throw std::invalid_argument("ddl de milieu d'arête quadratique invalide");
            }
            const double expected_x =
                0.5 * (structural_mesh.node_x[node_a] + structural_mesh.node_x[node_b]);
            const double expected_y =
                0.5 * (structural_mesh.node_y[node_a] + structural_mesh.node_y[node_b]);
            if (quadratic_dofs->node_x[midpoint] != expected_x ||
                quadratic_dofs->node_y[midpoint] != expected_y) {
                throw std::invalid_argument(
                    "ddl quadratique de peau différent du milieu de l'arête conforme");
            }
            constexpr double endpoint_weight = 1.0 / 6.0;
            constexpr double midpoint_weight = 2.0 / 3.0;
            result.nodal_force(0U, node_a) += endpoint_weight * force.x;
            result.nodal_force(1U, node_a) += endpoint_weight * force.y;
            result.nodal_force(0U, node_b) += endpoint_weight * force.x;
            result.nodal_force(1U, node_b) += endpoint_weight * force.y;
            result.nodal_force(0U, midpoint) += midpoint_weight * force.x;
            result.nodal_force(1U, midpoint) += midpoint_weight * force.y;
        }

        const Vec2 fluid_position = fluid_mesh.face_center(load.face);
        result.fluid_force = result.fluid_force + force;
        const double face_moment = moment_z(fluid_position, force);
        if (!std::isfinite(face_moment)) {
            throw std::invalid_argument("moment de face fluide non fini");
        }
        result.fluid_moment_z += face_moment;
        force_scale_x += std::abs(force.x);
        force_scale_y += std::abs(force.y);
        force_norm_scale += norm(force);
        moment_scale += std::abs(face_moment);
        if (!std::isfinite(result.fluid_force.x) || !std::isfinite(result.fluid_force.y) ||
            !std::isfinite(result.fluid_moment_z) || !std::isfinite(force_scale_x) ||
            !std::isfinite(force_scale_y) || !std::isfinite(force_norm_scale) ||
            !std::isfinite(moment_scale)) {
            throw std::invalid_argument("accumulation de charges fluide non finie");
        }
        ++result.matched_face_count;
    }

    for (Index node = 0U; node < structural_node_count; ++node) {
        const Vec2 nodal_force{result.nodal_force(0U, node), result.nodal_force(1U, node)};
        const Vec2 position =
            quadratic_dofs == nullptr
                ? Vec2{structural_mesh.node_x[node], structural_mesh.node_y[node]}
                : Vec2{quadratic_dofs->node_x[node], quadratic_dofs->node_y[node]};
        result.structural_force = result.structural_force + nodal_force;
        result.structural_moment_z += moment_z(position, nodal_force);
    }
    if (!std::isfinite(result.structural_force.x) || !std::isfinite(result.structural_force.y) ||
        !std::isfinite(result.structural_moment_z)) {
        throw std::runtime_error("accumulation de charges structure non finie");
    }
    require_conservation(result.structural_force.x, result.fluid_force.x, force_scale_x, 0.0,
                         "force x");
    require_conservation(result.structural_force.y, result.fluid_force.y, force_scale_y, 0.0,
                         "force y");
    // La force est conservée algébriquement. Pour le moment, les points
    // d'application sont les milieux de deux arêtes dont les extrémités ne
    // coïncident qu'à coordinate_tolerance près. L'écart maximal admissible
    // est donc delta_x * somme(|F_face|), en plus des arrondis de sommation.
    require_conservation(result.structural_moment_z, result.fluid_moment_z, moment_scale,
                         result.maximum_endpoint_gap * force_norm_scale, "moment z");
    return result;
}

ConformalLoadTransferResult transfer_conformal_wall_loads(
    const Mesh2d& fluid_mesh, std::span<const WallFaceLoad> fluid_loads,
    const Mesh2d& structural_mesh, const ConformalInterfaceMap& interface_map) {
    return transfer_conformal_wall_loads_impl(fluid_mesh, fluid_loads, structural_mesh,
                                              interface_map, nullptr);
}

ConformalLoadTransferResult transfer_conformal_wall_loads_p2(
    const Mesh2d& fluid_mesh, std::span<const WallFaceLoad> fluid_loads,
    const Mesh2d& structural_mesh, const ConformalInterfaceMap& interface_map,
    QuadraticInterfaceDofs quadratic_dofs) {
    return transfer_conformal_wall_loads_impl(fluid_mesh, fluid_loads, structural_mesh,
                                              interface_map, &quadratic_dofs);
}

ConformalLoadTransferResult transfer_conformal_wall_loads(
    const Mesh2d& fluid_mesh, std::span<const WallFaceLoad> fluid_loads,
    const Mesh2d& structural_mesh, std::span<const std::int32_t> structural_boundary_tags,
    double coordinate_tolerance) {
    const ConformalInterfaceMap interface_map = build_conformal_interface_map(
        fluid_mesh, fluid_loads, structural_mesh, structural_boundary_tags, coordinate_tolerance);
    return transfer_conformal_wall_loads(fluid_mesh, fluid_loads, structural_mesh, interface_map);
}

}  // namespace pde
