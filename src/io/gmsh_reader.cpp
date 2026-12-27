#include "pde/io/gmsh_reader.hpp"

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pde {
namespace {

struct ImportedMesh {
    double version{0.0};
    std::vector<double> node_x;
    std::vector<double> node_y;
    std::unordered_map<std::uint64_t, Index> node_by_tag;
    std::vector<std::vector<Index>> cells;
    std::vector<BoundaryEdge> boundaries;
    std::unordered_map<std::int32_t, std::string> physical_names;
    std::unordered_map<std::int64_t, std::int32_t> curve_physical_tag;
};

template <typename Value>
Value read_value(std::istream& input, const char* description) {
    Value value{};
    if (!(input >> value)) {
        throw std::runtime_error(std::string("fichier Gmsh tronqué pendant la lecture de ") +
                                 description);
    }
    return value;
}

void expect(std::istream& input, const std::string& expected) {
    const auto token = read_value<std::string>(input, expected.c_str());
    if (token != expected) {
        throw std::runtime_error("section Gmsh invalide : attendu " + expected + ", reçu " + token);
    }
}

Index local_node(const ImportedMesh& imported, std::uint64_t tag) {
    const auto iterator = imported.node_by_tag.find(tag);
    if (iterator == imported.node_by_tag.end()) {
        throw std::runtime_error("un élément Gmsh référence un nœud absent");
    }
    return iterator->second;
}

std::size_t gmsh_node_count(int element_type) {
    switch (element_type) {
        case 1:
            return 2;  // line 2
        case 2:
            return 3;  // triangle 3
        case 3:
            return 4;  // quadrangle 4
        case 4:
            return 4;  // tetrahedron 4
        case 5:
            return 8;  // hexahedron 8
        case 6:
            return 6;  // prism 6
        case 7:
            return 5;  // pyramid 5
        case 8:
            return 3;  // line 3
        case 9:
            return 6;  // triangle 6
        case 10:
            return 9;  // quadrangle 9
        case 11:
            return 10;  // tetrahedron 10
        case 15:
            return 1;  // point
        case 16:
            return 8;  // quadrangle 8
        default:
            throw std::runtime_error("type d'élément Gmsh inconnu ou non géré : " +
                                     std::to_string(element_type));
    }
}

void read_mesh_format(std::istream& input, ImportedMesh& imported) {
    imported.version = read_value<double>(input, "la version MSH");
    const int binary = read_value<int>(input, "le mode MSH");
    static_cast<void>(read_value<int>(input, "la taille des flottants MSH"));
    if (binary != 0) {
        throw std::runtime_error("les fichiers Gmsh binaires ne sont pas encore pris en charge");
    }
    if (imported.version != 2.2 && imported.version != 4.1) {
        throw std::runtime_error("version Gmsh non prise en charge : " +
                                 std::to_string(imported.version));
    }
    expect(input, "$EndMeshFormat");
}

void read_physical_names(std::istream& input, ImportedMesh& imported) {
    const auto count = read_value<std::size_t>(input, "PhysicalNames");
    for (std::size_t index = 0; index < count; ++index) {
        const int dimension = read_value<int>(input, "la dimension d'un groupe physique");
        const auto tag = read_value<std::int32_t>(input, "l'étiquette d'un groupe physique");
        std::string name;
        if (!(input >> std::quoted(name))) {
            throw std::runtime_error("nom de groupe physique Gmsh invalide");
        }
        if (dimension == 1) {
            imported.physical_names[tag] = std::move(name);
        }
    }
    expect(input, "$EndPhysicalNames");
}

void read_entity(std::istream& input, int dimension, ImportedMesh& imported) {
    const auto entity_tag = read_value<std::int64_t>(input, "l'étiquette d'une entité");
    if (dimension == 0) {
        static_cast<void>(read_value<double>(input, "x d'un point"));
        static_cast<void>(read_value<double>(input, "y d'un point"));
        static_cast<void>(read_value<double>(input, "z d'un point"));
    } else {
        for (int coordinate = 0; coordinate < 6; ++coordinate) {
            static_cast<void>(read_value<double>(input, "la boîte englobante d'une entité"));
        }
    }
    const auto physical_count =
        read_value<std::size_t>(input, "les groupes physiques d'une entité");
    std::int32_t first_physical_tag = 0;
    for (std::size_t physical = 0; physical < physical_count; ++physical) {
        const auto tag = read_value<std::int32_t>(input, "un groupe physique d'entité");
        if (physical == 0U) {
            first_physical_tag = tag;
        }
    }
    if (dimension == 1) {
        imported.curve_physical_tag[entity_tag] = first_physical_tag;
    }
    if (dimension > 0) {
        const auto boundary_count = read_value<std::size_t>(input, "les frontières d'une entité");
        for (std::size_t boundary = 0; boundary < boundary_count; ++boundary) {
            static_cast<void>(read_value<std::int64_t>(input, "une frontière d'entité"));
        }
    }
}

void read_entities(std::istream& input, ImportedMesh& imported) {
    const auto point_count = read_value<std::size_t>(input, "le nombre de points");
    const auto curve_count = read_value<std::size_t>(input, "le nombre de courbes");
    const auto surface_count = read_value<std::size_t>(input, "le nombre de surfaces");
    const auto volume_count = read_value<std::size_t>(input, "le nombre de volumes");
    for (std::size_t index = 0; index < point_count; ++index) {
        read_entity(input, 0, imported);
    }
    for (std::size_t index = 0; index < curve_count; ++index) {
        read_entity(input, 1, imported);
    }
    for (std::size_t index = 0; index < surface_count; ++index) {
        read_entity(input, 2, imported);
    }
    for (std::size_t index = 0; index < volume_count; ++index) {
        read_entity(input, 3, imported);
    }
    expect(input, "$EndEntities");
}

void add_node(ImportedMesh& imported, std::uint64_t tag, double x, double y) {
    if (imported.node_x.size() >= invalid_index) {
        throw std::runtime_error("le maillage dépasse la capacité des identifiants 32 bits");
    }
    const auto id = static_cast<Index>(imported.node_x.size());
    if (!imported.node_by_tag.emplace(tag, id).second) {
        throw std::runtime_error("étiquette de nœud Gmsh dupliquée");
    }
    imported.node_x.push_back(x);
    imported.node_y.push_back(y);
}

void read_nodes_v2(std::istream& input, ImportedMesh& imported) {
    const auto node_count = read_value<std::size_t>(input, "le nombre de nœuds");
    imported.node_x.reserve(node_count);
    imported.node_y.reserve(node_count);
    imported.node_by_tag.reserve(node_count);
    for (std::size_t index = 0; index < node_count; ++index) {
        const auto tag = read_value<std::uint64_t>(input, "une étiquette de nœud");
        const double x = read_value<double>(input, "x d'un nœud");
        const double y = read_value<double>(input, "y d'un nœud");
        static_cast<void>(read_value<double>(input, "z d'un nœud"));
        add_node(imported, tag, x, y);
    }
    expect(input, "$EndNodes");
}

void read_nodes_v4(std::istream& input, ImportedMesh& imported) {
    const auto block_count = read_value<std::size_t>(input, "le nombre de blocs de nœuds");
    const auto node_count = read_value<std::size_t>(input, "le nombre de nœuds");
    static_cast<void>(read_value<std::uint64_t>(input, "l'étiquette minimale de nœud"));
    static_cast<void>(read_value<std::uint64_t>(input, "l'étiquette maximale de nœud"));
    imported.node_x.reserve(node_count);
    imported.node_y.reserve(node_count);
    imported.node_by_tag.reserve(node_count);
    for (std::size_t block = 0; block < block_count; ++block) {
        const int entity_dimension = read_value<int>(input, "la dimension d'un bloc de nœuds");
        static_cast<void>(read_value<std::int64_t>(input, "l'entité d'un bloc de nœuds"));
        const int parametric = read_value<int>(input, "le mode paramétrique d'un bloc de nœuds");
        const auto block_node_count =
            read_value<std::size_t>(input, "la taille d'un bloc de nœuds");
        std::vector<std::uint64_t> tags(block_node_count);
        for (auto& tag : tags) {
            tag = read_value<std::uint64_t>(input, "une étiquette de nœud");
        }
        for (const auto tag : tags) {
            const double x = read_value<double>(input, "x d'un nœud");
            const double y = read_value<double>(input, "y d'un nœud");
            static_cast<void>(read_value<double>(input, "z d'un nœud"));
            if (parametric != 0) {
                for (int coordinate = 0; coordinate < entity_dimension; ++coordinate) {
                    static_cast<void>(read_value<double>(input, "une coordonnée paramétrique"));
                }
            }
            add_node(imported, tag, x, y);
        }
    }
    if (imported.node_x.size() != node_count) {
        throw std::runtime_error("le nombre de nœuds Gmsh annoncé ne correspond pas aux blocs");
    }
    expect(input, "$EndNodes");
}

void add_element(ImportedMesh& imported, int dimension, int element_type, std::int32_t physical_tag,
                 const std::vector<std::uint64_t>& node_tags) {
    if (dimension == 1) {
        if (element_type != 1 || node_tags.size() != 2U) {
            throw std::runtime_error(
                "seules les frontières linéaires à deux nœuds sont prises en charge");
        }
        if (physical_tag == 0) {
            physical_tag = 1;
            imported.physical_names.try_emplace(1, "Boundary");
        }
        imported.boundaries.push_back(
            {local_node(imported, node_tags[0]), local_node(imported, node_tags[1]), physical_tag});
    } else if (dimension == 2) {
        if (element_type != 2 && element_type != 3) {
            throw std::runtime_error(
                "seuls les triangles et quadrilatères linéaires sont pris en charge");
        }
        std::vector<Index> nodes;
        nodes.reserve(node_tags.size());
        for (const auto tag : node_tags) {
            nodes.push_back(local_node(imported, tag));
        }
        imported.cells.push_back(std::move(nodes));
    } else if (dimension == 3) {
        throw std::runtime_error(
            "le fichier contient des éléments volumiques, mais le solveur actif est 2D");
    }
}

int element_dimension(int element_type) {
    switch (element_type) {
        case 15:
            return 0;
        case 1:
        case 8:
            return 1;
        case 2:
        case 3:
        case 9:
        case 10:
        case 16:
            return 2;
        case 4:
        case 5:
        case 6:
        case 7:
        case 11:
            return 3;
        default:
            throw std::runtime_error("dimension inconnue pour le type d'élément Gmsh " +
                                     std::to_string(element_type));
    }
}

void read_elements_v2(std::istream& input, ImportedMesh& imported) {
    const auto element_count = read_value<std::size_t>(input, "le nombre d'éléments");
    for (std::size_t index = 0; index < element_count; ++index) {
        static_cast<void>(read_value<std::uint64_t>(input, "une étiquette d'élément"));
        const int element_type = read_value<int>(input, "un type d'élément");
        const auto tag_count = read_value<std::size_t>(input, "le nombre d'étiquettes d'élément");
        std::int32_t physical_tag = 0;
        for (std::size_t tag_index = 0; tag_index < tag_count; ++tag_index) {
            const auto tag = read_value<std::int32_t>(input, "une étiquette d'élément");
            if (tag_index == 0U) {
                physical_tag = tag;
            }
        }
        std::vector<std::uint64_t> nodes(gmsh_node_count(element_type));
        for (auto& node : nodes) {
            node = read_value<std::uint64_t>(input, "un nœud d'élément");
        }
        add_element(imported, element_dimension(element_type), element_type, physical_tag, nodes);
    }
    expect(input, "$EndElements");
}

void read_elements_v4(std::istream& input, ImportedMesh& imported) {
    const auto block_count = read_value<std::size_t>(input, "le nombre de blocs d'éléments");
    const auto element_count = read_value<std::size_t>(input, "le nombre d'éléments");
    static_cast<void>(read_value<std::uint64_t>(input, "l'étiquette minimale d'élément"));
    static_cast<void>(read_value<std::uint64_t>(input, "l'étiquette maximale d'élément"));
    std::size_t elements_read = 0;
    for (std::size_t block = 0; block < block_count; ++block) {
        const int entity_dimension = read_value<int>(input, "la dimension d'un bloc d'éléments");
        const auto entity_tag = read_value<std::int64_t>(input, "l'entité d'un bloc d'éléments");
        const int element_type = read_value<int>(input, "le type d'un bloc d'éléments");
        const auto block_element_count =
            read_value<std::size_t>(input, "la taille d'un bloc d'éléments");
        const auto physical_iterator = imported.curve_physical_tag.find(entity_tag);
        const std::int32_t physical_tag =
            entity_dimension == 1 && physical_iterator != imported.curve_physical_tag.end()
                ? physical_iterator->second
                : 0;
        const auto nodes_per_element = gmsh_node_count(element_type);
        for (std::size_t element = 0; element < block_element_count; ++element) {
            static_cast<void>(read_value<std::uint64_t>(input, "une étiquette d'élément"));
            std::vector<std::uint64_t> nodes(nodes_per_element);
            for (auto& node : nodes) {
                node = read_value<std::uint64_t>(input, "un nœud d'élément");
            }
            add_element(imported, entity_dimension, element_type, physical_tag, nodes);
            ++elements_read;
        }
    }
    if (elements_read != element_count) {
        throw std::runtime_error("le nombre d'éléments Gmsh annoncé ne correspond pas aux blocs");
    }
    expect(input, "$EndElements");
}

void skip_section(std::istream& input, const std::string& section) {
    const std::string end_token = "$End" + section.substr(1U);
    std::string token;
    while (input >> token) {
        if (token == end_token) {
            return;
        }
    }
    throw std::runtime_error("section Gmsh non terminée : " + section);
}

}  // namespace

Mesh2d GmshReader::read(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("impossible d'ouvrir le maillage Gmsh : " + path.string());
    }

    ImportedMesh imported;
    std::string section;
    while (input >> section) {
        if (section == "$MeshFormat") {
            read_mesh_format(input, imported);
        } else if (section == "$PhysicalNames") {
            read_physical_names(input, imported);
        } else if (section == "$Entities") {
            read_entities(input, imported);
        } else if (section == "$Nodes") {
            if (imported.version == 2.2) {
                read_nodes_v2(input, imported);
            } else if (imported.version == 4.1) {
                read_nodes_v4(input, imported);
            } else {
                throw std::runtime_error("$MeshFormat doit précéder $Nodes");
            }
        } else if (section == "$Elements") {
            if (imported.node_x.empty()) {
                throw std::runtime_error("$Nodes doit précéder $Elements");
            }
            if (imported.version == 2.2) {
                read_elements_v2(input, imported);
            } else {
                read_elements_v4(input, imported);
            }
        } else if (!section.empty() && section.front() == '$' && !section.starts_with("$End")) {
            skip_section(input, section);
        } else {
            throw std::runtime_error("jeton inattendu dans le fichier Gmsh : " + section);
        }
    }

    if (imported.version == 0.0 || imported.node_x.empty() || imported.cells.empty()) {
        throw std::runtime_error("le fichier Gmsh ne contient pas un maillage 2D exploitable");
    }
    return build_mesh_2d(std::move(imported.node_x), std::move(imported.node_y), imported.cells,
                         imported.boundaries, std::move(imported.physical_names));
}

}  // namespace pde
