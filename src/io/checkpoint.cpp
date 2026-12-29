#include "pde/io/checkpoint.hpp"

#if defined(_WIN32)
#include "windows_temporary_file.hpp"
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace pde {
namespace {

using ByteBuffer = std::vector<std::uint8_t>;

constexpr std::array<std::uint8_t, 8U> checkpoint_magic{'P', 'D', 'E', 'C', 'H', 'K', '\r', '\n'};
constexpr std::uint16_t checkpoint_major_version = 1U;
constexpr std::uint16_t checkpoint_minor_version = 0U;
constexpr std::uint32_t checkpoint_endian_marker = 0x01020304U;
constexpr std::uint32_t checkpoint_dimension = 2U;
constexpr std::uint32_t checkpoint_component_count =
    static_cast<std::uint32_t>(compressible_component_count);
constexpr std::size_t maximum_configuration_size = 1024U * 1024U;
constexpr std::size_t maximum_boundary_name_size = 1024U * 1024U;
constexpr std::uintmax_t maximum_checkpoint_file_size = std::uintmax_t{8U} * 1024U * 1024U * 1024U;

template <typename Unsigned>
void append_unsigned(ByteBuffer& bytes, Unsigned value) {
    static_assert(std::is_unsigned_v<Unsigned>);
    for (std::size_t byte = 0U; byte < sizeof(Unsigned); ++byte) {
        const auto shift = static_cast<unsigned int>(8U * byte);
        bytes.push_back(static_cast<std::uint8_t>((value >> shift) & static_cast<Unsigned>(0xffU)));
    }
}

void append_signed_32(ByteBuffer& bytes, std::int32_t value) {
    append_unsigned(bytes, std::bit_cast<std::uint32_t>(value));
}

void append_double(ByteBuffer& bytes, double value) {
    static_assert(sizeof(double) == sizeof(std::uint64_t));
    static_assert(std::numeric_limits<double>::is_iec559);
    append_unsigned(bytes, std::bit_cast<std::uint64_t>(value));
}

void append_bytes(ByteBuffer& destination, std::span<const std::uint8_t> source) {
    destination.insert(destination.end(), source.begin(), source.end());
}

void append_string(ByteBuffer& destination, std::string_view source) {
    const auto* begin = reinterpret_cast<const std::uint8_t*>(source.data());
    append_bytes(destination, {begin, source.size()});
}

std::size_t checked_size(std::uint64_t value, const char* description) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error(std::string(description) + " dépasse la taille adressable");
    }
    return static_cast<std::size_t>(value);
}

std::uint64_t checked_u64(std::size_t value, const char* description) {
    if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
        if (value > static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max())) {
            throw std::runtime_error(std::string(description) + " dépasse le format checkpoint");
        }
    }
    return static_cast<std::uint64_t>(value);
}

class ByteReader {
   public:
    explicit ByteReader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

    template <typename Unsigned>
    [[nodiscard]] Unsigned read_unsigned(const char* description) {
        static_assert(std::is_unsigned_v<Unsigned>);
        static_assert(sizeof(Unsigned) <= sizeof(std::uint64_t));
        require(sizeof(Unsigned), description);
        std::uint64_t value = 0U;
        for (std::size_t byte = 0U; byte < sizeof(Unsigned); ++byte) {
            const auto shift = static_cast<unsigned int>(8U * byte);
            value |= static_cast<std::uint64_t>(bytes_[offset_ + byte]) << shift;
        }
        offset_ += sizeof(Unsigned);
        return static_cast<Unsigned>(value);
    }

    [[nodiscard]] std::int32_t read_signed_32(const char* description) {
        return std::bit_cast<std::int32_t>(read_unsigned<std::uint32_t>(description));
    }

    [[nodiscard]] double read_double(const char* description) {
        return std::bit_cast<double>(read_unsigned<std::uint64_t>(description));
    }

    [[nodiscard]] std::span<const std::uint8_t> read_bytes(std::size_t count,
                                                           const char* description) {
        require(count, description);
        const auto result = bytes_.subspan(offset_, count);
        offset_ += count;
        return result;
    }

    [[nodiscard]] std::string read_string(std::size_t count, const char* description) {
        const auto bytes = read_bytes(count, description);
        return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    }

    [[nodiscard]] std::size_t offset() const noexcept { return offset_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return bytes_.size() - offset_; }

    void require_exhausted(const char* description) const {
        if (remaining() != 0U) {
            throw std::runtime_error(std::string(description) + " contient des octets superflus");
        }
    }

   private:
    void require(std::size_t count, const char* description) const {
        if (count > remaining()) {
            throw std::runtime_error(std::string("checkpoint tronqué pendant la lecture de ") +
                                     description);
        }
    }

    std::span<const std::uint8_t> bytes_;
    std::size_t offset_{0U};
};

constexpr std::array<std::uint32_t, 64U> sha256_constants{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
    0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
    0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
    0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
    0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
    0xc67178f2U};

CheckpointFingerprint sha256(std::span<const std::uint8_t> input) {
    if (input.size() > std::numeric_limits<std::uint64_t>::max() / 8U) {
        throw std::runtime_error("contenu trop grand pour SHA-256");
    }
    ByteBuffer padded(input.begin(), input.end());
    padded.push_back(0x80U);
    while (padded.size() % 64U != 56U) {
        padded.push_back(0U);
    }
    const std::uint64_t bit_count = static_cast<std::uint64_t>(input.size()) * 8U;
    for (int shift = 56; shift >= 0; shift -= 8) {
        padded.push_back(static_cast<std::uint8_t>(bit_count >> static_cast<unsigned int>(shift)));
    }

    std::array<std::uint32_t, 8U> hash{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                                       0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    std::array<std::uint32_t, 64U> words{};
    for (std::size_t block = 0U; block < padded.size(); block += 64U) {
        for (std::size_t word = 0U; word < 16U; ++word) {
            const std::size_t start = block + 4U * word;
            words[word] = (static_cast<std::uint32_t>(padded[start]) << 24U) |
                          (static_cast<std::uint32_t>(padded[start + 1U]) << 16U) |
                          (static_cast<std::uint32_t>(padded[start + 2U]) << 8U) |
                          static_cast<std::uint32_t>(padded[start + 3U]);
        }
        for (std::size_t word = 16U; word < words.size(); ++word) {
            const std::uint32_t first = std::rotr(words[word - 15U], 7) ^
                                        std::rotr(words[word - 15U], 18) ^
                                        (words[word - 15U] >> 3U);
            const std::uint32_t second = std::rotr(words[word - 2U], 17) ^
                                         std::rotr(words[word - 2U], 19) ^
                                         (words[word - 2U] >> 10U);
            words[word] = words[word - 16U] + first + words[word - 7U] + second;
        }

        std::uint32_t a = hash[0];
        std::uint32_t b = hash[1];
        std::uint32_t c = hash[2];
        std::uint32_t d = hash[3];
        std::uint32_t e = hash[4];
        std::uint32_t f = hash[5];
        std::uint32_t g = hash[6];
        std::uint32_t h = hash[7];
        for (std::size_t round = 0U; round < words.size(); ++round) {
            const std::uint32_t sigma_one = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const std::uint32_t choose = (e & f) ^ ((~e) & g);
            const std::uint32_t temporary_one =
                h + sigma_one + choose + sha256_constants[round] + words[round];
            const std::uint32_t sigma_zero = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temporary_two = sigma_zero + majority;
            h = g;
            g = f;
            f = e;
            e = d + temporary_one;
            d = c;
            c = b;
            b = a;
            a = temporary_one + temporary_two;
        }
        hash[0] += a;
        hash[1] += b;
        hash[2] += c;
        hash[3] += d;
        hash[4] += e;
        hash[5] += f;
        hash[6] += g;
        hash[7] += h;
    }

    CheckpointFingerprint result{};
    for (std::size_t word = 0U; word < hash.size(); ++word) {
        result[4U * word] = static_cast<std::uint8_t>(hash[word] >> 24U);
        result[4U * word + 1U] = static_cast<std::uint8_t>(hash[word] >> 16U);
        result[4U * word + 2U] = static_cast<std::uint8_t>(hash[word] >> 8U);
        result[4U * word + 3U] = static_cast<std::uint8_t>(hash[word]);
    }
    return result;
}

void validate_gas(const IdealGas& gas) {
    if (!std::isfinite(gas.heat_capacity_ratio) || !std::isfinite(gas.gas_constant)) {
        throw std::invalid_argument("gaz non fini dans le checkpoint");
    }
    gas.validate();
}

void validate_configuration(std::string_view configuration) {
    if (configuration.empty()) {
        throw std::invalid_argument("manifest de configuration checkpoint vide");
    }
    if (configuration.size() > maximum_configuration_size) {
        throw std::invalid_argument("manifest de configuration checkpoint trop volumineux");
    }
}

void validate_solution(const Mesh2d& mesh, const Field<compressible_component_count>& solution,
                       const IdealGas& gas) {
    if (solution.size() != mesh.cell_count()) {
        throw std::invalid_argument("taille du champ checkpoint incompatible avec le maillage");
    }
    for (Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        const ConservativeState state = solution.value(cell);
        if (!std::all_of(state.begin(), state.end(),
                         [](double value) { return std::isfinite(value); })) {
            throw std::invalid_argument("état checkpoint non fini dans la cellule " +
                                        std::to_string(cell));
        }
        try {
            static_cast<void>(conservative_to_primitive(state, gas));
        } catch (const std::runtime_error& error) {
            throw std::invalid_argument("état checkpoint non physique dans la cellule " +
                                        std::to_string(cell) + " : " + error.what());
        }
    }
}

ByteBuffer serialize_mesh(const Mesh2d& mesh) {
    mesh.validate();
    ByteBuffer bytes;
    append_unsigned(bytes, checked_u64(mesh.node_count(), "nombre de nœuds"));
    for (std::size_t node = 0U; node < mesh.node_count(); ++node) {
        if (!std::isfinite(mesh.node_x[node]) || !std::isfinite(mesh.node_y[node])) {
            throw std::invalid_argument("coordonnée de nœud non finie dans le checkpoint");
        }
        append_double(bytes, mesh.node_x[node]);
        append_double(bytes, mesh.node_y[node]);
    }

    append_unsigned(bytes, checked_u64(mesh.cell_count(), "nombre de cellules"));
    for (Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        append_unsigned(bytes, static_cast<std::uint32_t>(nodes.size()));
        for (const Index node : nodes) {
            append_unsigned(bytes, node);
        }
    }

    std::vector<std::tuple<Index, Index, std::int32_t>> boundaries;
    for (Index face = 0U; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] == invalid_index) {
            const Index low = std::min(mesh.face_node_a[face], mesh.face_node_b[face]);
            const Index high = std::max(mesh.face_node_a[face], mesh.face_node_b[face]);
            boundaries.emplace_back(low, high, mesh.face_boundary_tag[face]);
        }
    }
    std::sort(boundaries.begin(), boundaries.end());
    append_unsigned(bytes, checked_u64(boundaries.size(), "nombre de frontières"));
    for (const auto& [node_a, node_b, tag] : boundaries) {
        append_unsigned(bytes, node_a);
        append_unsigned(bytes, node_b);
        append_signed_32(bytes, tag);
    }

    std::vector<std::pair<std::int32_t, std::string>> boundary_names(mesh.boundary_names.begin(),
                                                                     mesh.boundary_names.end());
    std::sort(boundary_names.begin(), boundary_names.end());
    append_unsigned(bytes, checked_u64(boundary_names.size(), "nombre de noms de frontière"));
    for (const auto& [tag, name] : boundary_names) {
        if (name.size() > maximum_boundary_name_size ||
            name.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("nom de frontière trop volumineux dans le checkpoint");
        }
        append_signed_32(bytes, tag);
        append_unsigned(bytes, static_cast<std::uint32_t>(name.size()));
        append_string(bytes, name);
    }
    return bytes;
}

Mesh2d deserialize_mesh(std::span<const std::uint8_t> bytes, std::uint64_t expected_node_count,
                        std::uint64_t expected_cell_count) {
    ByteReader reader(bytes);
    const std::uint64_t node_count_u64 = reader.read_unsigned<std::uint64_t>("nœuds du maillage");
    const std::uint64_t cell_limit = static_cast<std::uint64_t>(invalid_index);
    if (node_count_u64 == 0U || node_count_u64 >= cell_limit ||
        node_count_u64 != expected_node_count) {
        throw std::runtime_error("nombre de nœuds incohérent dans le checkpoint");
    }
    const std::size_t node_count = checked_size(node_count_u64, "nombre de nœuds");
    if (node_count > reader.remaining() / (2U * sizeof(double))) {
        throw std::runtime_error("nombre de nœuds incompatible avec la section maillage");
    }
    std::vector<double> node_x(node_count);
    std::vector<double> node_y(node_count);
    for (std::size_t node = 0U; node < node_count; ++node) {
        node_x[node] = reader.read_double("x d'un nœud");
        node_y[node] = reader.read_double("y d'un nœud");
        if (!std::isfinite(node_x[node]) || !std::isfinite(node_y[node])) {
            throw std::runtime_error("coordonnée non finie dans le maillage checkpoint");
        }
    }

    const std::uint64_t cell_count_u64 =
        reader.read_unsigned<std::uint64_t>("cellules du maillage");
    if (cell_count_u64 == 0U || cell_count_u64 >= cell_limit ||
        cell_count_u64 != expected_cell_count) {
        throw std::runtime_error("nombre de cellules incohérent dans le checkpoint");
    }
    const std::size_t cell_count = checked_size(cell_count_u64, "nombre de cellules");
    constexpr std::size_t minimum_serialized_cell_size = sizeof(std::uint32_t) + 3U * sizeof(Index);
    if (cell_count > reader.remaining() / minimum_serialized_cell_size) {
        throw std::runtime_error("nombre de cellules incompatible avec la section maillage");
    }
    std::vector<std::vector<Index>> cells;
    cells.reserve(cell_count);
    for (std::size_t cell = 0U; cell < cell_count; ++cell) {
        const std::uint32_t nodes_in_cell =
            reader.read_unsigned<std::uint32_t>("taille d'une cellule");
        if (nodes_in_cell != 3U && nodes_in_cell != 4U) {
            throw std::runtime_error("cellule checkpoint autre que triangle/quadrilatère");
        }
        std::vector<Index> nodes(nodes_in_cell);
        for (Index& node : nodes) {
            node = reader.read_unsigned<Index>("nœud d'une cellule");
            if (static_cast<std::uint64_t>(node) >= node_count_u64) {
                throw std::runtime_error("cellule checkpoint référençant un nœud absent");
            }
        }
        cells.push_back(std::move(nodes));
    }

    const std::size_t boundary_count =
        checked_size(reader.read_unsigned<std::uint64_t>("nombre d'arêtes frontière"),
                     "nombre d'arêtes frontière");
    if (boundary_count > reader.remaining() / 12U) {
        throw std::runtime_error("nombre d'arêtes frontière incohérent dans le checkpoint");
    }
    std::vector<BoundaryEdge> boundaries;
    boundaries.reserve(boundary_count);
    for (std::size_t boundary = 0U; boundary < boundary_count; ++boundary) {
        const Index node_a = reader.read_unsigned<Index>("premier nœud de frontière");
        const Index node_b = reader.read_unsigned<Index>("second nœud de frontière");
        const std::int32_t tag = reader.read_signed_32("tag de frontière");
        if (static_cast<std::uint64_t>(node_a) >= node_count_u64 ||
            static_cast<std::uint64_t>(node_b) >= node_count_u64) {
            throw std::runtime_error("frontière checkpoint référençant un nœud absent");
        }
        boundaries.push_back({node_a, node_b, tag});
    }

    const std::size_t name_count =
        checked_size(reader.read_unsigned<std::uint64_t>("nombre de noms de frontière"),
                     "nombre de noms de frontière");
    constexpr std::size_t minimum_serialized_name_size =
        sizeof(std::int32_t) + sizeof(std::uint32_t);
    if (name_count > reader.remaining() / minimum_serialized_name_size) {
        throw std::runtime_error("nombre de noms incompatible avec la section maillage");
    }
    std::unordered_map<std::int32_t, std::string> boundary_names;
    boundary_names.reserve(name_count);
    for (std::size_t name_id = 0U; name_id < name_count; ++name_id) {
        const std::int32_t tag = reader.read_signed_32("tag d'un nom de frontière");
        const std::size_t name_size =
            checked_size(reader.read_unsigned<std::uint32_t>("taille d'un nom de frontière"),
                         "taille d'un nom de frontière");
        if (name_size > maximum_boundary_name_size) {
            throw std::runtime_error("nom de frontière trop volumineux dans le checkpoint");
        }
        std::string name = reader.read_string(name_size, "nom de frontière");
        if (!boundary_names.emplace(tag, std::move(name)).second) {
            throw std::runtime_error("tag de nom de frontière dupliqué dans le checkpoint");
        }
    }
    reader.require_exhausted("section maillage du checkpoint");
    return build_mesh_2d(std::move(node_x), std::move(node_y), cells, boundaries,
                         std::move(boundary_names));
}

ByteBuffer serialize_solution(const Field<compressible_component_count>& solution) {
    ByteBuffer bytes;
    append_unsigned(bytes, checked_u64(solution.size(), "taille de solution"));
    append_unsigned(bytes, checkpoint_component_count);
    append_unsigned(bytes, std::uint32_t{0U});
    for (std::size_t component = 0U; component < compressible_component_count; ++component) {
        for (const double value : solution.component(component)) {
            append_double(bytes, value);
        }
    }
    return bytes;
}

Field<compressible_component_count> deserialize_solution(std::span<const std::uint8_t> bytes,
                                                         std::uint64_t expected_cell_count) {
    ByteReader reader(bytes);
    const std::uint64_t cell_count_u64 =
        reader.read_unsigned<std::uint64_t>("taille du champ conservatif");
    const std::uint32_t component_count =
        reader.read_unsigned<std::uint32_t>("nombre de composantes conservatives");
    const std::uint32_t reserved = reader.read_unsigned<std::uint32_t>("champ réservé");
    if (cell_count_u64 != expected_cell_count || component_count != checkpoint_component_count ||
        reserved != 0U) {
        throw std::runtime_error("description du champ conservatif checkpoint incohérente");
    }
    const std::size_t cell_count = checked_size(cell_count_u64, "taille de solution");
    const std::size_t bytes_per_cell = compressible_component_count * sizeof(double);
    if (cell_count > (std::numeric_limits<std::size_t>::max() - 16U) / bytes_per_cell ||
        bytes.size() != 16U + cell_count * bytes_per_cell) {
        throw std::runtime_error("taille de section conservative checkpoint incohérente");
    }
    Field<compressible_component_count> solution(cell_count);
    for (std::size_t component = 0U; component < compressible_component_count; ++component) {
        for (double& value : solution.component(component)) {
            value = reader.read_double("valeur conservative");
        }
    }
    reader.require_exhausted("section solution du checkpoint");
    return solution;
}

ByteBuffer read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("impossible d'ouvrir le checkpoint : " + path.string());
    }
    const std::streampos end = input.tellg();
    if (end <= std::streampos{0}) {
        throw std::runtime_error("checkpoint vide ou illisible : " + path.string());
    }
    const auto size = static_cast<std::uintmax_t>(end);
    if (size > maximum_checkpoint_file_size ||
        size > static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max()) ||
        size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("checkpoint trop volumineux pour cette plateforme");
    }
    ByteBuffer bytes(static_cast<std::size_t>(size));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        throw std::runtime_error("échec pendant la lecture du checkpoint : " + path.string());
    }
    return bytes;
}

#if defined(_WIN32)
void write_file_atomic(const std::filesystem::path& path, std::span<const std::uint8_t> bytes) {
    if (path.empty() || path.filename().empty()) {
        throw std::invalid_argument("chemin de checkpoint vide");
    }
    windows_io::TemporaryFile temporary(path);
    temporary.write_all(bytes);
    temporary.install(path);
}

class CheckpointRecordLock {
   public:
    explicit CheckpointRecordLock(const std::filesystem::path& target) {
        if (target.empty() || target.filename().empty()) {
            throw std::invalid_argument("chemin de checkpoint record vide");
        }
        auto lock_path = target;
        lock_path += L".record.lock";
        handle_ = CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                              FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) {
            windows_io::fail("ouverture du verrou du checkpoint record");
        }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(handle_, &info) ||
            (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
            CloseHandle(handle_);
            throw std::runtime_error("verrou du checkpoint record non régulier");
        }
        // Sur un handle synchrone, l'absence de LOCKFILE_FAIL_IMMEDIATELY
        // fait attendre les autres écrivains, y compris entre processus.
        if (!LockFileEx(handle_, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &range_)) {
            const DWORD error = GetLastError();
            CloseHandle(handle_);
            windows_io::fail("verrouillage du checkpoint record", error);
        }
    }

    CheckpointRecordLock(const CheckpointRecordLock&) = delete;
    CheckpointRecordLock& operator=(const CheckpointRecordLock&) = delete;

    ~CheckpointRecordLock() {
        UnlockFileEx(handle_, 0, 1, 0, &range_);
        CloseHandle(handle_);
    }

   private:
    HANDLE handle_{INVALID_HANDLE_VALUE};
    OVERLAPPED range_{};
};
#else
std::string operating_system_error(int error_number) {
    return std::error_code(error_number, std::generic_category()).message();
}

class ExclusiveTemporaryFile {
   public:
    explicit ExclusiveTemporaryFile(const std::filesystem::path& target) {
        std::string name_template = target.string() + ".partial.XXXXXX";
        std::vector<char> writable_name(name_template.begin(), name_template.end());
        writable_name.push_back('\0');
        descriptor_ = ::mkstemp(writable_name.data());
        if (descriptor_ < 0) {
            const int error_number = errno;
            throw std::runtime_error(
                "impossible de créer exclusivement le checkpoint temporaire : " +
                operating_system_error(error_number));
        }
        path_ = writable_name.data();
    }

    ExclusiveTemporaryFile(const ExclusiveTemporaryFile&) = delete;
    ExclusiveTemporaryFile& operator=(const ExclusiveTemporaryFile&) = delete;

    ~ExclusiveTemporaryFile() {
        if (descriptor_ >= 0) {
            static_cast<void>(::close(descriptor_));
        }
        if (!path_.empty()) {
            static_cast<void>(::unlink(path_.c_str()));
        }
    }

    void write_all(std::span<const std::uint8_t> bytes) {
        std::size_t offset = 0U;
        while (offset < bytes.size()) {
            const std::size_t remaining = bytes.size() - offset;
            const std::size_t maximum_write =
                static_cast<std::size_t>(std::numeric_limits<ssize_t>::max());
            const std::size_t requested = std::min(remaining, maximum_write);
            const ssize_t written = ::write(descriptor_, bytes.subspan(offset).data(), requested);
            if (written < 0) {
                const int error_number = errno;
                if (error_number == EINTR) {
                    continue;
                }
                throw std::runtime_error("échec pendant l'écriture du checkpoint temporaire : " +
                                         operating_system_error(error_number));
            }
            if (written == 0) {
                throw std::runtime_error("écriture nulle inattendue du checkpoint temporaire");
            }
            offset += static_cast<std::size_t>(written);
        }
    }

    void synchronize_and_close_checked() {
        if (::fsync(descriptor_) != 0) {
            const int error_number = errno;
            throw std::runtime_error(
                "échec pendant la synchronisation du checkpoint temporaire : " +
                operating_system_error(error_number));
        }
        const int descriptor = std::exchange(descriptor_, -1);
        if (::close(descriptor) != 0) {
            const int error_number = errno;
            throw std::runtime_error("échec pendant la fermeture du checkpoint temporaire : " +
                                     operating_system_error(error_number));
        }
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    void release_after_installation() noexcept { path_.clear(); }

   private:
    std::filesystem::path path_;
    int descriptor_{-1};
};

void write_file_atomic(const std::filesystem::path& path, std::span<const std::uint8_t> bytes) {
    if (path.empty() || path.filename().empty()) {
        throw std::invalid_argument("chemin de checkpoint vide");
    }
    ExclusiveTemporaryFile temporary(path);
    temporary.write_all(bytes);
    temporary.synchronize_and_close_checked();
    if (::rename(temporary.path().c_str(), path.c_str()) != 0) {
        const int error_number = errno;
        throw std::runtime_error("impossible d'installer atomiquement le checkpoint : " +
                                 operating_system_error(error_number));
    }
    temporary.release_after_installation();
}

class CheckpointRecordLock {
   public:
    explicit CheckpointRecordLock(const std::filesystem::path& target) {
        if (target.empty() || target.filename().empty()) {
            throw std::invalid_argument("chemin de checkpoint record vide");
        }
        lock_path_ = target;
        lock_path_ += ".record.lock";
        descriptor_ = ::open(lock_path_.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW,
                             S_IRUSR | S_IWUSR);
        if (descriptor_ < 0) {
            const int error_number = errno;
            throw std::runtime_error("impossible d'ouvrir le verrou du checkpoint record : " +
                                     operating_system_error(error_number));
        }
        while (::flock(descriptor_, LOCK_EX) != 0) {
            const int error_number = errno;
            if (error_number == EINTR) {
                continue;
            }
            static_cast<void>(::close(std::exchange(descriptor_, -1)));
            throw std::runtime_error("impossible de verrouiller le checkpoint record : " +
                                     operating_system_error(error_number));
        }
    }

    CheckpointRecordLock(const CheckpointRecordLock&) = delete;
    CheckpointRecordLock& operator=(const CheckpointRecordLock&) = delete;

    ~CheckpointRecordLock() {
        if (descriptor_ >= 0) {
            static_cast<void>(::flock(descriptor_, LOCK_UN));
            static_cast<void>(::close(descriptor_));
        }
    }

   private:
    std::filesystem::path lock_path_;
    int descriptor_{-1};
};
#endif

ByteBuffer serialize_compressible_checkpoint(const Mesh2d& mesh,
                                             const Field<compressible_component_count>& solution,
                                             const IdealGas& gas, std::uint64_t accepted_step_count,
                                             double time, std::string_view configuration) {
    validate_gas(gas);
    validate_configuration(configuration);
    if (!(time >= 0.0) || !std::isfinite(time)) {
        throw std::invalid_argument("temps checkpoint invalide");
    }
    validate_solution(mesh, solution, gas);

    const ByteBuffer mesh_bytes = serialize_mesh(mesh);
    const ByteBuffer solution_bytes = serialize_solution(solution);
    const CheckpointFingerprint mesh_fingerprint = checkpoint_mesh_fingerprint(mesh);
    const CheckpointFingerprint configuration_fingerprint =
        checkpoint_configuration_fingerprint(gas, configuration);
    const std::uint64_t configuration_size = checked_u64(configuration.size(), "configuration");
    const std::uint64_t mesh_size = checked_u64(mesh_bytes.size(), "section maillage");
    const std::uint64_t solution_size = checked_u64(solution_bytes.size(), "section solution");
    if (configuration_size > std::numeric_limits<std::uint64_t>::max() - mesh_size ||
        configuration_size + mesh_size >
            std::numeric_limits<std::uint64_t>::max() - solution_size) {
        throw std::runtime_error("taille de checkpoint débordant le format v1");
    }
    const std::uint64_t payload_size = configuration_size + mesh_size + solution_size;

    ByteBuffer file;
    append_bytes(file, checkpoint_magic);
    append_unsigned(file, checkpoint_major_version);
    append_unsigned(file, checkpoint_minor_version);
    append_unsigned(file, checkpoint_endian_marker);
    append_unsigned(file, checkpoint_dimension);
    append_unsigned(file, checkpoint_component_count);
    append_unsigned(file, payload_size);
    append_unsigned(file, configuration_size);
    append_unsigned(file, mesh_size);
    append_unsigned(file, solution_size);
    append_unsigned(file, checked_u64(mesh.node_count(), "nombre de nœuds"));
    append_unsigned(file, checked_u64(mesh.cell_count(), "nombre de cellules"));
    append_unsigned(file, accepted_step_count);
    append_double(file, time);
    append_double(file, gas.heat_capacity_ratio);
    append_double(file, gas.gas_constant);
    append_bytes(file, mesh_fingerprint);
    append_bytes(file, configuration_fingerprint);
    const std::size_t file_fingerprint_offset = file.size();
    file.insert(file.end(), CheckpointFingerprint{}.size(), 0U);
    append_string(file, configuration);
    append_bytes(file, mesh_bytes);
    append_bytes(file, solution_bytes);

    const CheckpointFingerprint file_fingerprint = sha256(file);
    std::copy(file_fingerprint.begin(), file_fingerprint.end(),
              file.begin() + static_cast<std::ptrdiff_t>(file_fingerprint_offset));
    return file;
}

}  // namespace

CheckpointFingerprint checkpoint_mesh_fingerprint(const Mesh2d& mesh) {
    ByteBuffer bytes;
    append_string(bytes, "PDE_MESH_CHECKPOINT_V1");
    const ByteBuffer serialized = serialize_mesh(mesh);
    append_bytes(bytes, serialized);
    return sha256(bytes);
}

CheckpointFingerprint checkpoint_configuration_fingerprint(const IdealGas& gas,
                                                           std::string_view configuration) {
    validate_gas(gas);
    validate_configuration(configuration);
    ByteBuffer bytes;
    append_string(bytes, "PDE_COMPRESSIBLE_CONFIGURATION_V1");
    append_double(bytes, gas.heat_capacity_ratio);
    append_double(bytes, gas.gas_constant);
    append_unsigned(bytes, checked_u64(configuration.size(), "taille de configuration"));
    append_string(bytes, configuration);
    return sha256(bytes);
}

std::string checkpoint_fingerprint_hex(const CheckpointFingerprint& fingerprint) {
    constexpr std::string_view digits = "0123456789abcdef";
    std::string result(2U * fingerprint.size(), '0');
    for (std::size_t index = 0U; index < fingerprint.size(); ++index) {
        result[2U * index] = digits[fingerprint[index] >> 4U];
        result[2U * index + 1U] = digits[fingerprint[index] & 0x0fU];
    }
    return result;
}

void write_compressible_checkpoint_atomic(const std::filesystem::path& path, const Mesh2d& mesh,
                                          const Field<compressible_component_count>& solution,
                                          const IdealGas& gas, std::uint64_t accepted_step_count,
                                          double time, std::string_view configuration) {
    write_file_atomic(path, serialize_compressible_checkpoint(
                                mesh, solution, gas, accepted_step_count, time, configuration));
}

CompressibleCheckpoint read_compressible_checkpoint(const std::filesystem::path& path) {
    ByteBuffer file = read_file(path);
    ByteReader reader(file);
    const auto magic = reader.read_bytes(checkpoint_magic.size(), "signature");
    if (!std::equal(magic.begin(), magic.end(), checkpoint_magic.begin())) {
        throw std::runtime_error("signature de checkpoint invalide");
    }
    const std::uint16_t major = reader.read_unsigned<std::uint16_t>("version majeure");
    const std::uint16_t minor = reader.read_unsigned<std::uint16_t>("version mineure");
    if (major != checkpoint_major_version || minor > checkpoint_minor_version) {
        throw std::runtime_error("version de checkpoint non prise en charge : " +
                                 std::to_string(major) + "." + std::to_string(minor));
    }
    if (reader.read_unsigned<std::uint32_t>("marqueur d'endianness") != checkpoint_endian_marker ||
        reader.read_unsigned<std::uint32_t>("dimension") != checkpoint_dimension ||
        reader.read_unsigned<std::uint32_t>("nombre de composantes") !=
            checkpoint_component_count) {
        throw std::runtime_error("plateforme ou description de checkpoint incompatible");
    }

    const std::uint64_t payload_size_u64 = reader.read_unsigned<std::uint64_t>("taille du contenu");
    const std::uint64_t configuration_size_u64 =
        reader.read_unsigned<std::uint64_t>("taille de configuration");
    const std::uint64_t mesh_size_u64 = reader.read_unsigned<std::uint64_t>("taille de maillage");
    const std::uint64_t solution_size_u64 =
        reader.read_unsigned<std::uint64_t>("taille de solution");
    if (configuration_size_u64 > payload_size_u64 ||
        mesh_size_u64 > payload_size_u64 - configuration_size_u64 ||
        solution_size_u64 != payload_size_u64 - configuration_size_u64 - mesh_size_u64) {
        throw std::runtime_error("tailles de sections incohérentes dans le checkpoint");
    }
    const std::uint64_t node_count = reader.read_unsigned<std::uint64_t>("nombre de nœuds");
    const std::uint64_t cell_count = reader.read_unsigned<std::uint64_t>("nombre de cellules");
    const std::uint64_t accepted_step_count =
        reader.read_unsigned<std::uint64_t>("nombre de pas acceptés");
    const double time = reader.read_double("temps physique");
    const IdealGas gas{reader.read_double("gamma"), reader.read_double("constante du gaz")};
    const auto stored_mesh_fingerprint_bytes =
        reader.read_bytes(CheckpointFingerprint{}.size(), "empreinte du maillage");
    const auto stored_configuration_fingerprint_bytes =
        reader.read_bytes(CheckpointFingerprint{}.size(), "empreinte de configuration");
    const std::size_t file_fingerprint_offset = reader.offset();
    const auto stored_file_fingerprint_bytes =
        reader.read_bytes(CheckpointFingerprint{}.size(), "empreinte globale");

    const std::size_t payload_size = checked_size(payload_size_u64, "taille du contenu");
    if (payload_size != reader.remaining()) {
        throw std::runtime_error("taille globale incohérente dans le checkpoint");
    }
    CheckpointFingerprint stored_file_fingerprint{};
    std::copy(stored_file_fingerprint_bytes.begin(), stored_file_fingerprint_bytes.end(),
              stored_file_fingerprint.begin());
    std::fill_n(file.begin() + static_cast<std::ptrdiff_t>(file_fingerprint_offset),
                stored_file_fingerprint.size(), std::uint8_t{0U});
    if (sha256(file) != stored_file_fingerprint) {
        throw std::runtime_error("empreinte globale du checkpoint invalide");
    }

    validate_gas(gas);
    if (!(time >= 0.0) || !std::isfinite(time)) {
        throw std::runtime_error("temps physique invalide dans le checkpoint");
    }
    const std::size_t configuration_size =
        checked_size(configuration_size_u64, "taille de configuration");
    if (configuration_size > maximum_configuration_size) {
        throw std::runtime_error("configuration trop volumineuse dans le checkpoint");
    }
    const std::string configuration =
        reader.read_string(configuration_size, "manifest de configuration");
    validate_configuration(configuration);
    const std::size_t mesh_size = checked_size(mesh_size_u64, "taille de maillage");
    const auto mesh_bytes = reader.read_bytes(mesh_size, "section maillage");
    const std::size_t solution_size = checked_size(solution_size_u64, "taille de solution");
    const auto solution_bytes = reader.read_bytes(solution_size, "section solution");
    reader.require_exhausted("checkpoint");

    CheckpointFingerprint stored_mesh_fingerprint{};
    CheckpointFingerprint stored_configuration_fingerprint{};
    std::copy(stored_mesh_fingerprint_bytes.begin(), stored_mesh_fingerprint_bytes.end(),
              stored_mesh_fingerprint.begin());
    std::copy(stored_configuration_fingerprint_bytes.begin(),
              stored_configuration_fingerprint_bytes.end(),
              stored_configuration_fingerprint.begin());
    Mesh2d mesh = deserialize_mesh(mesh_bytes, node_count, cell_count);
    const CheckpointFingerprint actual_mesh_fingerprint = checkpoint_mesh_fingerprint(mesh);
    if (actual_mesh_fingerprint != stored_mesh_fingerprint) {
        throw std::runtime_error("empreinte du maillage checkpoint invalide");
    }
    const CheckpointFingerprint actual_configuration_fingerprint =
        checkpoint_configuration_fingerprint(gas, configuration);
    if (actual_configuration_fingerprint != stored_configuration_fingerprint) {
        throw std::runtime_error("empreinte de configuration checkpoint invalide");
    }
    Field<compressible_component_count> solution = deserialize_solution(solution_bytes, cell_count);
    validate_solution(mesh, solution, gas);

    return {std::move(mesh),
            std::move(solution),
            gas,
            accepted_step_count,
            time,
            configuration,
            actual_mesh_fingerprint,
            actual_configuration_fingerprint};
}

bool write_compressible_checkpoint_record_atomic(
    const std::filesystem::path& path, const Mesh2d& mesh,
    const Field<compressible_component_count>& solution, const IdealGas& gas,
    std::uint64_t accepted_step_count, double time, std::string_view configuration) {
    const ByteBuffer serialized = serialize_compressible_checkpoint(
        mesh, solution, gas, accepted_step_count, time, configuration);
    const CheckpointRecordLock record_lock(path);

    std::error_code existence_error;
    const bool record_exists = std::filesystem::exists(path, existence_error);
    if (existence_error) {
        throw std::runtime_error("impossible d'inspecter le checkpoint record : " +
                                 existence_error.message());
    }
    if (record_exists) {
        const CompressibleCheckpoint existing = read_compressible_checkpoint(path);
        validate_compressible_checkpoint_compatibility(existing, mesh, gas, configuration);
        if (existing.time > time ||
            (existing.time == time && existing.accepted_step_count >= accepted_step_count)) {
            return false;
        }
    }

    write_file_atomic(path, serialized);
    return true;
}

void validate_compressible_checkpoint_compatibility(const CompressibleCheckpoint& checkpoint,
                                                    const Mesh2d& expected_mesh,
                                                    const IdealGas& expected_gas,
                                                    std::string_view expected_configuration) {
    const CheckpointFingerprint expected_mesh_fingerprint =
        checkpoint_mesh_fingerprint(expected_mesh);
    if (checkpoint.mesh_fingerprint != expected_mesh_fingerprint) {
        throw std::invalid_argument(
            "maillage incompatible avec le checkpoint (lu=" +
            checkpoint_fingerprint_hex(checkpoint.mesh_fingerprint) +
            ", attendu=" + checkpoint_fingerprint_hex(expected_mesh_fingerprint) + ")");
    }
    const CheckpointFingerprint expected_configuration_fingerprint =
        checkpoint_configuration_fingerprint(expected_gas, expected_configuration);
    if (checkpoint.configuration_fingerprint != expected_configuration_fingerprint) {
        throw std::invalid_argument(
            "configuration incompatible avec le checkpoint (lue=" +
            checkpoint_fingerprint_hex(checkpoint.configuration_fingerprint) +
            ", attendue=" + checkpoint_fingerprint_hex(expected_configuration_fingerprint) + ")");
    }
}

}  // namespace pde
