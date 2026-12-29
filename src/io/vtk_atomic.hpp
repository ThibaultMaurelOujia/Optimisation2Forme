#pragma once

#if defined(_WIN32)
#include "windows_temporary_file.hpp"
#else
#include <unistd.h>
#endif

#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

// Transaction commune aux exports VTK des coupes et des volumes.
namespace pde::vtk_detail {

#if !defined(_WIN32)
inline std::filesystem::path create_unique_temporary_file(const std::filesystem::path& target) {
    const std::filesystem::path template_path =
        target.parent_path() / ("." + target.filename().string() + ".partial.XXXXXX");
    std::string template_text = template_path.string();
    std::vector<char> writable_template(template_text.begin(), template_text.end());
    writable_template.push_back('\0');

    errno = 0;
    const int descriptor = ::mkstemp(writable_template.data());
    if (descriptor < 0) {
        const std::error_code error(errno, std::generic_category());
        throw std::runtime_error("impossible de créer la sortie VTK temporaire : " +
                                 error.message());
    }
    const std::filesystem::path temporary{writable_template.data()};
    if (::close(descriptor) != 0) {
        const std::error_code error(errno, std::generic_category());
        std::error_code removal_error;
        std::filesystem::remove(temporary, removal_error);
        throw std::runtime_error("impossible de fermer la sortie VTK temporaire : " +
                                 error.message());
    }
    return temporary;
}
#endif

template <typename WriteContents>
void write_atomic_text_file(const std::filesystem::path& path, WriteContents&& write_contents) {
#if defined(_WIN32)
    windows_io::TemporaryFile file(path, true);
    const auto& temporary = file.path();
    {
#else
    const std::filesystem::path temporary = create_unique_temporary_file(path);
    try {
#endif
        std::ofstream output(temporary, std::ios::out | std::ios::trunc);
        if (!output) {
            throw std::runtime_error("impossible d'ouvrir la sortie VTK temporaire : " +
                                     temporary.string());
        }
        write_contents(output);
        output.flush();
        if (!output) {
            throw std::runtime_error("échec pendant l'écriture VTK temporaire : " +
                                     temporary.string());
        }
        output.close();
        if (!output) {
            throw std::runtime_error("échec pendant la fermeture VTK temporaire : " +
                                     temporary.string());
        }

#if defined(_WIN32)
        file.install(path);
#else
        std::error_code rename_error;
        std::filesystem::rename(temporary, path, rename_error);
        if (rename_error) {
            throw std::runtime_error("impossible d'installer atomiquement la sortie VTK : " +
                                     rename_error.message());
        }
    } catch (...) {
        std::error_code removal_error;
        std::filesystem::remove(temporary, removal_error);
        throw;
#endif
    }
}

}  // namespace pde::vtk_detail
