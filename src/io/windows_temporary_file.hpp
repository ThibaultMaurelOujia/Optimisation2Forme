#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>

namespace pde::windows_io {

[[noreturn]] inline void fail(const char* operation, DWORD error = GetLastError()) {
    throw std::system_error(static_cast<int>(error), std::system_category(), operation);
}

// CREATE_NEW décide de l'exclusivité, même après réutilisation d'un PID.
// Pour VTK, le flux texte peut rouvrir le fichier mais aucun autre processus
// ne peut le supprimer ou le substituer tant que le handle est ouvert.
class TemporaryFile {
   public:
    explicit TemporaryFile(const std::filesystem::path& target, bool text = false) {
        static std::atomic<std::uint64_t> next_id{0};
        const auto prefix = (text ? L"." : L"") + target.filename().wstring() + L".partial." +
                            std::to_wstring(GetCurrentProcessId()) + L".";
        for (unsigned int attempt = 0; attempt < 1024; ++attempt) {
            path_ = target.parent_path() / (prefix + std::to_wstring(next_id.fetch_add(1)));
            handle_ = CreateFileW(path_.c_str(), GENERIC_WRITE, text ? FILE_SHARE_WRITE : 0,
                                  nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (handle_ != INVALID_HANDLE_VALUE) {
                return;
            }
            const DWORD error = GetLastError();
            if (error != ERROR_FILE_EXISTS && error != ERROR_ALREADY_EXISTS) {
                fail("création exclusive du temporaire", error);
            }
        }
        throw std::runtime_error("impossible de réserver un nom de temporaire");
    }

    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    ~TemporaryFile() {
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
        }
        if (!path_.empty()) {
            DeleteFileW(path_.c_str());
        }
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    void write_all(std::span<const std::uint8_t> bytes) {
        while (!bytes.empty()) {
            const auto count = static_cast<DWORD>(std::min<std::size_t>(bytes.size(), 1U << 20));
            DWORD written{};
            if (!WriteFile(handle_, bytes.data(), count, &written, nullptr)) {
                fail("écriture du checkpoint temporaire");
            }
            if (written == 0) {
                throw std::runtime_error("écriture nulle du checkpoint temporaire");
            }
            bytes = bytes.subspan(written);
        }
    }

    void install(const std::filesystem::path& target) {
        if (!FlushFileBuffers(handle_)) {
            fail("synchronisation du temporaire");
        }
        if (!CloseHandle(handle_)) {
            fail("fermeture du temporaire");
        }
        handle_ = INVALID_HANDLE_VALUE;
        const DWORD attributes = GetFileAttributesW(target.c_str());
        if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
            throw std::runtime_error("point d'analyse Windows refusé comme cible");
        }
        // Même répertoire, sans repli par copie sur un autre volume.
        if (!MoveFileExW(path_.c_str(), target.c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            fail("installation atomique du temporaire");
        }
        path_.clear();
    }

   private:
    std::filesystem::path path_;
    HANDLE handle_{INVALID_HANDLE_VALUE};
};

}  // namespace pde::windows_io
