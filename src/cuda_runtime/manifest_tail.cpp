#include "manifest_tail.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

namespace hbfsim {
namespace {

bool same_time(const timespec& a, const timespec& b) noexcept
{
    return a.tv_sec == b.tv_sec && a.tv_nsec == b.tv_nsec;
}

// Reads [offset, end of file) of fd; appends to output. Returns false on error.
bool read_from(int fd, off_t offset, std::string& output)
{
    char buffer[64 * 1024];
    for (;;) {
        const ssize_t count = ::pread(fd, buffer, sizeof(buffer), offset);
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) return false;
        if (count == 0) return true;
        output.append(buffer, static_cast<std::size_t>(count));
        offset += count;
    }
}

}  // namespace

void ManifestTail::clear() noexcept
{
    path_.clear();
    open_ = false;
    device_ = 0;
    inode_ = 0;
    size_seen_ = 0;
    mtime_seen_ = {};
    offset_ = 0;
    consumed_.clear();
}

ManifestTailBatch ManifestTail::poll(const std::filesystem::path& path)
{
    ManifestTailBatch batch;
    if (path.native() != path_) {
        // A different file: whatever was derived from the old one is stale.
        batch.reset = open_ || !path_.empty();
        clear();
        path_ = path.native();
    }

    struct stat status {};
    if (::stat(path.c_str(), &status) != 0 || !S_ISREG(status.st_mode)) {
        if (open_) {
            batch.reset = true;
            const auto kept = path_;
            clear();
            path_ = kept;
        }
        return batch;
    }
    if (open_ && status.st_dev == device_ && status.st_ino == inode_ &&
        status.st_size == size_seen_ && same_time(status.st_mtim, mtime_seen_)) {
        return batch;  // unchanged since the previous poll
    }

    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (open_) {
            batch.reset = true;
            const auto kept = path_;
            clear();
            path_ = kept;
        }
        return batch;
    }
    struct stat opened {};
    if (::fstat(fd, &opened) != 0) {
        ::close(fd);
        return batch;
    }

    const bool replaced = !open_ || opened.st_dev != device_ ||
                          opened.st_ino != inode_;
    // The whole file is read on every change (once per module load). Every
    // byte consumed so far must still be there, unchanged: a rewrite in place
    // or a removal and re-creation that reuses the inode number can keep the
    // size and the last bytes (pass-manifest lines for different modules of
    // one kernel shape differ only mid-line).
    std::string data;
    if (!read_from(fd, 0, data)) {
        ::close(fd);
        return batch;
    }
    ::close(fd);
    const bool restart =
        replaced || data.size() < consumed_.size() ||
        data.compare(0, consumed_.size(), consumed_) != 0;
    if (restart) {
        batch.reset = batch.reset || open_;
        offset_ = 0;
        consumed_.clear();
    }

    std::size_t begin = static_cast<std::size_t>(offset_);
    for (;;) {
        const auto newline = data.find('\n', begin);
        if (newline == std::string::npos) break;
        batch.lines.emplace_back(data, begin, newline - begin);
        begin = newline + 1;
    }
    if (begin < data.size()) {
        batch.partial.emplace(data, begin, data.size() - begin);
    }
    if (begin > static_cast<std::size_t>(offset_)) {
        // Remember every consumed byte (ending in a newline).
        consumed_.append(data, static_cast<std::size_t>(offset_),
                         begin - static_cast<std::size_t>(offset_));
        offset_ = static_cast<off_t>(begin);
    }

    open_ = true;
    device_ = opened.st_dev;
    inode_ = opened.st_ino;
    // What we have seen is everything we read, which can exceed the fstat
    // size when a writer appended meanwhile.
    size_seen_ = static_cast<off_t>(data.size());
    mtime_seen_ = opened.st_mtim;
    if (size_seen_ != opened.st_size) {
        // A concurrent append landed after fstat; force a re-check next time.
        mtime_seen_ = {};
    }
    return batch;
}

}  // namespace hbfsim