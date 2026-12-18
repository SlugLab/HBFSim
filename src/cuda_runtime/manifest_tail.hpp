#pragma once

#include <sys/types.h>

#include <ctime>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace hbfsim {

// Lines a ManifestTail found since its previous poll.
struct ManifestTailBatch {
    // The file was replaced, truncated, rewritten in place, removed, or the
    // path changed: state derived from earlier lines no longer describes it.
    // When set, lines holds the whole current content again.
    bool reset{false};
    // Newline-terminated lines (without the newline) appended since the
    // previous poll, in file order.
    std::vector<std::string> lines;
    // Bytes after the last newline. They are not consumed: the same bytes are
    // offered again, with whatever was appended to them, by the next poll that
    // sees the file change.
    std::optional<std::string> partial;
};

// Incremental reader of an append-only line file (the pass manifest). A poll
// costs one stat() while the file is unchanged; when it changed, the file is
// read and compared with every byte consumed so far, and only the lines after
// them are returned (or everything, with reset, when those bytes changed).
class ManifestTail {
  public:
    [[nodiscard]] ManifestTailBatch poll(const std::filesystem::path& path);
    // Forget everything; the next poll re-reads the file from the start.
    void clear() noexcept;

  private:
    std::string path_;
    bool open_{false};
    dev_t device_{0};
    ino_t inode_{0};
    off_t size_seen_{0};
    timespec mtime_seen_{};
    off_t offset_{0};
    std::string consumed_;  // bytes before offset_, used to detect rewrites
};

}  // namespace hbfsim