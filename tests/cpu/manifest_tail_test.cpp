#include "../../src/cuda_runtime/manifest_tail.hpp"

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

namespace {

int failures = 0;

void check(bool condition, const char* expression, int line)
{
    if (!condition) {
        std::cerr << "manifest_tail CHECK failed at line " << line << ": "
                  << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

void append(const std::filesystem::path& path, const std::string& bytes)
{
    std::ofstream output(path, std::ios::app | std::ios::binary);
    output << bytes;
}

void replace(const std::filesystem::path& path, const std::string& bytes)
{
    std::ofstream output(path, std::ios::trunc | std::ios::binary);
    output << bytes;
}

// A pass-manifest-shaped line: lines for different modules differ only in the
// module id, which is mid-line and fixed-length.
std::string module_line(char id)
{
    return std::string("{\"cubin_only\":false,\"instrumented\":true,\"kernel\":\"kernel\",") +
           "\"module_id\":\"ptx:sha256:" + std::string(64, id) +
           "\",\"parameters\":[{\"index\":0,\"kind\":\"pointer\",\"offset\":0," +
           "\"width\":8}],\"ptx_target\":\"sm_120\",\"transform_mode\":" +
           "\"synchronous\",\"unsupported_parameters\":[]}";
}

bool holds(const hbfsim::ManifestTailBatch& batch, const std::string& text)
{
    for (const auto& line : batch.lines) {
        if (line == text) return true;
    }
    return false;
}

}  // namespace

int main()
{
    const auto root = std::filesystem::temp_directory_path() /
                      ("hbfsim-manifest-tail-" + std::to_string(::getpid()));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto path = root / "manifest.jsonl";

    hbfsim::ManifestTail tail;

    // A missing file yields nothing and is not an error.
    auto batch = tail.poll(path);
    CHECK(batch.lines.empty());
    CHECK(!batch.partial.has_value());

    replace(path, "one\ntwo\nthree\n");
    batch = tail.poll(path);
    CHECK(batch.lines.size() == 3);
    CHECK(batch.lines.size() == 3 && batch.lines[0] == "one" &&
          batch.lines[2] == "three");
    CHECK(!batch.partial.has_value());

    // Unchanged file: nothing parsed again.
    batch = tail.poll(path);
    CHECK(batch.lines.empty());
    CHECK(!batch.reset);

    append(path, "four\n");
    batch = tail.poll(path);
    CHECK(batch.lines.size() == 1 && batch.lines[0] == "four");
    CHECK(!batch.reset);

    // A half-written last line is offered as partial and retried, not dropped.
    append(path, "fi");
    batch = tail.poll(path);
    CHECK(batch.lines.empty());
    CHECK(batch.partial.has_value() && *batch.partial == "fi");
    append(path, "ve\n");
    batch = tail.poll(path);
    CHECK(batch.lines.size() == 1 && batch.lines[0] == "five");
    CHECK(!batch.partial.has_value());
    CHECK(!batch.reset);

    // Truncation: everything is read again and the caller is told to reset.
    replace(path, "a\n");
    batch = tail.poll(path);
    CHECK(batch.reset);
    CHECK(batch.lines.size() == 1 && batch.lines[0] == "a");

    // Replacement by a different file (new inode) of larger size.
    const auto other = root / "other.jsonl";
    replace(other, "x\ny\nz\nw\n");
    std::filesystem::rename(other, path);
    batch = tail.poll(path);
    CHECK(batch.reset);
    CHECK(batch.lines.size() == 4);

    // In-place rewrite to a larger size on the same inode.
    {
        std::FILE* file = std::fopen(path.c_str(), "r+");
        CHECK(file != nullptr);
        if (file != nullptr) {
            std::fputs("p\nq\nr\ns\nt\n", file);
            std::fclose(file);
        }
    }
    batch = tail.poll(path);
    CHECK(batch.reset);
    CHECK(batch.lines.size() == 5);

    // Removal resets; re-creation reads from the start.
    std::filesystem::remove(path);
    batch = tail.poll(path);
    CHECK(batch.reset);
    CHECK(batch.lines.empty());
    replace(path, "b\nc\n");
    batch = tail.poll(path);
    CHECK(batch.lines.size() == 2);

    // A different path restarts from the beginning of that file.
    replace(other, "m\n");
    batch = tail.poll(other);
    CHECK(batch.reset);
    CHECK(batch.lines.size() == 1 && batch.lines[0] == "m");

    // clear() forgets the offset.
    tail.clear();
    batch = tail.poll(other);
    CHECK(batch.lines.size() == 1);

    // Rewrites whose lines have the same length and the same last bytes, as
    // pass-manifest lines for different modules of one kernel shape do.
    {
        const auto modules = root / "modules.jsonl";
        hbfsim::ManifestTail same;
        const auto pause = [] {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        };
        replace(modules, module_line('a') + "\n");
        batch = same.poll(modules);
        CHECK(batch.lines.size() == 1 && batch.lines[0] == module_line('a'));

        // In place, same length.
        pause();
        replace(modules, module_line('b') + "\n");
        batch = same.poll(modules);
        CHECK(batch.reset);
        CHECK(batch.lines.size() == 1 && holds(batch, module_line('b')));

        // In place, grown: both new lines are delivered.
        pause();
        replace(modules, module_line('c') + "\n" + module_line('d') + "\n");
        batch = same.poll(modules);
        CHECK(batch.reset);
        CHECK(batch.lines.size() == 2 && holds(batch, module_line('c')) &&
              holds(batch, module_line('d')));

        // Removed and re-created (the file system may reuse the inode number).
        pause();
        std::filesystem::remove(modules);
        replace(modules, module_line('e') + "\n" + module_line('f') + "\n" +
                             module_line('g') + "\n");
        batch = same.poll(modules);
        CHECK(batch.reset);
        CHECK(batch.lines.size() == 3 && holds(batch, module_line('e')) &&
              holds(batch, module_line('f')) && holds(batch, module_line('g')));

        // A plain append after all that is still an append.
        pause();
        append(modules, module_line('h') + "\n");
        batch = same.poll(modules);
        CHECK(!batch.reset);
        CHECK(batch.lines.size() == 1 && batch.lines[0] == module_line('h'));

        // An unchanged file yields nothing.
        batch = same.poll(modules);
        CHECK(!batch.reset && batch.lines.empty());

        // A rewrite that keeps every consumed byte and adds lines is an
        // append, not a reset.
        pause();
        replace(modules, module_line('e') + "\n" + module_line('f') + "\n" +
                             module_line('g') + "\n" + module_line('h') + "\n" +
                             module_line('i') + "\n");
        batch = same.poll(modules);
        CHECK(!batch.reset);
        CHECK(batch.lines.size() == 1 && batch.lines[0] == module_line('i'));
    }

    std::filesystem::remove_all(root);
    if (failures != 0) {
        std::cerr << failures << " manifest_tail check(s) failed\n";
        return 1;
    }
    std::cout << "manifest_tail: all checks passed\n";
    return 0;
}