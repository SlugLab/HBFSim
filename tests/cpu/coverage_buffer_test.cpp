#include "hbfsim/coverage.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<int> fdatasync_calls{0};
std::atomic<int> fail_next_fdatasync{0};
int failures = 0;

void check(bool condition, const char* expression, int line)
{
    if (!condition) {
        std::cerr << "coverage_buffer CHECK failed at line " << line << ": "
                  << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

}  // namespace

// Delay of the next fdatasync calls (a slow or contended disk).
std::atomic<int> fdatasync_delay_ms{0};
extern "C" int __real_fdatasync(int fd);
extern "C" int __wrap_fdatasync(int fd)
{
    ++fdatasync_calls;
    if (const int delay = fdatasync_delay_ms.load(); delay > 0)
        std::this_thread::sleep_for(std::chrono::milliseconds(delay));
    if (fail_next_fdatasync.exchange(0) != 0) {
        errno = EIO;
        return -1;
    }
    return __real_fdatasync(fd);
}

namespace {

hbfsim::GateDecision allowed(int index)
{
    hbfsim::GateDecision decision;
    decision.allowed = true;
    decision.module_id = "ptx:test";
    decision.kernel = "kernel_" + std::to_string(index);
    return decision;
}

hbfsim::GateDecision denied()
{
    hbfsim::GateDecision decision;
    decision.allowed = false;
    decision.module_id = "ptx:test";
    decision.kernel = "denied";
    decision.reason = "unsupported_operation";
    return decision;
}

std::size_t lines(const std::filesystem::path& path)
{
    std::ifstream input(path);
    std::size_t count = 0;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty()) ++count;
    }
    return count;
}

hbfsim::CoverageWriterOptions buffered(std::size_t records,
                                       std::chrono::milliseconds interval)
{
    hbfsim::CoverageWriterOptions options;
    options.mode = hbfsim::CoverageSyncMode::Buffered;
    options.flush_records = records;
    options.flush_interval = interval;
    return options;
}

constexpr auto kHour = std::chrono::milliseconds(3600 * 1000);

enum class Leave { Exit, Terminate, Exec, Kill };

// A child process approves five launches through a writer built the way the
// launch gate builds it (options from the environment), the last one an
// opaque, unmodeled launch, and then leaves at once without running static
// destructors. Returns the child's wait status; 9 << 8 means an approval
// failed.
int approve_then_leave(const std::filesystem::path& path, Leave leave)
{
    const pid_t child = ::fork();
    if (child == 0) {
        auto* writer = new hbfsim::CoverageWriter(
            path, hbfsim::coverage_writer_options_from_environment());
        bool ok = true;
        for (int index = 0; index < 5; ++index) {
            auto decision = allowed(index);
            decision.opaque_unmodeled = index == 4;
            ok = hbfsim::coverage_decision_permits_launch(*writer, decision) && ok;
        }
        if (!ok) ::_exit(9);
        switch (leave) {
        case Leave::Exit:
            ::_exit(0);
        case Leave::Terminate:
            ::raise(SIGTERM);
            break;
        case Leave::Exec:
            ::execl("/bin/true", "true", static_cast<char*>(nullptr));
            break;
        case Leave::Kill:
            ::raise(SIGKILL);
            break;
        }
        ::_exit(8);
    }
    int status = -1;
    if (child < 0 || ::waitpid(child, &status, 0) != child) return -1;
    return status;
}

}  // namespace

std::size_t queue_files(const std::filesystem::path& directory)
{
    std::size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory))
        if (entry.path().filename().string().find(".queue-") != std::string::npos)
            ++count;
    return count;
}

// Two decisions repeated, as the launch gate does, then an unclean end; for
// tests/integration/test_recover_coverage.py.
int leave_queued(const char* path, const char* how)
{
    auto* writer = new hbfsim::CoverageWriter(
        path, hbfsim::coverage_writer_options_from_environment());
    hbfsim::CoverageText first{hbfsim::coverage_record_tail(allowed(1))};
    hbfsim::CoverageText second{hbfsim::coverage_record_tail(allowed(2))};
    writer->append(allowed(0));
    for (std::uintptr_t index = 1; index <= 6000; ++index)
        writer->append_allowed(index, index % 3 == 0 ? second : first);
    if (std::string(how) == "kill") ::raise(SIGKILL);
    ::_exit(0);
}

int main(int argc, char** argv)
{
    if (argc == 4 && std::string(argv[1]) == "--leave-queued")
        return leave_queued(argv[2], argv[3]);
    const auto root = std::filesystem::temp_directory_path() /
                      ("hbfsim-coverage-buffer-" + std::to_string(::getpid()));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);

    // 1,000 decisions cost at most two fdatasync calls and all reach the file.
    {
        const auto path = root / "thousand.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, kHour));
        fdatasync_calls = 0;
        bool all = true;
        for (int index = 0; index < 1000; ++index) {
            all = hbfsim::coverage_decision_permits_launch(writer, allowed(index)) && all;
        }
        CHECK(all);
        writer.flush();
        std::cout << "coverage_buffer: fdatasync calls for 1000 decisions = "
                  << fdatasync_calls.load() << '\n';
        CHECK(fdatasync_calls.load() <= 2);
        CHECK(lines(path) == 1000);
    }

    // An approved decision is in the file when the approval returns; only the
    // synchronization is batched.
    {
        const auto path = root / "written.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, kHour));
        fdatasync_calls = 0;
        for (int index = 0; index < 3; ++index) {
            CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(index)));
        }
        CHECK(lines(path) == 3);
        CHECK(fdatasync_calls.load() == 0);
    }

    // A process that leaves right after its last approval, without running
    // destructors, keeps every approved record (default options).
    {
        ::unsetenv("HBFSIM_COVERAGE_SYNC");
        ::unsetenv("HBFSIM_COVERAGE_FLUSH_RECORDS");
        ::unsetenv("HBFSIM_COVERAGE_FLUSH_MS");
        const struct {
            Leave leave;
            const char* name;
        } cases[] = {{Leave::Exit, "_exit"},
                     {Leave::Terminate, "sigterm"},
                     {Leave::Exec, "exec"},
                     {Leave::Kill, "sigkill"}};
        for (const auto& entry : cases) {
            const auto path = root / (std::string("leave-") + entry.name + ".jsonl");
            const int status = approve_then_leave(path, entry.leave);
            const auto on_disk = lines(path);
            std::cout << "coverage_buffer: " << entry.name
                      << " right after 5 approvals: wait_status=" << status
                      << " records_on_disk=" << on_disk << '\n';
            CHECK(status != (9 << 8) && status != (8 << 8) && status != -1);
            CHECK(on_disk == 5);
        }
    }

    // Record mode keeps one synchronization per decision.
    {
        const auto path = root / "record.jsonl";
        hbfsim::CoverageWriterOptions options;
        options.mode = hbfsim::CoverageSyncMode::Record;
        hbfsim::CoverageWriter writer(path, options);
        fdatasync_calls = 0;
        for (int index = 0; index < 3; ++index) {
            CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(index)));
        }
        CHECK(fdatasync_calls.load() == 3);
        CHECK(lines(path) == 3);
    }

    // A denial is on disk, with everything before it, when it returns.
    {
        const auto path = root / "denial.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, kHour));
        for (int index = 0; index < 5; ++index) {
            CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(index)));
        }
        CHECK(!hbfsim::coverage_decision_permits_launch(writer, denied()));
        CHECK(lines(path) == 6);
    }

    // The record threshold synchronizes: once at the tenth record, not again
    // at the eleventh. Every record is in the file as soon as it is approved.
    {
        const auto path = root / "threshold.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(10, kHour));
        fdatasync_calls = 0;
        for (int index = 0; index < 10; ++index) {
            CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(index)));
        }
        CHECK(fdatasync_calls.load() == 1);
        CHECK(lines(path) == 10);
        CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(10)));
        CHECK(fdatasync_calls.load() == 1);
        CHECK(lines(path) == 11);
    }

    // A record older than the interval is on disk by the time the next
    // decision returns (timer or append-time check, whichever comes first).
    {
        const auto path = root / "interval.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, std::chrono::milliseconds(5)));
        CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(0)));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(1)));
        CHECK(lines(path) >= 1);
    }

    // An idle writer still flushes once the oldest record is older than the
    // interval (a process that later leaves through _exit keeps its records).
    {
        const auto path = root / "idle.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, std::chrono::milliseconds(20)));
        fdatasync_calls = 0;
        CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(0)));
        CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(1)));
        bool flushed = false;
        for (int wait = 0; wait < 100 && !flushed; ++wait) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            flushed = lines(path) == 2 && fdatasync_calls.load() >= 1;
        }
        CHECK(flushed);
    }

    // Destruction flushes.
    {
        const auto path = root / "destroy.jsonl";
        {
            hbfsim::CoverageWriter writer(path, buffered(4096, kHour));
            for (int index = 0; index < 7; ++index) {
                CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(index)));
            }
        }
        CHECK(lines(path) == 7);
    }

    // The coverage file is removed while the writer lives: it is created again
    // and the records approved afterwards are in it.
    {
        const auto path = root / "removed.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, kHour));
        CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(0)));
        writer.flush();
        std::filesystem::remove(path);
        for (int index = 1; index <= 3; ++index) {
            CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(index)));
        }
        CHECK(std::filesystem::exists(path));
        CHECK(lines(path) == 3);
        writer.flush();
        CHECK(lines(path) == 3);
    }

    // The coverage file is rotated (renamed away) while the writer lives: the
    // rotated file keeps its records, synchronized, and later records go to a
    // new file at the path.
    {
        const auto path = root / "rotated.jsonl";
        const auto rotated = root / "rotated.jsonl.1";
        hbfsim::CoverageWriter writer(path, buffered(4096, kHour));
        fdatasync_calls = 0;
        CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(0)));
        CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(1)));
        std::filesystem::rename(path, rotated);
        for (int index = 2; index <= 4; ++index) {
            CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(index)));
        }
        CHECK(fdatasync_calls.load() == 1);
        CHECK(lines(rotated) == 2);
        CHECK(lines(path) == 3);
    }

    // A background synchronization does not hold up approvals: while the
    // flusher's fdatasync of the pending records is slow (a busy disk), the
    // next decisions are written and approved at once.
    {
        const auto path = root / "slow-sync.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, std::chrono::milliseconds(5)));
        fdatasync_calls = 0;
        fdatasync_delay_ms = 300;
        CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(0)));
        for (int wait = 0; wait < 200 && fdatasync_calls.load() == 0; ++wait)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(fdatasync_calls.load() == 1);  // the flusher is inside its sync
        const auto start = std::chrono::steady_clock::now();
        for (int index = 1; index <= 3; ++index)
            CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(index)));
        const auto waited = std::chrono::steady_clock::now() - start;
        std::cout << "coverage_buffer: 3 approvals during a 300 ms background sync took "
                  << std::chrono::duration_cast<std::chrono::microseconds>(waited).count()
                  << " us\n";
        CHECK(waited < std::chrono::milliseconds(100));
        CHECK(lines(path) == 4);
        fdatasync_delay_ms = 0;
        writer.flush();
        CHECK(lines(path) == 4);
    }

    // Repeated decisions go through the queue: no system call each, every
    // record written once, in order, and complete, also between records that
    // do not go through it. The queue file goes with the writer.
    {
        const auto path = root / "queued.jsonl";
        constexpr int kRecords = 50000;
        const auto expected = [](int index) {
            auto decision = allowed(index % 7);
            decision.address = static_cast<std::uintptr_t>(index);
            return hbfsim::coverage_record_line(decision);
        };
        {
            hbfsim::CoverageWriter writer(path, buffered(1u << 20, std::chrono::milliseconds(3)));
            std::vector<hbfsim::CoverageText> texts;
            for (int kind = 0; kind < 7; ++kind)
                texts.push_back({hbfsim::coverage_record_tail(allowed(kind))});
            for (int index = 0; index < kRecords; ++index) {
                if (index % 1000 == 500) {
                    auto decision = allowed(index % 7);
                    decision.address = static_cast<std::uintptr_t>(index);
                    writer.append(decision);
                } else {
                    writer.append_allowed(static_cast<std::uintptr_t>(index), texts[index % 7]);
                }
            }
            CHECK(queue_files(root) == 1);
            writer.flush();
            CHECK(lines(path) == kRecords);
            for (int index = 0; index < 5; ++index)
                writer.append_allowed(static_cast<std::uintptr_t>(kRecords + index),
                                      texts[(kRecords + index) % 7]);
        }
        CHECK(queue_files(root) == 0);
        std::ifstream input(path);
        std::string line;
        int index = 0;
        bool same = true;
        for (; std::getline(input, line); ++index) same = same && line + '\n' == expected(index);
        CHECK(same);
        CHECK(index == kRecords + 5);
    }

    // Queued records reach the file by themselves; a denial brings them along.
    {
        const auto path = root / "queued-idle.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, std::chrono::milliseconds(20)));
        hbfsim::CoverageText text{hbfsim::coverage_record_tail(allowed(0))};
        for (int round = 1; round <= 3; ++round) {
            writer.append_allowed(0, text);
            bool written = false;
            for (int wait = 0; wait < 200 && !written; ++wait) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                written = lines(path) == static_cast<std::size_t>(round);
            }
            CHECK(written);
        }
        writer.append_allowed(0, text);
        CHECK(!hbfsim::coverage_decision_permits_launch(writer, denied()));
        CHECK(lines(path) == 5);
    }

    // Several threads, and a slow disk behind the background thread.
    {
        const auto path = root / "queued-threads.jsonl";
        {
            hbfsim::CoverageWriter writer(path, buffered(4096, std::chrono::milliseconds(2)));
            fdatasync_delay_ms = 10;
            std::vector<std::thread> threads;
            for (int thread = 0; thread < 4; ++thread)
                threads.emplace_back([&, thread] {
                    hbfsim::CoverageText text{hbfsim::coverage_record_tail(allowed(thread))};
                    for (int index = 0; index < 20000; ++index)
                        writer.append_allowed(static_cast<std::uintptr_t>(index), text);
                });
            for (auto& thread : threads) thread.join();
            fdatasync_delay_ms = 0;
        }
        CHECK(lines(path) == 80000);
    }

    // fork(): the child does not write the parent's queued records again and
    // queues its own.
    {
        const auto path = root / "queued-fork.jsonl";
        static hbfsim::CoverageWriter* writer =
            new hbfsim::CoverageWriter(path, buffered(4096, kHour));
        hbfsim::CoverageText text{hbfsim::coverage_record_tail(allowed(0))};
        for (int index = 0; index < 4; ++index) writer->append_allowed(1, text);
        const pid_t child = ::fork();
        if (child == 0) {
            for (int index = 0; index < 3; ++index) writer->append_allowed(2, text);
            delete writer;
            ::_exit(0);
        }
        for (int index = 0; index < 4; ++index) writer->append_allowed(1, text);
        int status = 0;
        CHECK(child > 0 && ::waitpid(child, &status, 0) == child);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        delete writer;
        CHECK(lines(path) == 11);
        CHECK(queue_files(root) == 0);
    }

    // Without a place for the queue every record is written at once.
    {
        const auto path = root / "queued-full.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, kHour));
        std::vector<hbfsim::CoverageText> texts;
        for (int kind = 0; kind < 17000; ++kind)  // more texts than a queue holds
            writer.append_allowed(3, texts.emplace_back(hbfsim::CoverageText{
                                         hbfsim::coverage_record_tail(allowed(kind))}));
        writer.flush();
        CHECK(lines(path) == 17000);
    }

    // A failing flush makes the next decision, and every later one, reject.
    {
        const auto path = root / "failing.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, kHour));
        for (int index = 0; index < 3; ++index) {
            CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(index)));
        }
        fail_next_fdatasync = 1;
        bool threw = false;
        try {
            writer.flush();
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(!hbfsim::coverage_decision_permits_launch(writer, allowed(3)));
        CHECK(!hbfsim::coverage_decision_permits_launch(writer, allowed(4)));
    }

    // The same for queued records.
    {
        const auto path = root / "failing-queued.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, std::chrono::milliseconds(5)));
        hbfsim::CoverageText text{hbfsim::coverage_record_tail(allowed(0))};
        writer.append_allowed(0, text);
        fail_next_fdatasync = 1;
        bool rejected = false;
        for (int wait = 0; wait < 400 && !rejected; ++wait) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            try {
                writer.append_allowed(0, text);
            } catch (const std::exception&) {
                rejected = true;
            }
        }
        CHECK(rejected);
        CHECK(!hbfsim::coverage_decision_permits_launch(writer, allowed(1)));
    }

    // A failing threshold flush rejects the decision that triggered it.
    {
        const auto path = root / "failing-threshold.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(2, kHour));
        CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(0)));
        fail_next_fdatasync = 1;
        CHECK(!hbfsim::coverage_decision_permits_launch(writer, allowed(1)));
        CHECK(!hbfsim::coverage_decision_permits_launch(writer, allowed(2)));
    }

    // An unwritable path rejects the first allowed decision.
    {
        hbfsim::CoverageWriter writer("/proc/1/hbfsim-coverage-buffer.json",
                                      buffered(4096, kHour));
        CHECK(!hbfsim::coverage_decision_permits_launch(writer, allowed(0)));
    }

    // An unusable path rejects only the decision at hand: once the directory
    // exists, the next decision is approved (as in record mode).
    {
        const auto directory = root / "late";
        const auto path = directory / "late.jsonl";
        hbfsim::CoverageWriter writer(path, buffered(4096, kHour));
        CHECK(!hbfsim::coverage_decision_permits_launch(writer, allowed(0)));
        std::filesystem::create_directories(directory);
        CHECK(hbfsim::coverage_decision_permits_launch(writer, allowed(1)));
        CHECK(lines(path) == 1);
    }

    // fork(): the child does not write the parent's pending records again.
    {
        const auto path = root / "fork.jsonl";
        static hbfsim::CoverageWriter* writer =
            new hbfsim::CoverageWriter(path, buffered(4096, kHour));
        for (int index = 0; index < 4; ++index) {
            CHECK(hbfsim::coverage_decision_permits_launch(*writer, allowed(index)));
        }
        const pid_t child = ::fork();
        if (child == 0) {
            const bool ok =
                hbfsim::coverage_decision_permits_launch(*writer, allowed(100));
            try {
                writer->flush();
            } catch (...) {
                ::_exit(3);
            }
            ::_exit(ok ? 0 : 4);
        }
        int status = 0;
        CHECK(child > 0 && ::waitpid(child, &status, 0) == child);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        writer->flush();
        CHECK(lines(path) == 5);
        delete writer;
    }

    // Selection from the environment.
    {
        ::unsetenv("HBFSIM_COVERAGE_SYNC");
        ::unsetenv("HBFSIM_COVERAGE_FLUSH_RECORDS");
        ::unsetenv("HBFSIM_COVERAGE_FLUSH_MS");
        auto options = hbfsim::coverage_writer_options_from_environment();
        CHECK(options.mode == hbfsim::CoverageSyncMode::Buffered);
        CHECK(options.flush_records == 1024);
        CHECK(options.flush_interval == std::chrono::milliseconds(200));
        ::setenv("HBFSIM_COVERAGE_SYNC", "record", 1);
        CHECK(hbfsim::coverage_writer_options_from_environment().mode ==
              hbfsim::CoverageSyncMode::Record);
        ::setenv("HBFSIM_COVERAGE_SYNC", "buffered", 1);
        ::setenv("HBFSIM_COVERAGE_FLUSH_RECORDS", "64", 1);
        ::setenv("HBFSIM_COVERAGE_FLUSH_MS", "15", 1);
        options = hbfsim::coverage_writer_options_from_environment();
        CHECK(options.mode == hbfsim::CoverageSyncMode::Buffered);
        CHECK(options.flush_records == 64);
        CHECK(options.flush_interval == std::chrono::milliseconds(15));
        ::setenv("HBFSIM_COVERAGE_SYNC", "sometimes", 1);
        ::setenv("HBFSIM_COVERAGE_FLUSH_RECORDS", "zero", 1);
        options = hbfsim::coverage_writer_options_from_environment();
        CHECK(options.mode == hbfsim::CoverageSyncMode::Record);
        CHECK(options.flush_records == 1024);
        ::unsetenv("HBFSIM_COVERAGE_SYNC");
        ::unsetenv("HBFSIM_COVERAGE_FLUSH_RECORDS");
        ::unsetenv("HBFSIM_COVERAGE_FLUSH_MS");
    }

    std::filesystem::remove_all(root);
    if (failures != 0) {
        std::cerr << failures << " coverage_buffer check(s) failed\n";
        return 1;
    }
    std::cout << "coverage_buffer: all checks passed\n";
    return 0;
}
