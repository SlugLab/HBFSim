#include "hbfsim/coverage.hpp"
#include "hbfsim/durable_append.hpp"

#include <json.hpp>

#include <algorithm>
#include <charconv>
#include <string_view>
#include <optional>

#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <condition_variable>
#include <set>
#include <system_error>
#include <thread>
#include <stdexcept>

namespace hbfsim {
namespace {

nlohmann::json to_json(const GateDecision& decision)
{
    return {
        {"allowed", decision.allowed},
        {"module_id", decision.module_id},
        {"kernel", decision.kernel},
        {"ptx_target", decision.ptx_target},
        {"cubin_only", decision.cubin_only},
        {"reason", decision.reason},
        {"operation", decision.operation},
        {"inspected_parameters", decision.inspected_parameters},
        {"parameter_index", decision.parameter_index},
        {"parameter_offset", decision.parameter_offset},
        {"address", decision.address},
        {"range_policy", range_policy_name(decision.range_policy)},
        {"modeled", decision.modeled},
        {"requires_instrumented_execution",
         decision.requires_instrumented_execution},
        {"opaque_unmodeled", decision.opaque_unmodeled},
    };
}

// Appends value as a JSON string the way nlohmann::json::dump() (default
// arguments) writes it.  Returns false for a byte >= 0x80: those strings go
// through nlohmann, which validates UTF-8 and throws on invalid input.
bool append_json_string(std::string& out, std::string_view value)
{
    out.push_back('"');
    for (const char raw : value) {
        const auto byte = static_cast<unsigned char>(raw);
        if (byte >= 0x80) return false;
        switch (byte) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\t': out += "\\t"; break;
        case '\n': out += "\\n"; break;
        case '\f': out += "\\f"; break;
        case '\r': out += "\\r"; break;
        default:
            if (byte <= 0x1f) {
                static constexpr char hex[] = "0123456789abcdef";
                out += "\\u00";
                out.push_back(hex[byte >> 4]);
                out.push_back(hex[byte & 15]);
            } else {
                out.push_back(raw);
            }
        }
    }
    out.push_back('"');
    return true;
}

void append_json_unsigned(std::string& out, unsigned long long value)
{
    char digits[24];
    const auto [end, error] = std::to_chars(digits, digits + sizeof(digits), value);
    (void)error;
    out.append(digits, end);
}

}  // namespace

// One coverage record: the decision as a JSON object with its keys in
// nlohmann::json's (std::map) order, and a newline.  Written directly instead
// of building an nlohmann::json object for every launch; the bytes are the
// same (tests/cpu/coverage_record_line_test.cpp compares them).
std::string coverage_record_line(const GateDecision& decision)
{
    std::string out;
    out.reserve(256 + decision.module_id.size() + decision.kernel.size());
    const auto boolean = [&](bool value) { out += value ? "true" : "false"; };
    bool ascii = true;
    out += "{\"address\":";
    append_json_unsigned(out, decision.address);
    out += ",\"allowed\":";
    boolean(decision.allowed);
    out += ",\"cubin_only\":";
    boolean(decision.cubin_only);
    out += ",\"inspected_parameters\":";
    append_json_unsigned(out, decision.inspected_parameters);
    out += ",\"kernel\":";
    ascii = ascii && append_json_string(out, decision.kernel);
    out += ",\"modeled\":";
    boolean(decision.modeled);
    out += ",\"module_id\":";
    ascii = ascii && append_json_string(out, decision.module_id);
    out += ",\"opaque_unmodeled\":";
    boolean(decision.opaque_unmodeled);
    out += ",\"operation\":";
    ascii = ascii && append_json_string(out, decision.operation);
    out += ",\"parameter_index\":";
    append_json_unsigned(out, decision.parameter_index);
    out += ",\"parameter_offset\":";
    append_json_unsigned(out, decision.parameter_offset);
    out += ",\"ptx_target\":";
    ascii = ascii && append_json_string(out, decision.ptx_target);
    out += ",\"range_policy\":";
    ascii = ascii && append_json_string(out, range_policy_name(decision.range_policy));
    out += ",\"reason\":";
    ascii = ascii && append_json_string(out, decision.reason);
    out += ",\"requires_instrumented_execution\":";
    boolean(decision.requires_instrumented_execution);
    out += "}\n";
    if (!ascii) return to_json(decision).dump() + '\n';
    return out;
}

namespace {

}  // namespace

struct CoverageWriter::Buffer {
    std::filesystem::path path;
    std::size_t flush_records{1};
    std::chrono::milliseconds flush_interval{0};
    std::mutex mutex;
    // Descriptor of the file the records go to, and that file's identity, so
    // that a coverage file removed or replaced at its path is noticed.
    int fd{-1};
    dev_t device{0};
    ino_t inode{0};
    // Records written to fd since its last fdatasync.
    std::size_t records{0};
    std::chrono::steady_clock::time_point oldest{};
    bool failed{false};
    std::string error;
    // Background flush of an idle buffer. Pointers, because after fork() the
    // child has neither the thread nor a usable copy of its condition
    // variable: the child drops both (leaking them) and starts afresh.
    std::thread* flusher{nullptr};
    std::condition_variable* wake{nullptr};
    bool stop{false};
    // The flusher synchronizes a duplicate of fd without holding the mutex,
    // so that a slow fdatasync never holds up the decisions being appended.
    // While it does, the records it covers are no longer counted in records.
    bool syncing{false};
};

namespace {

[[noreturn]] void fail_io(const char* operation,
                          const std::filesystem::path& path, int error)
{
    throw std::runtime_error(std::string("unable to ") + operation + " " +
                             path.string() + ": " + std::strerror(error));
}

int open_for_append(const std::filesystem::path& path)
{
    for (;;) {
        int fd = ::open(path.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
        if (fd >= 0) return fd;
        if (errno != ENOENT) fail_io("open", path, errno);
        fd = ::open(path.c_str(),
                    O_WRONLY | O_APPEND | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd >= 0) {
            // Same rule as append_durable_line: a created file's directory
            // entry is synchronized before any record is trusted to it.
            const auto parent = path.parent_path().empty()
                                    ? std::filesystem::path{"."}
                                    : path.parent_path();
            const int directory =
                ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            int status = directory < 0 ? -1 : 0;
            if (directory >= 0) {
                do {
                    status = ::fsync(directory);
                } while (status != 0 && errno == EINTR);
            }
            const int saved = errno;
            if (directory >= 0) ::close(directory);
            if (status != 0) {
                ::close(fd);
                fail_io("sync directory for", path, saved);
            }
            return fd;
        }
        if (errno != EEXIST) fail_io("create", path, errno);
    }
}

// Any failure is permanent: records that were approved are not known to be in
// the file or durable, so every later decision is rejected.
[[noreturn]] void fail_permanently(CoverageWriter::Buffer& buffer,
                                   const std::exception& failure)
{
    buffer.failed = true;
    buffer.error = std::string("coverage flush failed earlier: ") +
                   failure.what();
    throw;
}

void sync_fd_locked(CoverageWriter::Buffer& buffer)
{
    int status;
    do {
        status = ::fdatasync(buffer.fd);
    } while (status != 0 && errno == EINTR);
    if (status != 0) fail_io("sync", buffer.path, errno);
    buffer.records = 0;
}

// fdatasync of the records written since the last one.
void flush_locked(CoverageWriter::Buffer& buffer)
{
    if (buffer.failed) throw std::runtime_error(buffer.error);
    // Records handed to a background sync still in progress are covered too:
    // fdatasync of fd makes everything written to the file durable.
    if (buffer.records == 0 && !buffer.syncing) return;
    try {
        sync_fd_locked(buffer);
    } catch (const std::exception& failure) {
        fail_permanently(buffer, failure);
    }
}

// Makes fd refer to the file now at the path. A file removed or replaced
// (rotated, re-created) since it was opened is first synchronized, so the
// records written to it stay durable where they went, and the path is opened
// again (created when missing), as record mode does for every record. A failed
// open rejects only the decision at hand, as in record mode; a failed sync of
// the old file is permanent.
void open_current_file_locked(CoverageWriter::Buffer& buffer)
{
    if (buffer.fd >= 0) {
        struct stat status {};
        if (::stat(buffer.path.c_str(), &status) == 0 &&
            status.st_dev == buffer.device && status.st_ino == buffer.inode) {
            return;
        }
        if (buffer.records != 0) {
            try {
                sync_fd_locked(buffer);
            } catch (const std::exception& failure) {
                fail_permanently(buffer, failure);
            }
        }
        ::close(buffer.fd);
        buffer.fd = -1;
    }
    const int fd = open_for_append(buffer.path);
    struct stat status {};
    if (::fstat(fd, &status) != 0) {
        const int error = errno;
        ::close(fd);
        fail_io("stat", buffer.path, error);
    }
    buffer.fd = fd;
    buffer.device = status.st_dev;
    buffer.inode = status.st_ino;
}

// One write(2) of one record under the file lock, as append_durable_line
// does. Once it returns the record is in the file: it survives _exit, exec and
// signals; only an OS crash before the next fdatasync can lose it.
void write_record_locked(CoverageWriter::Buffer& buffer, const std::string& line)
{
    int status;
    do {
        status = ::flock(buffer.fd, LOCK_EX);
    } while (status != 0 && errno == EINTR);
    if (status != 0) fail_io("lock", buffer.path, errno);
    int error = 0;
    std::size_t offset = 0;
    while (offset < line.size()) {
        const auto count =
            ::write(buffer.fd, line.data() + offset, line.size() - offset);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            error = count == 0 ? EIO : errno;
            break;
        }
        offset += static_cast<std::size_t>(count);
    }
    ::flock(buffer.fd, LOCK_UN);
    if (error != 0) fail_io("append", buffer.path, error);
}

void flusher_loop(CoverageWriter::Buffer* buffer)
{
    std::unique_lock lock(buffer->mutex);
    auto* wake = buffer->wake;
    while (!buffer->stop) {
        if (buffer->records == 0 || buffer->failed) {
            wake->wait(lock);
            continue;
        }
        const auto deadline = buffer->oldest + buffer->flush_interval;
        if (std::chrono::steady_clock::now() < deadline) {
            wake->wait_until(lock, deadline);
            continue;
        }
        // Synchronize the pending records outside the mutex, on a duplicate
        // descriptor (the writer may switch files meanwhile).
        const int fd = buffer->fd >= 0 ? ::dup(buffer->fd) : -1;
        if (fd < 0) {
            try {
                flush_locked(*buffer);
            } catch (const std::exception& failure) {
                // Sticky: the next decision is rejected.
                std::cerr << "hbfsim coverage writer: " << failure.what() << '\n';
            }
            continue;
        }
        buffer->records = 0;
        buffer->syncing = true;
        lock.unlock();
        int status;
        do {
            status = ::fdatasync(fd);
        } while (status != 0 && errno == EINTR);
        const int error = status != 0 ? errno : 0;
        ::close(fd);
        lock.lock();
        buffer->syncing = false;
        if (error != 0 && !buffer->failed) {
            // Sticky: the next decision is rejected.
            buffer->failed = true;
            buffer->error = std::string("coverage flush failed earlier: unable to sync ") +
                            buffer->path.string() + ": " + std::strerror(error);
            std::cerr << "hbfsim coverage writer: " << buffer->error << '\n';
        }
    }
}

// Called with buffer->mutex held when the first record becomes pending.
void start_flusher_locked(CoverageWriter::Buffer& buffer) noexcept
{
    if (buffer.flusher != nullptr) {
        buffer.wake->notify_one();
        return;
    }
    try {
        if (buffer.wake == nullptr) buffer.wake = new std::condition_variable;
        buffer.flusher = new std::thread(flusher_loop, &buffer);
    } catch (...) {
        // No thread: flushes still happen on append, denial, flush() and exit.
        buffer.flusher = nullptr;
    }
}

// Buffered writers alive in this process, for the fork handlers.
struct ForkRegistry {
    std::mutex mutex;
    std::set<CoverageWriter::Buffer*> buffers;
};

ForkRegistry& fork_registry()
{
    static auto* registry = new ForkRegistry;  // never destroyed: used at exit
    return *registry;
}

void prepare_fork() noexcept
{
    auto& registry = fork_registry();
    registry.mutex.lock();
    for (auto* buffer : registry.buffers) {
        buffer->mutex.lock();
        try {
            flush_locked(*buffer);
        } catch (const std::exception& failure) {
            std::cerr << "hbfsim coverage writer: " << failure.what() << '\n';
        }
    }
}

void after_fork_parent() noexcept
{
    auto& registry = fork_registry();
    for (auto* buffer : registry.buffers) buffer->mutex.unlock();
    registry.mutex.unlock();
}

void after_fork_child() noexcept
{
    auto& registry = fork_registry();
    for (auto* buffer : registry.buffers) {
        // Records written before fork() belong to the parent, which
        // synchronizes them (prepare_fork already did).
        buffer->records = 0;
        buffer->syncing = false;
        buffer->flusher = nullptr;  // the thread exists only in the parent
        buffer->wake = nullptr;
        buffer->mutex.unlock();
    }
    registry.mutex.unlock();
}

void register_buffer(CoverageWriter::Buffer* buffer)
{
    static std::once_flag handlers;
    std::call_once(handlers, [] {
        ::pthread_atfork(prepare_fork, after_fork_parent, after_fork_child);
    });
    auto& registry = fork_registry();
    std::lock_guard lock(registry.mutex);
    registry.buffers.insert(buffer);
}

void unregister_buffer(CoverageWriter::Buffer* buffer)
{
    auto& registry = fork_registry();
    std::lock_guard lock(registry.mutex);
    registry.buffers.erase(buffer);
}

std::optional<std::size_t> positive_environment(const char* name)
{
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return std::nullopt;
    char* end = nullptr;
    errno = 0;
    const auto parsed = std::strtoull(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || parsed == 0) {
        std::cerr << "hbfsim: ignoring " << name << "=" << value
                  << " (expected a positive integer)\n";
        return std::nullopt;
    }
    return static_cast<std::size_t>(parsed);
}

}  // namespace

CoverageWriterOptions coverage_writer_options_from_environment()
{
    CoverageWriterOptions options;
    options.mode = CoverageSyncMode::Buffered;
    const char* sync = std::getenv("HBFSIM_COVERAGE_SYNC");
    if (sync != nullptr && sync[0] != '\0') {
        if (std::strcmp(sync, "record") == 0) {
            options.mode = CoverageSyncMode::Record;
        } else if (std::strcmp(sync, "buffered") != 0) {
            std::cerr << "hbfsim: unknown HBFSIM_COVERAGE_SYNC=" << sync
                      << "; using record\n";
            options.mode = CoverageSyncMode::Record;
        }
    }
    if (const auto records = positive_environment("HBFSIM_COVERAGE_FLUSH_RECORDS"))
        options.flush_records = *records;
    if (const auto ms = positive_environment("HBFSIM_COVERAGE_FLUSH_MS"))
        options.flush_interval = std::chrono::milliseconds(*ms);
    return options;
}

CoverageWriter::CoverageWriter(std::filesystem::path path)
    : path_(std::move(path))
{
}

CoverageWriter::CoverageWriter(std::filesystem::path path,
                               CoverageWriterOptions options)
    : path_(std::move(path)), options_(options)
{
    if (options_.mode == CoverageSyncMode::Buffered) {
        buffer_ = std::make_unique<Buffer>();
        buffer_->path = path_;
        buffer_->flush_records = std::max<std::size_t>(1, options_.flush_records);
        buffer_->flush_interval = options_.flush_interval;
        register_buffer(buffer_.get());
    }
}

CoverageWriter::~CoverageWriter()
{
    if (!buffer_) return;
    unregister_buffer(buffer_.get());
    std::thread* flusher = nullptr;
    {
        std::lock_guard lock(buffer_->mutex);
        buffer_->stop = true;
        flusher = buffer_->flusher;
        buffer_->flusher = nullptr;
        if (buffer_->wake != nullptr) buffer_->wake->notify_all();
    }
    if (flusher != nullptr) {
        flusher->join();
        delete flusher;
    }
    delete buffer_->wake;
    buffer_->wake = nullptr;
    std::lock_guard lock(buffer_->mutex);
    try {
        flush_locked(*buffer_);
    } catch (const std::exception& failure) {
        std::cerr << "hbfsim coverage writer: " << buffer_->records
                  << " pending record(s) not confirmed durable: " << failure.what()
                  << '\n';
    }
    if (buffer_->fd >= 0) ::close(buffer_->fd);
}

void CoverageWriter::flush()
{
    if (!buffer_) return;
    std::lock_guard lock(buffer_->mutex);
    flush_locked(*buffer_);
}

void CoverageWriter::append(const GateDecision& decision)
{
    const std::string line = coverage_record_line(decision);
    if (!buffer_) {
        std::scoped_lock lock(mutex_);
        append_durable_line(path_, line);
        return;
    }
    auto& buffer = *buffer_;
    std::lock_guard lock(buffer.mutex);
    if (buffer.failed) throw std::runtime_error(buffer.error);
    // The record is in the file before the launch is approved; only the
    // fdatasync is batched. Opening (and creating) at the first record makes
    // an unusable path reject the first launch, as in record mode.
    open_current_file_locked(buffer);
    try {
        write_record_locked(buffer, line);
    } catch (const std::exception& failure) {
        fail_permanently(buffer, failure);
    }
    const auto now = std::chrono::steady_clock::now();
    const bool first_pending = buffer.records == 0;
    if (first_pending) buffer.oldest = now;
    ++buffer.records;
    if (!decision.allowed || buffer.records >= buffer.flush_records) {
        flush_locked(buffer);
    } else if (now - buffer.oldest >= buffer.flush_interval) {
        // Old records: the flusher synchronizes them without holding up this
        // decision; without a flusher thread, synchronize here.
        if (buffer.flusher != nullptr) {
            buffer.wake->notify_one();
        } else {
            start_flusher_locked(buffer);
            if (buffer.flusher == nullptr) flush_locked(buffer);
        }
    } else if (first_pending) {
        start_flusher_locked(buffer);
    }
}

bool try_append_coverage(CoverageWriter& writer,
                         const GateDecision& decision) noexcept
{
    try {
        writer.append(decision);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool coverage_decision_permits_launch(CoverageWriter& writer,
                                      const GateDecision& decision) noexcept
{
    // Auditability is part of the launch policy: a launch is approved only
    // when its decision is safe and written to the coverage file (record
    // mode: also synchronized; buffered: synchronized in batches).
    return try_append_coverage(writer, decision) && decision.allowed;
}

}  // namespace hbfsim