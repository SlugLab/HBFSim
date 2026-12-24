#include "hbfsim/coverage.hpp"
#include "hbfsim/durable_append.hpp"

#include <json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <string_view>
#include <optional>
#include <unordered_map>

#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/mman.h>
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
    nlohmann::json record = {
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
    if (!decision.graph.empty()) {
        record["graph"] = decision.graph;
        record["graph_kernels"] = decision.graph_kernels;
        record["graph_modeled"] = decision.graph_modeled;
    }
    return record;
}

constexpr std::string_view kAddressPrefix = "{\"address\":";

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
    out += kAddressPrefix;
    append_json_unsigned(out, decision.address);
    out += ",\"allowed\":";
    boolean(decision.allowed);
    out += ",\"cubin_only\":";
    boolean(decision.cubin_only);
    if (!decision.graph.empty()) {
        out += ",\"graph\":";
        ascii = ascii && append_json_string(out, decision.graph);
        out += ",\"graph_kernels\":";
        append_json_unsigned(out, decision.graph_kernels);
        out += ",\"graph_modeled\":";
        append_json_unsigned(out, decision.graph_modeled);
    }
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

std::string coverage_record_tail(const GateDecision& decision)
{
    const auto line = coverage_record_line(decision);
    // Keys are in alphabetical order, so the address is always the first one.
    return line.substr(line.find_first_not_of("0123456789",
                                              kAddressPrefix.size()));
}

namespace {

// Records of remembered decisions wait here for the flusher thread, which
// writes them to the coverage file as text. The queue is a file next to the
// coverage file, mapped shared: an entry is in that file once it is stored, so
// it survives the process, however that ends. The file holds all that is
// needed to write the text (scripts/recover_coverage.py does so after a
// killed process) and is removed when the writer is destroyed.
constexpr std::uint64_t kQueueMagic = 0x3151564f43464248ULL;  // "HBFCOVQ1"
constexpr std::size_t kQueueEntries = 4096;
constexpr std::size_t kQueueTexts = 16384;
constexpr std::size_t kQueueTextBytes = 32 * 1024 * 1024;

struct QueueEntry {
    std::uint64_t text;     // index in Queue::texts
    std::uint64_t address;
};
struct QueueText {
    std::uint64_t offset;   // in Queue::bytes
    std::uint64_t length;
};
struct Queue {
    std::uint64_t magic;
    std::uint64_t entry_count;   // kQueueEntries
    std::uint64_t text_count;    // kQueueTexts
    std::uint64_t reserved;
    // Entries [written, stored) are waiting; entry i is entries[i % count].
    alignas(64) std::atomic<std::uint64_t> stored;
    alignas(64) std::atomic<std::uint64_t> written;
    alignas(64) QueueEntry entries[kQueueEntries];
    QueueText texts[kQueueTexts];
    char bytes[kQueueTextBytes];  // sparse: only what is used takes space
};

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
    Queue* queue{nullptr};
    int queue_fd{-1};
    std::string queue_path;
    bool queue_unusable{false};
    // Increased when the queue is closed: ids of its texts are void.
    std::uint64_t queue_generation{1};
    std::size_t queued_texts{0};
    std::size_t queued_text_bytes{0};
    std::unordered_map<std::string, std::uint64_t> text_ids;
    // Entries stored since the last fdatasync began.
    bool unsynced{false};
    // The flusher waits for work without a deadline: wake it for the next entry.
    bool idle{false};
    // The flusher is writing entries without holding the mutex. Until it is
    // done nobody else writes to fd or changes it.
    bool writing{false};
    std::condition_variable* written{nullptr};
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

void write_queued_locked(CoverageWriter::Buffer& buffer,
                         std::unique_lock<std::mutex>& lock);

// Writes the waiting entries, then fdatasync of the records written since the
// last one.
void flush_locked(CoverageWriter::Buffer& buffer,
                  std::unique_lock<std::mutex>& lock)
{
    if (buffer.failed) throw std::runtime_error(buffer.error);
    write_queued_locked(buffer, lock);
    // Records handed to a background sync still in progress are covered too:
    // fdatasync of fd makes everything written to the file durable.
    if (buffer.records == 0 && !buffer.unsynced && !buffer.syncing) return;
    try {
        sync_fd_locked(buffer);
        buffer.unsynced = false;
    } catch (const std::exception& failure) {
        fail_permanently(buffer, failure);
    }
}

void wait_until_written(CoverageWriter::Buffer& buffer,
                        std::unique_lock<std::mutex>& lock)
{
    while (buffer.writing) buffer.written->wait(lock);
}

// The text of the waiting entries up to stored.
std::string queued_text(const Queue& queue, std::uint64_t stored)
{
    std::string text;
    for (auto index = queue.written.load(std::memory_order_relaxed);
         index != stored; ++index) {
        const auto& entry = queue.entries[index % kQueueEntries];
        const auto& tail = queue.texts[entry.text];
        text += kAddressPrefix;
        append_json_unsigned(text, entry.address);
        text.append(queue.bytes + tail.offset, tail.length);
    }
    return text;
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
        if (buffer.records != 0 || buffer.unsynced) {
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

// One write(2) of whole records under the file lock, as append_durable_line
// does. Once it returns they are in the file: they survive _exit, exec and
// signals; only an OS crash before the next fdatasync can lose them.
void append_text(CoverageWriter::Buffer& buffer, const std::string& line)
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

// Writes every waiting entry to the coverage file. The caller holds the mutex.
void write_queued_locked(CoverageWriter::Buffer& buffer,
                         std::unique_lock<std::mutex>& lock)
{
    wait_until_written(buffer, lock);
    if (buffer.failed) throw std::runtime_error(buffer.error);
    if (buffer.queue == nullptr) return;
    auto& queue = *buffer.queue;
    const auto stored = queue.stored.load(std::memory_order_relaxed);
    if (queue.written.load(std::memory_order_relaxed) == stored) return;
    try {
        open_current_file_locked(buffer);
        append_text(buffer, queued_text(queue, stored));
    } catch (const std::exception& failure) {
        fail_permanently(buffer, failure);
    }
    queue.written.store(stored, std::memory_order_release);
}

void open_queue_locked(CoverageWriter::Buffer& buffer) noexcept
{
    buffer.queue_unusable = true;
    std::string path;
    try {
        path = buffer.path.string() + ".queue-" + std::to_string(::getpid());
    } catch (...) {
        return;
    }
    // A leftover of an earlier process with this number is not ours to use.
    (void)::unlink(path.c_str());
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) return;
    // The entries are written for the whole run; their blocks are reserved,
    // because storing to a page the disk has no room for raises SIGBUS. The
    // texts are reserved as they are added.
    void* mapping = MAP_FAILED;
    if (::ftruncate(fd, sizeof(Queue)) == 0 &&
        ::posix_fallocate(fd, 0, offsetof(Queue, bytes)) == 0)
        mapping = ::mmap(nullptr, sizeof(Queue), PROT_READ | PROT_WRITE,
                         MAP_SHARED, fd, 0);
    if (mapping == MAP_FAILED) {
        ::close(fd);
        (void)::unlink(path.c_str());
        return;
    }
    auto* queue = static_cast<Queue*>(mapping);
    queue->entry_count = kQueueEntries;
    queue->text_count = kQueueTexts;
    queue->magic = kQueueMagic;
    buffer.queue = queue;
    buffer.queue_fd = fd;
    buffer.queue_path = std::move(path);
    buffer.queue_unusable = false;
}

void close_queue(CoverageWriter::Buffer& buffer, bool remove) noexcept
{
    if (buffer.queue == nullptr) return;
    ::munmap(buffer.queue, sizeof(Queue));
    ::close(buffer.queue_fd);
    if (remove) (void)::unlink(buffer.queue_path.c_str());
    buffer.queue = nullptr;
    buffer.queue_fd = -1;
    buffer.queued_texts = buffer.queued_text_bytes = 0;
    buffer.text_ids.clear();
    ++buffer.queue_generation;
}

void flusher_loop(CoverageWriter::Buffer* buffer)
{
    std::unique_lock lock(buffer->mutex);
    auto* wake = buffer->wake;
    while (!buffer->stop) {
        const auto stored = buffer->queue == nullptr || buffer->failed
            ? 0 : buffer->queue->stored.load(std::memory_order_acquire);
        if (stored != 0 &&
            stored != buffer->queue->written.load(std::memory_order_relaxed)) {
            // Take what is there now as text, without holding up launches.
            bool opened = true;
            try {
                open_current_file_locked(*buffer);
            } catch (const std::exception& failure) {
                buffer->failed = true;
                buffer->error = std::string("coverage flush failed earlier: ") +
                                failure.what();
                std::cerr << "hbfsim coverage writer: " << failure.what() << '\n';
                opened = false;
            }
            if (!opened) continue;
            buffer->writing = true;
            lock.unlock();
            std::string error;
            try {
                append_text(*buffer, queued_text(*buffer->queue, stored));
            } catch (const std::exception& failure) {
                error = failure.what();
            }
            lock.lock();
            buffer->writing = false;
            if (error.empty()) {
                buffer->queue->written.store(stored, std::memory_order_release);
            } else if (!buffer->failed) {
                // Sticky: the next decision is rejected.
                buffer->failed = true;
                buffer->error = "coverage flush failed earlier: " + error;
                std::cerr << "hbfsim coverage writer: " << error << '\n';
            }
            buffer->written->notify_all();
            if (!error.empty()) continue;
        }
        if ((buffer->records == 0 && !buffer->unsynced) || buffer->failed) {
            buffer->idle = true;
            wake->wait(lock);
            buffer->idle = false;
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
                flush_locked(*buffer, lock);
            } catch (const std::exception& failure) {
                // Sticky: the next decision is rejected.
                std::cerr << "hbfsim coverage writer: " << failure.what() << '\n';
            }
            continue;
        }
        buffer->records = 0;
        // Entries that came in while the others were written wait for the
        // next round.
        buffer->unsynced = buffer->queue != nullptr &&
                           buffer->queue->stored.load(std::memory_order_relaxed) !=
                               buffer->queue->written.load(std::memory_order_relaxed);
        if (buffer->unsynced) buffer->oldest = std::chrono::steady_clock::now();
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
        if (buffer.written == nullptr) buffer.written = new std::condition_variable;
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
        std::unique_lock lock(buffer->mutex);
        try {
            flush_locked(*buffer, lock);
        } catch (const std::exception& failure) {
            std::cerr << "hbfsim coverage writer: " << failure.what() << '\n';
        }
        lock.release();  // held until fork() has returned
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
        buffer->unsynced = false;
        buffer->syncing = false;
        buffer->idle = false;
        // The queue is the parent's; the child opens its own.
        close_queue(*buffer, false);
        buffer->flusher = nullptr;  // the thread exists only in the parent
        buffer->wake = nullptr;
        buffer->written = nullptr;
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
    std::unique_lock lock(buffer_->mutex);
    bool complete = false;
    try {
        flush_locked(*buffer_, lock);
        complete = true;
    } catch (const std::exception& failure) {
        std::cerr << "hbfsim coverage writer: " << buffer_->records
                  << " pending record(s) not confirmed durable: " << failure.what()
                  << '\n';
    }
    // What could not be written stays in the queue file.
    close_queue(*buffer_, complete);
    delete buffer_->wake;
    delete buffer_->written;
    buffer_->wake = buffer_->written = nullptr;
    if (buffer_->fd >= 0) ::close(buffer_->fd);
}

void CoverageWriter::flush()
{
    if (!buffer_) return;
    std::unique_lock lock(buffer_->mutex);
    flush_locked(*buffer_, lock);
}

namespace {

// The text's index in the queue, entered there at its first use; false when
// there is no queue or no room.
bool queue_text_locked(CoverageWriter::Buffer& buffer, CoverageText& text)
{
    if (buffer.queue == nullptr && !buffer.queue_unusable) open_queue_locked(buffer);
    if (buffer.queue == nullptr) return false;
    if (text.generation == buffer.queue_generation) return true;
    const auto known = buffer.text_ids.find(text.tail);
    if (known != buffer.text_ids.end()) {
        text.index = known->second;
    } else {
        if (buffer.queued_texts == kQueueTexts ||
            text.tail.size() > kQueueTextBytes - buffer.queued_text_bytes ||
            ::posix_fallocate(buffer.queue_fd,
                              static_cast<off_t>(offsetof(Queue, bytes) +
                                                 buffer.queued_text_bytes),
                              static_cast<off_t>(text.tail.size())) != 0)
            return false;
        std::memcpy(buffer.queue->bytes + buffer.queued_text_bytes,
                    text.tail.data(), text.tail.size());
        text.index = buffer.queued_texts;
        buffer.queue->texts[text.index] = {buffer.queued_text_bytes,
                                           text.tail.size()};
        buffer.text_ids.emplace(text.tail, text.index);
        ++buffer.queued_texts;
        buffer.queued_text_bytes += text.tail.size();
    }
    text.generation = buffer.queue_generation;
    return true;
}

}  // namespace

void CoverageWriter::append_allowed(std::uintptr_t address, CoverageText& text)
{
    if (buffer_) {
        auto& buffer = *buffer_;
        std::unique_lock lock(buffer.mutex);
        if (buffer.failed) throw std::runtime_error(buffer.error);
        if (text.generation == buffer.queue_generation ||
            queue_text_locked(buffer, text)) {
            auto& queue = *buffer.queue;
            const auto count_waiting = [&] {
                return queue.stored.load(std::memory_order_relaxed) -
                       queue.written.load(std::memory_order_relaxed);
            };
            auto waiting = count_waiting();
            for (; waiting >= kQueueEntries; waiting = count_waiting())
                write_queued_locked(buffer, lock);
            const auto stored = queue.stored.load(std::memory_order_relaxed);
            queue.entries[stored % kQueueEntries] = {text.index, address};
            queue.stored.store(stored + 1, std::memory_order_release);
            if (!buffer.unsynced) {
                buffer.unsynced = true;
                if (buffer.records == 0)
                    buffer.oldest = std::chrono::steady_clock::now();
                if (buffer.flusher == nullptr) start_flusher_locked(buffer);
                if (buffer.idle) buffer.wake->notify_one();
            } else if (waiting == kQueueEntries / 2 && buffer.flusher != nullptr) {
                buffer.wake->notify_one();
            }
            return;
        }
    }
    append_line(std::string(kAddressPrefix) + std::to_string(address) + text.tail,
                true);
}

void CoverageWriter::append(const GateDecision& decision)
{
    append_line(coverage_record_line(decision), decision.allowed);
}

void CoverageWriter::append_line(const std::string& line, bool allowed)
{
    if (!buffer_) {
        std::scoped_lock lock(mutex_);
        append_durable_line(path_, line);
        return;
    }
    auto& buffer = *buffer_;
    std::unique_lock lock(buffer.mutex);
    if (buffer.failed) throw std::runtime_error(buffer.error);
    write_queued_locked(buffer, lock);
    // The record is in the file before the launch is approved; only the
    // fdatasync is batched. Opening (and creating) at the first record makes
    // an unusable path reject the first launch, as in record mode.
    open_current_file_locked(buffer);
    try {
        append_text(buffer, line);
    } catch (const std::exception& failure) {
        fail_permanently(buffer, failure);
    }
    const auto now = std::chrono::steady_clock::now();
    const bool first_pending = buffer.records == 0 && !buffer.unsynced;
    if (first_pending) buffer.oldest = now;
    ++buffer.records;
    if (!allowed || buffer.records >= buffer.flush_records) {
        flush_locked(buffer, lock);
    } else if (now - buffer.oldest >= buffer.flush_interval) {
        // Old records: the flusher synchronizes them without holding up this
        // decision; without a flusher thread, synchronize here.
        if (buffer.flusher != nullptr) {
            buffer.wake->notify_one();
        } else {
            start_flusher_locked(buffer);
            if (buffer.flusher == nullptr) flush_locked(buffer, lock);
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
