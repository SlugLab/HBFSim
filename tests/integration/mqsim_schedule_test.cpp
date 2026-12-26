// The cost of a read in MQSim must not grow with the channels and planes that have nothing to do. Upstream's scheduler asked
// every idle channel at every arrival, and each answer counted the free blocks of all planes of a chip twice: on the device
// of configs/profiles/arch/a3-single.json that was over half of the 10 us per read. The modeled times are those of the
// scheduler before the change, pinned here for reads and for writes with garbage collection.
#include <hbfsim/mqsim_online.hpp>
#include <hbfsim/profile.hpp>
#include <hbfsim/protocol.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <time.h>

namespace {
struct Result {
    std::uint64_t hash{14695981039346656037ULL}, last{0};
    double ns_per_request{0};
};

// Processor time of this thread: waiting for a busy machine does not count.
double thread_ns()
{
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return 1e9 * static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_nsec);
}

std::uint64_t next_random(std::uint64_t& x)
{
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    return x;
}

struct Access {
    std::uint64_t page;
    bool write;
};

// batch requests arrive together, the next ones when all of them have ended.
Result run(const hbfsim::Profile& profile, const std::vector<Access>& stream, std::size_t batch)
{
    hbfsim::MqsimOnlineEngine engine(profile);
    (void)engine.next_event_ns();
    Result result;
    std::vector<std::uint64_t> done(stream.size());
    const double start = thread_ns();
    for (std::size_t at = 0; at < stream.size();) {
        for (const auto end = std::min(stream.size(), at + batch); at < end; ++at) {
            hbfsim::HbfRequest r{};
            r.request_id = r.sequence = at + 1;
            r.arrival_ns = engine.current_time_ns();
            r.logical_address = stream[at].page * profile.page_bytes;
            r.bytes = static_cast<std::uint32_t>(profile.page_bytes);
            r.page_generation = 1;
            r.operation = static_cast<std::uint32_t>(stream[at].write ? hbfsim::RequestOperation::Write
                                                                      : hbfsim::RequestOperation::Read);
            engine.submit(r);
        }
        while (engine.pending() != 0) {
            const auto c = engine.run_next_completion();
            if (!c) return {};
            done[c->request_id - 1] = c->modeled_completion_ns;
        }
    }
    result.ns_per_request = (thread_ns() - start) / static_cast<double>(stream.size());
    for (auto t : done) {
        result.hash = (result.hash ^ t) * 1099511628211ULL;
        result.last = std::max(result.last, t);
    }
    return result;
}

std::vector<Access> random_reads(std::uint64_t pages, std::size_t count)
{
    std::vector<Access> stream;
    for (std::uint64_t x = 88172645463325252ULL; stream.size() < count;) stream.push_back({next_random(x) % pages, false});
    return stream;
}
}  // namespace

int main()
{
    const auto wide = hbfsim::load_profile("configs/profiles/arch/a3-single.json");  // 32 channels, 1,024 planes
    auto narrow = wide;
    narrow.channels = narrow.dies_per_channel = narrow.planes_per_die = 1;
    narrow.capacity_bytes = 4096ULL * narrow.pages_per_block * narrow.page_bytes;
    auto worn = wide;  // planes of 32 blocks of 8 pages: overwriting them makes garbage collection run
    worn.channels = 4, worn.dies_per_channel = 2, worn.planes_per_die = 2, worn.pages_per_block = 8, worn.queue_depth = 8;
    worn.capacity_bytes = 16ULL * 32 * 8 * worn.page_bytes;
    std::vector<Access> writes;
    std::uint64_t x = 88172645463325252ULL;
    for (std::uint64_t p = 0; p < 144 * 16; ++p) writes.push_back({p, true});
    for (std::uint64_t i = 0; i < 64 * 16; ++i) writes.push_back({i, true}), writes.push_back({next_random(x) % (144 * 16), false});

    int bad = 0;
    const auto expect = [&bad](const char* name, const Result& r, std::uint64_t hash, std::uint64_t last) {
        const bool same = r.hash == hash && r.last == last;
        std::printf("%s: hash %016llx, last %llu ns: %s\n", name, static_cast<unsigned long long>(r.hash),
                    static_cast<unsigned long long>(r.last), same ? "as before" : "DIFFERENT");
        bad += !same;
    };
    const auto reads = random_reads(65536, 4000);
    expect("reads, all at once", run(wide, reads, 4000), 0xfe7a02b657221c6d, 2'709'680);
    expect("reads, 50 at a time", run(wide, reads, 50), 0xe460ece7b11857b5, 7'600'490);
    expect("writes and collection", run(worn, writes, 8), 0x90a9e3c4ae787748, 122'270'812);

    // 8,192 planes against one. A read costs about 1.6 times as much; with the scheduler before the change it was 21 times.
    auto huge = wide;
    huge.dies_per_channel = huge.planes_per_die = 16;
    double slow = 1e30, fast = 1e30;
    for (int i = 0; i < 3; ++i) {
        slow = std::min(slow, run(huge, reads, 4000).ns_per_request);
        fast = std::min(fast, run(narrow, reads, 4000).ns_per_request);
    }
    std::printf("%.0f ns per read with 8,192 planes, %.0f ns with one\n", slow, fast);
    if (slow > 8 * fast) {
        std::printf("the cost of a read grows with idle planes\n");
        ++bad;
    }
    return bad != 0;
}
