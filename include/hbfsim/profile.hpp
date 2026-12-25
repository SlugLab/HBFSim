#pragma once

#include <hbfsim/arch_pool.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hbfsim
{

    struct EmpiricalVmemPoint
    {
        std::uint32_t pages;
        std::uint64_t cumulative_ns;
        std::uint64_t p95_ns;
    };

    struct EmpiricalVmemProfile
    {
        std::string source_kind;
        std::string source_sha256;
        std::uint64_t source_capacity_bytes;
        std::string quantile;
        std::uint32_t sample_count;
        std::array<EmpiricalVmemPoint, 6> read_curve;
        std::uint64_t program_p50_ns;
        std::uint64_t program_p95_ns;
    };

    // One profile-wide flash cell type. QLC is not a native MQSim technology; the
    // four LSB/CSB/MSB/TSB latency levels below are what patches/mqsim/0002-qlc-
    // support.patch adds. Mixing multiple cell types within one device (e.g. an
    // SLC-cache/QLC-capacity design) is not supported: MQSim configures one
    // technology for the whole device.
    enum class NandTechnology
    {
        Slc,
        Mlc,
        Tlc,
        Qlc
    };

    // Host-side channel/die/plane striping order, forwarded to MQSim's
    // Flash_Plane_Allocation_Scheme_Type. This is MQSim's existing address-
    // interleaving-order knob (not previously exposed by HBFSim); it is the
    // closest available proxy for the spec's host-side AXI address interleaving,
    // expressed as which addressing axis (channel/way/die/plane) advances
    // fastest rather than as a raw byte granularity.
    enum class PlaneAllocationScheme
    {
        Cwdp,
        Cwpd,
        Cdwp,
        Cdpw,
        Cpwd,
        Cpdw,
        Wcdp,
        Wcpd,
        Wdcp,
        Wdpc,
        Wpcd,
        Wpdc,
        Dcwp,
        Dcpw,
        Dwcp,
        Dwpc,
        Dpcw,
        Dpwc,
        Pcwd,
        Pcdw,
        Pwcd,
        Pwdc,
        Pdcw,
        Pdwc,
    };

    // Optional architecture pools (docs/reference/arch-pools.md). A profile
    // without "pools" keeps the legacy single-channel fast path unchanged.
    struct PoolLinkProfile
    {
        std::uint64_t rtt_ns{0};
        std::uint64_t bandwidth_bytes_per_s{0};
        bool shared_with_native{false};
    };

    // One point of a pool's bandwidth as a function of request size: the
    // bytes one warp instruction reads from one page, and the pool's
    // bandwidth at that size (pool key bandwidth_by_request_bytes).
    struct RequestBandwidthPoint
    {
        std::uint32_t bytes{0};
        std::uint64_t bandwidth_bytes_per_s{0};
    };

    // Reads of pages that an interleaved stack keeps in HBM (pool key
    // native_traffic, ranges with HBFSIM_CACHE_POLICY_NATIVE). They have no
    // flash latency; the stack's TSVs carry them at the pool's bandwidth.
    enum class NativeTraffic
    {
        None,    // not registered: the GPU's own speed, not counted
        Count,   // counted per launch, at the GPU's own speed
        Reserve, // held to native_tsv_utilization, as HBF is to the rest
        Borrow,  // one queue with HBF: each side can use what the other leaves
    };

    struct PoolProfile
    {
        std::uint32_t id{0};
        arch::PoolKind kind{arch::PoolKind::Hbf};
        std::uint64_t read_latency_ns{0};
        std::uint64_t program_latency_ns{0};
        // Whole pool (all stacks / drives together); split evenly per stack.
        std::uint64_t bandwidth_bytes_per_s{0};
        std::uint32_t stacks{1};
        std::uint32_t page_bytes{0};
        std::uint64_t capacity_bytes{0};
        bool hbm_cached{true};
        // Whether the GPU's L2 cache keeps lines of this memory. False for host
        // memory over PCIe: every load of a byte crosses the link again.
        bool l2_cached{true};
        // With l2_cached false: transfer time of a byte, relative to a single
        // read, when a launch loads its pages 1, 2, 4, 8 and 16 times.
        std::vector<double> repeated_read_slowdown;
        std::optional<PoolLinkProfile> link;
        // FAST settle read-latency provider of this pool as JSON text
        // (include/hbfsim/fast_latency_config.hpp); empty = fixed provider.
        std::string read_latency_provider;
        // Pool bandwidth by request size, at most 8 points with increasing
        // bytes; empty = bandwidth_bytes_per_s at every size (HBF profiles).
        // Used by the FAST settle bandwidth term (fast_settle::RequestBandwidth).
        std::vector<RequestBandwidthPoint> bandwidth_by_request_bytes;
        // Interleaved HBM/HBF stacks reserve this fraction of every TSV
        // channel for native traffic. Zero still selects striped accounting.
        std::optional<double> native_tsv_utilization;
        NativeTraffic native_traffic{NativeTraffic::None};
    };

    // Time of one HBM page on its stack's TSVs, ps; 0: not charged.
    std::uint64_t native_stack_ps(const PoolProfile &pool);

    // Device-side set-associative HBM cache in front of the hbm_cached pools.
    // Unrelated to Profile::hbm_cache_bytes, which sizes the capacity-mode
    // host frame cache.
    struct HbmCacheProfile
    {
        std::uint64_t bytes{0};
        std::uint32_t page_bytes{0};
        std::uint32_t ways{0};
        arch::ReplacementPolicy policy{arch::ReplacementPolicy::Clock};
        std::uint64_t seed{0};
    };

    enum class ChargeFilter
    {
        None,
        PerLaunchPage
    };

    struct Profile
    {
        std::string name;
        std::uint64_t capacity_bytes;
        std::uint32_t page_bytes;
        std::uint64_t read_latency_ns;
        std::uint64_t program_latency_ns;
        std::uint32_t channels;
        std::uint32_t dies_per_channel;
        std::uint32_t planes_per_die;
        std::uint32_t pages_per_block;
        std::uint32_t channel_width_bits;
        std::uint32_t channel_transfer_rate_mtps;
        std::uint32_t queue_depth;
        std::uint64_t aggregate_bandwidth_bytes_per_s;
        std::uint64_t hbm_cache_bytes;
        double reference_sample_rate;
        std::uint32_t reference_warmup_requests;
        std::uint32_t time_scale;
        std::uint64_t timing_tolerance_ns;
        NandTechnology nand_technology{NandTechnology::Slc};
        std::uint64_t page_read_latency_lsb_ns{0};
        std::uint64_t page_read_latency_csb_ns{0};
        std::uint64_t page_read_latency_msb_ns{0};
        std::uint64_t page_read_latency_tsb_ns{0};
        std::uint64_t page_program_latency_lsb_ns{0};
        std::uint64_t page_program_latency_csb_ns{0};
        std::uint64_t page_program_latency_msb_ns{0};
        std::uint64_t page_program_latency_tsb_ns{0};
        PlaneAllocationScheme plane_allocation_scheme{PlaneAllocationScheme::Cwdp};
        std::optional<EmpiricalVmemProfile> empirical_vmem;
        std::vector<PoolProfile> pools;
        std::optional<std::uint32_t> default_pool;
        std::optional<HbmCacheProfile> arch_hbm_cache;
        ChargeFilter charge_filter{ChargeFilter::None};
        std::uint32_t charge_filter_slots{arch::kDefaultFilterSlots};
        // L2 eviction priority of loads that read HBF ranges (FAST settle
        // modes; HBFSIM_HBF_L2_PRIORITY overrides): "unchanged" (default,
        // nothing emitted), "normal", "first" or "last".
        std::string hbf_l2_priority{"unchanged"};
        // Detailed media geometry of the Comprehensive path (docs/reference/
        // flash-geometry.md). MQSim reads one die per chip at a time, so a
        // bank that senses independently is one chip.
        std::uint32_t chips_per_channel{1};
        // Set: commands travel beside the channel's data bus (the HBF core
        // dies have their own command path) and a read command takes this
        // long. Unset: MQSim's ONFI NV-DDR2 timing, where every command holds
        // the bus for 290 ns.
        std::optional<std::uint64_t> read_command_ns;
        // Page buffers per bank (the HBF specification's cache buffers): a
        // read of a page that is still in a buffer needs no array read.
        // 0 keeps the previous behavior, one array read per request.
        std::uint32_t page_buffers_per_bank{0};
        // Bytes one read request moves over the interface, 64 to page_bytes.
        // The array still senses pages of page_bytes. 0: whole pages, with the
        // bus timing of MQSim.
        std::uint32_t request_bytes{0};
        [[nodiscard]] std::uint32_t request_unit() const noexcept
        {
            return request_bytes != 0 ? request_bytes : page_bytes;
        }
    };

    // Host image of the device table for a validated profile with pools.
    // Tag-array addresses are base_address + layout offsets.
    struct ArchPoolImage
    {
        arch::ArchPoolTable table;
        std::uint64_t allocation_bytes;
    };

    // Effective MQSim geometry. The legacy Profile has one chip per channel;
    // opt-in HBF layouts derive more chips without reinterpreting its die fields.
    struct MqsimGeometry
    {
        std::uint32_t channels;
        std::uint32_t chips_per_channel;
        std::uint32_t dies_per_chip;
        std::uint32_t planes_per_die;
    };

    std::string to_string(NandTechnology technology);
    NandTechnology nand_technology_from_string(const std::string &text);
    std::string to_string(PlaneAllocationScheme scheme);
    PlaneAllocationScheme plane_allocation_scheme_from_string(const std::string &text);

    class ProfileError : public std::runtime_error
    {
    public:
        using std::runtime_error::runtime_error;
    };

    Profile load_profile(const std::filesystem::path &path);
    // Let the runtime resolve the shared HBF pool in the same parse without changing Profile.
    Profile load_profile(const std::filesystem::path &path, bool *shared_hbf_pool);
    void validate_profile(const Profile &profile);
    void validate_profile(const Profile &profile, const MqsimGeometry &geometry);
    std::uint64_t blocks_per_plane(const Profile &profile);
    std::uint64_t blocks_per_plane(const Profile &profile,
                                   const MqsimGeometry &geometry);
    ArchPoolImage make_arch_pool_image(const Profile &profile,
                                       std::uint64_t generation,
                                       std::uint64_t base_address);

} // namespace hbfsim