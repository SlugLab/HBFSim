#include <hbfsim/profile.hpp>

#include <hbfsim/fast_latency_config.hpp>
#include <json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <string>
#include <unordered_map>

namespace hbfsim
{

    std::string to_string(NandTechnology technology)
    {
        switch (technology)
        {
        case NandTechnology::Slc:
            return "SLC";
        case NandTechnology::Mlc:
            return "MLC";
        case NandTechnology::Tlc:
            return "TLC";
        case NandTechnology::Qlc:
            return "QLC";
        }
        throw ProfileError("unknown nand_technology");
    }

    NandTechnology nand_technology_from_string(const std::string &text)
    {
        if (text == "SLC")
            return NandTechnology::Slc;
        if (text == "MLC")
            return NandTechnology::Mlc;
        if (text == "TLC")
            return NandTechnology::Tlc;
        if (text == "QLC")
            return NandTechnology::Qlc;
        throw ProfileError("nand_technology must be one of SLC, MLC, TLC, QLC");
    }

    std::string to_string(PlaneAllocationScheme scheme)
    {
        switch (scheme)
        {
        case PlaneAllocationScheme::Cwdp:
            return "CWDP";
        case PlaneAllocationScheme::Cwpd:
            return "CWPD";
        case PlaneAllocationScheme::Cdwp:
            return "CDWP";
        case PlaneAllocationScheme::Cdpw:
            return "CDPW";
        case PlaneAllocationScheme::Cpwd:
            return "CPWD";
        case PlaneAllocationScheme::Cpdw:
            return "CPDW";
        case PlaneAllocationScheme::Wcdp:
            return "WCDP";
        case PlaneAllocationScheme::Wcpd:
            return "WCPD";
        case PlaneAllocationScheme::Wdcp:
            return "WDCP";
        case PlaneAllocationScheme::Wdpc:
            return "WDPC";
        case PlaneAllocationScheme::Wpcd:
            return "WPCD";
        case PlaneAllocationScheme::Wpdc:
            return "WPDC";
        case PlaneAllocationScheme::Dcwp:
            return "DCWP";
        case PlaneAllocationScheme::Dcpw:
            return "DCPW";
        case PlaneAllocationScheme::Dwcp:
            return "DWCP";
        case PlaneAllocationScheme::Dwpc:
            return "DWPC";
        case PlaneAllocationScheme::Dpcw:
            return "DPCW";
        case PlaneAllocationScheme::Dpwc:
            return "DPWC";
        case PlaneAllocationScheme::Pcwd:
            return "PCWD";
        case PlaneAllocationScheme::Pcdw:
            return "PCDW";
        case PlaneAllocationScheme::Pwcd:
            return "PWCD";
        case PlaneAllocationScheme::Pwdc:
            return "PWDC";
        case PlaneAllocationScheme::Pdcw:
            return "PDCW";
        case PlaneAllocationScheme::Pdwc:
            return "PDWC";
        }
        throw ProfileError("unknown plane_allocation_scheme");
    }

    PlaneAllocationScheme plane_allocation_scheme_from_string(const std::string &text)
    {
        static const std::unordered_map<std::string, PlaneAllocationScheme> schemes{
            {"CWDP", PlaneAllocationScheme::Cwdp},
            {"CWPD", PlaneAllocationScheme::Cwpd},
            {"CDWP", PlaneAllocationScheme::Cdwp},
            {"CDPW", PlaneAllocationScheme::Cdpw},
            {"CPWD", PlaneAllocationScheme::Cpwd},
            {"CPDW", PlaneAllocationScheme::Cpdw},
            {"WCDP", PlaneAllocationScheme::Wcdp},
            {"WCPD", PlaneAllocationScheme::Wcpd},
            {"WDCP", PlaneAllocationScheme::Wdcp},
            {"WDPC", PlaneAllocationScheme::Wdpc},
            {"WPCD", PlaneAllocationScheme::Wpcd},
            {"WPDC", PlaneAllocationScheme::Wpdc},
            {"DCWP", PlaneAllocationScheme::Dcwp},
            {"DCPW", PlaneAllocationScheme::Dcpw},
            {"DWCP", PlaneAllocationScheme::Dwcp},
            {"DWPC", PlaneAllocationScheme::Dwpc},
            {"DPCW", PlaneAllocationScheme::Dpcw},
            {"DPWC", PlaneAllocationScheme::Dpwc},
            {"PCWD", PlaneAllocationScheme::Pcwd},
            {"PCDW", PlaneAllocationScheme::Pcdw},
            {"PWCD", PlaneAllocationScheme::Pwcd},
            {"PWDC", PlaneAllocationScheme::Pwdc},
            {"PDCW", PlaneAllocationScheme::Pdcw},
            {"PDWC", PlaneAllocationScheme::Pdwc},
        };
        const auto iterator = schemes.find(text);
        if (iterator == schemes.end())
        {
            throw ProfileError(
                "plane_allocation_scheme must be one of the 24 channel/way/die/plane "
                "orderings, e.g. CWDP");
        }
        return iterator->second;
    }

    namespace
    {

        bool is_power_of_two(std::uint32_t value)
        {
            return value != 0 && (value & (value - 1)) == 0;
        }

        void require_nonzero(std::uint32_t value, const char *field)
        {
            if (value == 0)
            {
                throw ProfileError(std::string(field) + " must be greater than zero");
            }
        }

        MqsimGeometry legacy_geometry(const Profile &profile)
        {
            return {profile.channels, profile.chips_per_channel,
                    profile.dies_per_channel, profile.planes_per_die};
        }

        std::uint64_t calculate_blocks_per_plane(
            const Profile &profile, const MqsimGeometry &geometry)
        {
            if (profile.page_bytes == 0 || geometry.channels == 0 ||
                geometry.chips_per_channel == 0 ||
                geometry.dies_per_chip == 0 || geometry.planes_per_die == 0 ||
                profile.pages_per_block == 0)
            {
                throw ProfileError(
                    "capacity geometry must contain an integral number of blocks per plane");
            }

            const auto denominator =
                static_cast<unsigned __int128>(profile.page_bytes) * geometry.channels *
                geometry.chips_per_channel * geometry.dies_per_chip *
                geometry.planes_per_die *
                profile.pages_per_block;
            if (denominator > std::numeric_limits<std::uint64_t>::max() ||
                profile.capacity_bytes % static_cast<std::uint64_t>(denominator) != 0)
            {
                throw ProfileError(
                    "capacity geometry must contain an integral number of blocks per plane");
            }

            const auto blocks =
                profile.capacity_bytes / static_cast<std::uint64_t>(denominator);
            if (blocks == 0)
            {
                throw ProfileError(
                    "capacity geometry must contain an integral number of blocks per plane");
            }
            return blocks;
        }

        std::optional<EmpiricalVmemProfile> parse_empirical_vmem(
            const nlohmann::json &document)
        {
            const auto iterator = document.find("empirical_vmem");
            if (iterator == document.end())
            {
                return std::nullopt;
            }

            const auto &empirical = *iterator;
            const auto &curve = empirical.at("read_curve");
            if (!curve.is_array() || curve.size() != 6)
            {
                throw ProfileError(
                    "empirical_vmem read_curve must contain exactly 6 points");
            }

            EmpiricalVmemProfile parsed{
                .source_kind = empirical.at("source_kind").get<std::string>(),
                .source_sha256 = empirical.at("source_sha256").get<std::string>(),
                .source_capacity_bytes =
                    empirical.at("source_capacity_bytes").get<std::uint64_t>(),
                .quantile = empirical.at("quantile").get<std::string>(),
                .sample_count = empirical.at("sample_count").get<std::uint32_t>(),
                .read_curve = {},
                .program_p50_ns =
                    empirical.at("program_p50_ns").get<std::uint64_t>(),
                .program_p95_ns =
                    empirical.at("program_p95_ns").get<std::uint64_t>(),
            };
            for (std::size_t index = 0; index < parsed.read_curve.size(); ++index)
            {
                parsed.read_curve[index] = EmpiricalVmemPoint{
                    .pages = curve.at(index).at("pages").get<std::uint32_t>(),
                    .cumulative_ns =
                        curve.at(index).at("cumulative_ns").get<std::uint64_t>(),
                    .p95_ns = curve.at(index).at("p95_ns").get<std::uint64_t>(),
                };
            }
            return parsed;
        }

        // ---------------------------------------------------------- pools

        void reject_unknown_keys(const nlohmann::json &object,
                                 std::initializer_list<const char *> known,
                                 const char *where)
        {
            for (const auto &item : object.items())
            {
                const auto found = std::any_of(
                    known.begin(), known.end(),
                    [&](const char *key) { return item.key() == key; });
                if (!found)
                {
                    throw ProfileError(std::string("unknown key in ") + where +
                                       ": " + item.key());
                }
            }
        }

        arch::PoolKind pool_kind_from_string(const std::string &text)
        {
            if (text == "hbf")
                return arch::PoolKind::Hbf;
            if (text == "nvme")
                return arch::PoolKind::Nvme;
            if (text == "link_remote")
                return arch::PoolKind::LinkRemote;
            throw ProfileError("pool kind must be one of hbf, nvme, link_remote");
        }

        PoolProfile parse_pool(const nlohmann::json &entry, const Profile &profile)
        {
            if (!entry.is_object())
            {
                throw ProfileError("each pool must be a JSON object");
            }
            reject_unknown_keys(entry,
                                {"id", "kind", "read_latency_ns",
                                 "program_latency_ns", "bandwidth_bytes_per_s",
                                 "stacks", "page_bytes", "capacity_bytes",
                                 "hbm_cached", "l2_cached", "repeated_read_slowdown", "link", "read_latency_provider",
                                 "bandwidth_by_request_bytes", "native_tsv_utilization",
                                 "native_traffic"},
                                "pool");
            const auto &id = entry.at("id");
            if (!id.is_number_integer() || id.get<std::int64_t>() < 0 ||
                id.get<std::int64_t>() >= static_cast<std::int64_t>(arch::kMaxPools))
            {
                throw ProfileError("pool id must be an integer in [0, 8)");
            }
            PoolProfile pool{};
            pool.id = static_cast<std::uint32_t>(id.get<std::int64_t>());
            pool.kind = pool_kind_from_string(entry.at("kind").get<std::string>());
            pool.read_latency_ns = entry.at("read_latency_ns").get<std::uint64_t>();
            pool.program_latency_ns =
                entry.value("program_latency_ns", profile.program_latency_ns);
            pool.bandwidth_bytes_per_s =
                entry.at("bandwidth_bytes_per_s").get<std::uint64_t>();
            if (entry.contains("native_tsv_utilization"))
            {
                const auto &u = entry.at("native_tsv_utilization");
                if (!u.is_number())
                    throw ProfileError("native_tsv_utilization must be a number in [0, 1)");
                pool.native_tsv_utilization = u.get<double>();
            }
            if (const auto native = entry.find("native_traffic"); native != entry.end())
            {
                const auto text = native->is_string() ? native->get<std::string>() : std::string{};
                if (text == "count")
                    pool.native_traffic = NativeTraffic::Count;
                else if (text == "reserve")
                    pool.native_traffic = NativeTraffic::Reserve;
                else if (text == "borrow")
                    pool.native_traffic = NativeTraffic::Borrow;
                else
                    throw ProfileError("native_traffic must be count, reserve or borrow");
            }
            pool.stacks = entry.value("stacks", std::uint32_t{1});
            pool.page_bytes = entry.value("page_bytes", profile.page_bytes);
            pool.capacity_bytes =
                entry.value("capacity_bytes", profile.capacity_bytes);
            pool.hbm_cached = entry.value("hbm_cached", true);
            pool.l2_cached = entry.value("l2_cached", true);
            if (const auto slow = entry.find("repeated_read_slowdown"); slow != entry.end())
            {
                pool.repeated_read_slowdown = slow->get<std::vector<double>>();
                bool good = !pool.l2_cached && pool.repeated_read_slowdown.size() == 5;
                for (const auto v : pool.repeated_read_slowdown) good = good && v >= 1.0 && v <= 1000.0;
                if (!good)
                    throw ProfileError("pool repeated_read_slowdown needs l2_cached false and five factors of 1 to 1000");
            }
            if (const auto provider = entry.find("read_latency_provider");
                provider != entry.end())
            {
                try
                {
                    (void)fast_latency::parse_config_json(*provider);
                }
                catch (const std::exception &error)
                {
                    throw ProfileError(std::string("pool ") + error.what());
                }
                pool.read_latency_provider = provider->dump();
            }
            if (const auto points = entry.find("bandwidth_by_request_bytes");
                points != entry.end())
            {
                if (!points->is_array() || points->empty() || points->size() > 8)
                {
                    throw ProfileError("pool bandwidth_by_request_bytes must be an array of 1 to 8 points");
                }
                for (const auto &point : *points)
                {
                    if (!point.is_object())
                    {
                        throw ProfileError("pool bandwidth_by_request_bytes point must be a JSON object");
                    }
                    reject_unknown_keys(point, {"bytes", "bandwidth_bytes_per_s"},
                                        "pool bandwidth_by_request_bytes point");
                    RequestBandwidthPoint p{};
                    p.bytes = point.at("bytes").get<std::uint32_t>();
                    p.bandwidth_bytes_per_s = point.at("bandwidth_bytes_per_s").get<std::uint64_t>();
                    if (p.bytes == 0 || p.bandwidth_bytes_per_s == 0)
                    {
                        throw ProfileError("pool bandwidth_by_request_bytes needs bytes and bandwidth above 0");
                    }
                    if (!pool.bandwidth_by_request_bytes.empty() &&
                        p.bytes <= pool.bandwidth_by_request_bytes.back().bytes)
                    {
                        throw ProfileError("pool bandwidth_by_request_bytes sizes must increase");
                    }
                    pool.bandwidth_by_request_bytes.push_back(p);
                }
            }
            if (const auto link = entry.find("link"); link != entry.end())
            {
                if (!link->is_object())
                {
                    throw ProfileError("pool link must be a JSON object");
                }
                reject_unknown_keys(*link,
                                    {"rtt_ns", "bandwidth_bytes_per_s",
                                     "shared_with_native"},
                                    "pool link");
                pool.link = PoolLinkProfile{
                    .rtt_ns = link->at("rtt_ns").get<std::uint64_t>(),
                    .bandwidth_bytes_per_s =
                        link->at("bandwidth_bytes_per_s").get<std::uint64_t>(),
                    .shared_with_native = link->value("shared_with_native", false),
                };
            }
            return pool;
        }

        void parse_arch_pools(const nlohmann::json &document, Profile &profile)
        {
            if (const auto pools = document.find("pools"); pools != document.end())
            {
                if (!pools->is_array() || pools->empty() ||
                    pools->size() > arch::kMaxPools)
                {
                    throw ProfileError(
                        "pools must be a non-empty array of at most 8 pools");
                }
                for (const auto &entry : *pools)
                {
                    profile.pools.push_back(parse_pool(entry, profile));
                }
            }
            if (const auto selected = document.find("default_pool");
                selected != document.end())
            {
                if (!selected->is_number_integer() ||
                    selected->get<std::int64_t>() < 0 ||
                    selected->get<std::int64_t>() >=
                        static_cast<std::int64_t>(arch::kMaxPools))
                {
                    throw ProfileError("default_pool refers to an unknown pool id");
                }
                profile.default_pool =
                    static_cast<std::uint32_t>(selected->get<std::int64_t>());
            }
            if (const auto cache = document.find("hbm_cache"); cache != document.end())
            {
                if (!cache->is_object())
                {
                    throw ProfileError("hbm_cache must be a JSON object");
                }
                reject_unknown_keys(*cache,
                                    {"bytes", "page_bytes", "ways", "policy", "seed"},
                                    "hbm_cache");
                const auto policy = cache->value("policy", std::string("clock"));
                if (policy != "clock" && policy != "random")
                {
                    throw ProfileError("hbm_cache policy must be clock or random");
                }
                profile.arch_hbm_cache = HbmCacheProfile{
                    .bytes = cache->at("bytes").get<std::uint64_t>(),
                    .page_bytes = cache->value("page_bytes", profile.page_bytes),
                    .ways = cache->at("ways").get<std::uint32_t>(),
                    .policy = policy == "random" ? arch::ReplacementPolicy::Random
                                                 : arch::ReplacementPolicy::Clock,
                    .seed = cache->value("seed", std::uint64_t{0}),
                };
            }
            if (const auto filter = document.find("charge_filter");
                filter != document.end())
            {
                const auto text = filter->get<std::string>();
                if (text == "none")
                {
                    profile.charge_filter = ChargeFilter::None;
                }
                else if (text == "per_launch_page")
                {
                    profile.charge_filter = ChargeFilter::PerLaunchPage;
                }
                else
                {
                    throw ProfileError(
                        "charge_filter must be none or per_launch_page");
                }
            }
            profile.charge_filter_slots = document.value(
                "charge_filter_slots", arch::kDefaultFilterSlots);
        }

        void validate_arch_pools(const Profile &profile)
        {
            if (profile.pools.empty())
            {
                if (profile.arch_hbm_cache)
                {
                    throw ProfileError("hbm_cache requires pools");
                }
                if (profile.charge_filter != ChargeFilter::None)
                {
                    throw ProfileError("charge_filter requires pools");
                }
                if (profile.default_pool)
                {
                    throw ProfileError("default_pool refers to an unknown pool id");
                }
                return;
            }
            if (profile.pools.size() > arch::kMaxPools)
            {
                throw ProfileError(
                    "pools must be a non-empty array of at most 8 pools");
            }
            if (profile.empirical_vmem)
            {
                throw ProfileError("pools cannot be combined with empirical_vmem");
            }
            std::uint32_t seen = 0;
            for (const auto &pool : profile.pools)
            {
                if (pool.id >= arch::kMaxPools)
                {
                    throw ProfileError("pool id must be an integer in [0, 8)");
                }
                if ((seen & (1U << pool.id)) != 0)
                {
                    throw ProfileError("duplicate pool id");
                }
                seen |= 1U << pool.id;
                if (pool.kind != arch::PoolKind::Hbf &&
                    pool.kind != arch::PoolKind::Nvme &&
                    pool.kind != arch::PoolKind::LinkRemote)
                {
                    throw ProfileError(
                        "pool kind must be one of hbf, nvme, link_remote");
                }
                if (pool.read_latency_ns == 0)
                {
                    throw ProfileError("pool read_latency_ns must be greater than zero");
                }
                if (pool.program_latency_ns == 0)
                {
                    throw ProfileError(
                        "pool program_latency_ns must be greater than zero");
                }
                if (pool.bandwidth_bytes_per_s == 0)
                {
                    throw ProfileError(
                        "pool bandwidth_bytes_per_s must be greater than zero");
                }
                if (pool.native_tsv_utilization)
                {
                    const auto u = *pool.native_tsv_utilization;
                    if (!(u >= 0 && u < 1) || pool.bandwidth_bytes_per_s * (1.0L - u) < 1)
                        throw ProfileError("native_tsv_utilization must leave positive bandwidth");
                    if (pool.kind != arch::PoolKind::Hbf || pool.link || profile.arch_hbm_cache ||
                        !pool.bandwidth_by_request_bytes.empty())
                        throw ProfileError("shared TSVs require a fixed-bandwidth uncached HBF pool");
                }
                if (pool.native_traffic != NativeTraffic::None && !pool.native_tsv_utilization)
                    throw ProfileError("native_traffic requires native_tsv_utilization");
                if (pool.native_traffic == NativeTraffic::Reserve && *pool.native_tsv_utilization == 0)
                    throw ProfileError("native_traffic reserve needs a share above zero");
                if (pool.stacks == 0 || pool.stacks > arch::kMaxStacks)
                {
                    throw ProfileError("pool stacks must be in [1, 16]");
                }
                if (pool.page_bytes != profile.page_bytes)
                {
                    throw ProfileError(
                        "pool page_bytes must equal the profile page_bytes");
                }
                if (pool.capacity_bytes == 0)
                {
                    throw ProfileError("pool capacity_bytes must be greater than zero");
                }
                if (pool.link && pool.link->bandwidth_bytes_per_s == 0)
                {
                    throw ProfileError(
                        "pool link bandwidth_bytes_per_s must be greater than zero");
                }
                if (pool.kind == arch::PoolKind::LinkRemote && !pool.link)
                {
                    throw ProfileError("link_remote pool requires a link");
                }
            }
            if (profile.default_pool &&
                (*profile.default_pool >= arch::kMaxPools ||
                 (seen & (1U << *profile.default_pool)) == 0))
            {
                throw ProfileError("default_pool refers to an unknown pool id");
            }
            if (profile.arch_hbm_cache)
            {
                const auto &cache = *profile.arch_hbm_cache;
                if (cache.bytes == 0)
                {
                    throw ProfileError("hbm_cache bytes must be greater than zero");
                }
                if (cache.page_bytes != profile.page_bytes)
                {
                    throw ProfileError(
                        "hbm_cache page_bytes must equal the profile page_bytes");
                }
                if (cache.ways == 0 || cache.ways > arch::kMaxWays)
                {
                    throw ProfileError("hbm_cache ways must be in [1, 32]");
                }
                // Sets are rounded down: the modeled capacity is
                // floor(bytes / (page_bytes * ways)) * page_bytes * ways.
                const auto set_bytes =
                    static_cast<std::uint64_t>(cache.page_bytes) * cache.ways;
                if (cache.bytes < set_bytes)
                {
                    throw ProfileError(
                        "hbm_cache bytes must hold at least one set of page_bytes * ways");
                }
                if (cache.bytes / set_bytes >
                    std::numeric_limits<std::uint32_t>::max())
                {
                    throw ProfileError("hbm_cache has more than 2^32-1 sets");
                }
                if (cache.policy != arch::ReplacementPolicy::Clock &&
                    cache.policy != arch::ReplacementPolicy::Random)
                {
                    throw ProfileError("hbm_cache policy must be clock or random");
                }
                bool any_cached = false;
                unsigned __int128 cached_capacity = 0;
                for (const auto &pool : profile.pools)
                {
                    if (pool.hbm_cached)
                    {
                        any_cached = true;
                        cached_capacity += pool.capacity_bytes;
                    }
                }
                if (!any_cached)
                {
                    throw ProfileError(
                        "hbm_cache requires at least one hbm_cached pool");
                }
                if (cache.bytes > cached_capacity)
                {
                    throw ProfileError(
                        "hbm_cache bytes must not exceed the capacity of the pools it caches");
                }
            }
            if (profile.charge_filter == ChargeFilter::PerLaunchPage &&
                (profile.charge_filter_slots < arch::kFilterWays ||
                 !is_power_of_two(profile.charge_filter_slots)))
            {
                throw ProfileError(
                    "charge_filter_slots must be a power of two of at least 4");
            }
        }

    } // namespace

    Profile load_profile(const std::filesystem::path &path)
    {
        return load_profile(path, nullptr);
    }

    Profile load_profile(const std::filesystem::path &path, bool *shared_hbf_pool)
    {
        std::ifstream input(path);
        if (!input)
        {
            throw ProfileError("could not open profile: " + path.string());
        }

        try
        {
            const auto document = nlohmann::json::parse(input);
            Profile profile{
                .name = document.at("name").get<std::string>(),
                .capacity_bytes = document.at("capacity_bytes").get<std::uint64_t>(),
                .page_bytes = document.at("page_bytes").get<std::uint32_t>(),
                .read_latency_ns =
                    document.at("read_latency_ns").get<std::uint64_t>(),
                .program_latency_ns =
                    document.at("program_latency_ns").get<std::uint64_t>(),
                .channels = document.at("channels").get<std::uint32_t>(),
                .dies_per_channel =
                    document.at("dies_per_channel").get<std::uint32_t>(),
                .planes_per_die =
                    document.at("planes_per_die").get<std::uint32_t>(),
                .pages_per_block =
                    document.at("pages_per_block").get<std::uint32_t>(),
                .channel_width_bits =
                    document.at("channel_width_bits").get<std::uint32_t>(),
                .channel_transfer_rate_mtps =
                    document.at("channel_transfer_rate_mtps").get<std::uint32_t>(),
                .queue_depth = document.at("queue_depth").get<std::uint32_t>(),
                .aggregate_bandwidth_bytes_per_s =
                    document.at("aggregate_bandwidth_bytes_per_s")
                        .get<std::uint64_t>(),
                .hbm_cache_bytes =
                    document.at("hbm_cache_bytes").get<std::uint64_t>(),
                .reference_sample_rate =
                    document.at("reference_sample_rate").get<double>(),
                .reference_warmup_requests =
                    document.at("reference_warmup_requests").get<std::uint32_t>(),
                .time_scale = document.at("time_scale").get<std::uint32_t>(),
                .timing_tolerance_ns =
                    document.at("timing_tolerance_ns").get<std::uint64_t>(),
                .nand_technology = document.contains("nand_technology")
                                       ? nand_technology_from_string(
                                             document.at("nand_technology").get<std::string>())
                                       : NandTechnology::Slc,
                .plane_allocation_scheme = document.contains("plane_allocation_scheme")
                                               ? plane_allocation_scheme_from_string(
                                                     document.at("plane_allocation_scheme").get<std::string>())
                                               : PlaneAllocationScheme::Cwdp,
                .empirical_vmem = parse_empirical_vmem(document),
                .pools = {},
                .default_pool = std::nullopt,
                .arch_hbm_cache = std::nullopt,
                .charge_filter = ChargeFilter::None,
                .charge_filter_slots = arch::kDefaultFilterSlots,
            };
            // Per-level LSB/CSB/MSB/TSB latencies default to the flat scalar
            // fields so existing profiles behave exactly as before.
            profile.page_read_latency_lsb_ns = document.value(
                "page_read_latency_lsb_ns", profile.read_latency_ns);
            profile.page_read_latency_csb_ns = document.value(
                "page_read_latency_csb_ns", profile.read_latency_ns);
            profile.page_read_latency_msb_ns = document.value(
                "page_read_latency_msb_ns", profile.read_latency_ns);
            profile.page_read_latency_tsb_ns = document.value(
                "page_read_latency_tsb_ns", profile.read_latency_ns);
            profile.page_program_latency_lsb_ns = document.value(
                "page_program_latency_lsb_ns", profile.program_latency_ns);
            profile.page_program_latency_csb_ns = document.value(
                "page_program_latency_csb_ns", profile.program_latency_ns);
            profile.page_program_latency_msb_ns = document.value(
                "page_program_latency_msb_ns", profile.program_latency_ns);
            profile.page_program_latency_tsb_ns = document.value(
                "page_program_latency_tsb_ns", profile.program_latency_ns);
            profile.hbf_l2_priority = document.value("hbf_l2_priority", std::string{"unchanged"});
            if (profile.hbf_l2_priority != "unchanged" && profile.hbf_l2_priority != "normal" &&
                profile.hbf_l2_priority != "first" && profile.hbf_l2_priority != "last")
            {
                throw ProfileError("hbf_l2_priority must be unchanged, normal, first or last");
            }
            profile.chips_per_channel = document.value("chips_per_channel", std::uint32_t{1});
            if (const auto command = document.find("read_command_ns"); command != document.end())
                profile.read_command_ns = command->get<std::uint64_t>();
            profile.page_buffers_per_bank =
                document.value("page_buffers_per_bank", std::uint32_t{0});
            profile.request_bytes = document.value("request_bytes", std::uint32_t{0});
            parse_arch_pools(document, profile);
            validate_profile(profile);
            if (shared_hbf_pool)
            {
                const auto arch = document.find("hbfsim_arch");
                *shared_hbf_pool = arch == document.end()
                    ? profile.name == "arch-a5-hbf-pool" || profile.name == "arch-a5-hbf-pool-floor"
                    : arch->contains("id") && arch->at("id") == "a5-hbf-pool";
            }
            return profile;
        }
        catch (const ProfileError &)
        {
            throw;
        }
        catch (const nlohmann::json::exception &error)
        {
            throw ProfileError("invalid profile JSON: " + std::string(error.what()));
        }
    }

    void validate_profile(const Profile &profile)
    {
        validate_profile(profile, legacy_geometry(profile));
    }

    void validate_profile(const Profile &profile, const MqsimGeometry &geometry)
    {
        if (profile.capacity_bytes == 0)
        {
            throw ProfileError("capacity_bytes must be greater than zero");
        }
        if (!is_power_of_two(profile.page_bytes))
        {
            throw ProfileError("page_bytes must be a power of two");
        }
        if (profile.page_bytes < 512)
        {
            throw ProfileError(
                "page_bytes must be at least 512 for MQSim sector alignment");
        }
        if (profile.request_bytes != 0 &&
            (!is_power_of_two(profile.request_bytes) || profile.request_bytes < 64 ||
             profile.request_bytes > profile.page_bytes))
        {
            throw ProfileError("request_bytes must be a power of two from 64 to page_bytes");
        }
        if (profile.request_unit() != profile.page_bytes &&
            (!profile.pools.empty() || profile.empirical_vmem))
        {
            throw ProfileError("request_bytes below page_bytes requires a single device timed by MQSim");
        }
        if (profile.read_latency_ns == 0)
        {
            throw ProfileError("read_latency_ns must be greater than zero");
        }
        if (profile.program_latency_ns == 0)
        {
            throw ProfileError("program_latency_ns must be greater than zero");
        }
        require_nonzero(profile.channels, "channels");
        require_nonzero(profile.chips_per_channel, "chips_per_channel");
        require_nonzero(profile.dies_per_channel, "dies_per_channel");
        require_nonzero(profile.planes_per_die, "planes_per_die");
        require_nonzero(profile.pages_per_block, "pages_per_block");
        require_nonzero(profile.channel_width_bits, "channel_width_bits");
        require_nonzero(profile.channel_transfer_rate_mtps,
                        "channel_transfer_rate_mtps");
        require_nonzero(profile.queue_depth, "queue_depth");
        if (profile.aggregate_bandwidth_bytes_per_s == 0)
        {
            throw ProfileError(
                "aggregate_bandwidth_bytes_per_s must be greater than zero");
        }
        if (profile.hbm_cache_bytes > profile.capacity_bytes)
        {
            throw ProfileError("hbm_cache_bytes must not exceed capacity_bytes");
        }
        if (!std::isfinite(profile.reference_sample_rate) ||
            profile.reference_sample_rate < 0.0 ||
            profile.reference_sample_rate > 1.0)
        {
            throw ProfileError("reference_sample_rate must be in [0, 1]");
        }
        require_nonzero(profile.time_scale, "time_scale");
        calculate_blocks_per_plane(profile, geometry);

        if (profile.page_read_latency_lsb_ns == 0 ||
            profile.page_read_latency_csb_ns == 0 ||
            profile.page_read_latency_msb_ns == 0 ||
            profile.page_read_latency_tsb_ns == 0 ||
            profile.page_program_latency_lsb_ns == 0 ||
            profile.page_program_latency_csb_ns == 0 ||
            profile.page_program_latency_msb_ns == 0 ||
            profile.page_program_latency_tsb_ns == 0)
        {
            throw ProfileError(
                "per-level page read/program latencies must be greater than zero");
        }
        validate_arch_pools(profile);

        if (!profile.empirical_vmem)
        {
            return;
        }
        const auto &empirical = *profile.empirical_vmem;
        if (profile.page_bytes != 4096)
        {
            throw ProfileError("empirical_vmem requires page_bytes == 4096");
        }
        const auto valid_sha = empirical.source_sha256.size() == 64 &&
                               std::all_of(empirical.source_sha256.begin(),
                                           empirical.source_sha256.end(),
                                           [](char character)
                                           {
                                               return (character >= '0' &&
                                                       character <= '9') ||
                                                      (character >= 'a' &&
                                                       character <= 'f');
                                           });
        if (!valid_sha)
        {
            throw ProfileError(
                "empirical_vmem source_sha256 must be lowercase hexadecimal SHA256");
        }
        if (empirical.source_kind.empty())
        {
            throw ProfileError("empirical_vmem source_kind must not be empty");
        }
        if (empirical.source_capacity_bytes == 0)
        {
            throw ProfileError(
                "empirical_vmem source_capacity_bytes must be greater than zero");
        }
        if (empirical.quantile != "p50")
        {
            throw ProfileError("empirical_vmem quantile must be p50");
        }
        if (empirical.sample_count == 0)
        {
            throw ProfileError(
                "empirical_vmem sample_count must be greater than zero");
        }

        for (std::size_t index = 0; index < empirical.read_curve.size(); ++index)
        {
            const auto &point = empirical.read_curve[index];
            if (index != 0 &&
                point.pages <= empirical.read_curve[index - 1].pages)
            {
                throw ProfileError(
                    "empirical_vmem pages must be strictly increasing");
            }
            if (point.cumulative_ns == 0 ||
                (index != 0 && point.cumulative_ns <=
                                   empirical.read_curve[index - 1].cumulative_ns))
            {
                throw ProfileError(
                    "empirical_vmem P50 latency must be strictly increasing");
            }
            if (point.p95_ns < point.cumulative_ns)
            {
                throw ProfileError(
                    "empirical_vmem P95 latency must not be below P50");
            }
        }
        if (empirical.read_curve.back().pages > 1023)
        {
            throw ProfileError("empirical_vmem final page must not exceed 1023");
        }
        if (empirical.program_p50_ns == 0)
        {
            throw ProfileError(
                "empirical_vmem program P50 must be greater than zero");
        }
        if (empirical.program_p95_ns < empirical.program_p50_ns)
        {
            throw ProfileError(
                "empirical_vmem program P95 must not be below P50");
        }
    }

    std::uint64_t blocks_per_plane(const Profile &profile)
    {
        return calculate_blocks_per_plane(profile, legacy_geometry(profile));
    }

    std::uint64_t blocks_per_plane(const Profile &profile,
                                   const MqsimGeometry &geometry)
    {
        return calculate_blocks_per_plane(profile, geometry);
    }

    std::uint64_t native_stack_ps(const PoolProfile &pool)
    {
        if (pool.native_traffic != NativeTraffic::Reserve && pool.native_traffic != NativeTraffic::Borrow)
            return 0;
        const long double share = pool.native_traffic == NativeTraffic::Reserve ? *pool.native_tsv_utilization : 1.0L;
        const auto bandwidth = static_cast<std::uint64_t>(pool.bandwidth_bytes_per_s * share);
        const auto numerator = static_cast<unsigned __int128>(pool.page_bytes) * pool.stacks * 1'000'000'000'000ULL;
        return bandwidth == 0 ? 0 : static_cast<std::uint64_t>((numerator + bandwidth - 1) / bandwidth);
    }

    ArchPoolImage make_arch_pool_image(const Profile &profile,
                                       std::uint64_t generation,
                                       std::uint64_t base_address)
    {
        validate_profile(profile);
        if (profile.pools.empty())
        {
            throw ProfileError("make_arch_pool_image requires pools");
        }
        ArchPoolImage image{};
        auto &table = image.table;
        table.magic = arch::kTableMagic;
        table.version = arch::kTableVersion;
        table.table_bytes = sizeof(arch::ArchPoolTable);
        table.generation = generation;
        table.pool_count = static_cast<std::uint32_t>(profile.pools.size());
        table.default_pool = profile.default_pool.value_or(profile.pools.front().id);
        for (const auto &pool : profile.pools)
        {
            auto &params = table.pools[pool.id];
            params.read_latency_ns = pool.read_latency_ns;
            params.program_latency_ns = pool.program_latency_ns;
            params.bandwidth_bytes_per_s = pool.bandwidth_bytes_per_s;
            params.link_rtt_ns = pool.link ? pool.link->rtt_ns : 0;
            params.link_bandwidth_bytes_per_s =
                pool.link ? pool.link->bandwidth_bytes_per_s : 0;
            params.stacks = pool.stacks;
            params.page_bytes = pool.page_bytes;
            params.kind = static_cast<std::uint32_t>(pool.kind);
            params.flags = arch::kPoolPresent;
            if (pool.native_tsv_utilization)
            {
                // HBF sees the residual bandwidth, unless it may borrow. Both
                // the per-access helper and settle read this pool image. HBM
                // pages are held to their share only with native_traffic.
                params.flags |= arch::kPoolInterleaved;
                if (pool.native_traffic != NativeTraffic::Borrow)
                    params.bandwidth_bytes_per_s = static_cast<std::uint64_t>(
                        pool.bandwidth_bytes_per_s * (1.0L - *pool.native_tsv_utilization));
            }
            if (pool.link)
            {
                params.flags |= arch::kPoolHasLink;
                if (pool.link->shared_with_native)
                {
                    params.flags |= arch::kPoolSharedWithNative;
                }
            }
            if (pool.hbm_cached && profile.arch_hbm_cache)
            {
                params.flags |= arch::kPoolHbmCached;
            }
            params.id = pool.id;
        }
        if (profile.arch_hbm_cache)
        {
            const auto &cache = *profile.arch_hbm_cache;
            table.flags |= arch::kTableCacheEnabled;
            table.cache.ways = cache.ways;
            table.cache.sets = static_cast<std::uint32_t>(
                cache.bytes / (static_cast<std::uint64_t>(cache.page_bytes) * cache.ways));
            table.cache.policy = static_cast<std::uint32_t>(cache.policy);
            table.cache.page_bytes = cache.page_bytes;
            table.cache.seed = cache.seed;
        }
        if (profile.charge_filter == ChargeFilter::PerLaunchPage)
        {
            table.flags |= arch::kTableFilterEnabled;
            table.filter.ways = arch::kFilterWays;
            table.filter.sets = profile.charge_filter_slots / arch::kFilterWays;
            table.filter.policy =
                static_cast<std::uint32_t>(arch::ReplacementPolicy::Clock);
            table.filter.page_bytes = profile.page_bytes;
        }
        const auto layout = arch::arch_pool_layout(
            table.cache.sets, table.cache.ways, table.filter.sets, table.filter.ways);
        if (table.cache.sets != 0)
        {
            table.cache.sets_address = base_address + layout.cache_sets_offset;
            table.cache.entries_address = base_address + layout.cache_entries_offset;
        }
        if (table.filter.sets != 0)
        {
            table.filter.sets_address = base_address + layout.filter_sets_offset;
            table.filter.entries_address =
                base_address + layout.filter_entries_offset;
        }
        table.allocation_bytes = layout.total_bytes;
        image.allocation_bytes = layout.total_bytes;
        return image;
    }

} // namespace hbfsim
