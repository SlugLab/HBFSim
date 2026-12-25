#include <hbfsim/mqsim_online.hpp>

#include <Engine.h>
#include <Flash_Parameter_Set.h>
#include <Host_Interface_HBF.h>
#include <FTL.h>
#include <Flash_Command.h>
#include <IO_Flow_Parameter_Set.h>
#include <Logical_Address_Partitioning_Unit.h>
#include <NVM_PHY_ONFI_NVDDR2.h>
#include <SSD_Device.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <fstream>
#include <limits>
#include <memory>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hbfsim
{
    namespace
    {

        constexpr std::uint64_t kSectorBytes = 512;

        Flash_Technology_Type to_mqsim_technology(NandTechnology technology)
        {
            switch (technology)
            {
            case NandTechnology::Slc:
                return Flash_Technology_Type::SLC;
            case NandTechnology::Mlc:
                return Flash_Technology_Type::MLC;
            case NandTechnology::Tlc:
                return Flash_Technology_Type::TLC;
            case NandTechnology::Qlc:
                return Flash_Technology_Type::QLC;
            }
            throw std::invalid_argument("unknown NandTechnology");
        }

        SSD_Components::Flash_Plane_Allocation_Scheme_Type to_mqsim_scheme(
            PlaneAllocationScheme scheme)
        {
            using Scheme = SSD_Components::Flash_Plane_Allocation_Scheme_Type;
            switch (scheme)
            {
            case PlaneAllocationScheme::Cwdp:
                return Scheme::CWDP;
            case PlaneAllocationScheme::Cwpd:
                return Scheme::CWPD;
            case PlaneAllocationScheme::Cdwp:
                return Scheme::CDWP;
            case PlaneAllocationScheme::Cdpw:
                return Scheme::CDPW;
            case PlaneAllocationScheme::Cpwd:
                return Scheme::CPWD;
            case PlaneAllocationScheme::Cpdw:
                return Scheme::CPDW;
            case PlaneAllocationScheme::Wcdp:
                return Scheme::WCDP;
            case PlaneAllocationScheme::Wcpd:
                return Scheme::WCPD;
            case PlaneAllocationScheme::Wdcp:
                return Scheme::WDCP;
            case PlaneAllocationScheme::Wdpc:
                return Scheme::WDPC;
            case PlaneAllocationScheme::Wpcd:
                return Scheme::WPCD;
            case PlaneAllocationScheme::Wpdc:
                return Scheme::WPDC;
            case PlaneAllocationScheme::Dcwp:
                return Scheme::DCWP;
            case PlaneAllocationScheme::Dcpw:
                return Scheme::DCPW;
            case PlaneAllocationScheme::Dwcp:
                return Scheme::DWCP;
            case PlaneAllocationScheme::Dwpc:
                return Scheme::DWPC;
            case PlaneAllocationScheme::Dpcw:
                return Scheme::DPCW;
            case PlaneAllocationScheme::Dpwc:
                return Scheme::DPWC;
            case PlaneAllocationScheme::Pcwd:
                return Scheme::PCWD;
            case PlaneAllocationScheme::Pcdw:
                return Scheme::PCDW;
            case PlaneAllocationScheme::Pwcd:
                return Scheme::PWCD;
            case PlaneAllocationScheme::Pwdc:
                return Scheme::PWDC;
            case PlaneAllocationScheme::Pdcw:
                return Scheme::PDCW;
            case PlaneAllocationScheme::Pdwc:
                return Scheme::PDWC;
            }
            throw std::invalid_argument("unknown PlaneAllocationScheme");
        }

        std::uint64_t checked_end(std::uint64_t start, std::uint64_t bytes)
        {
            if (bytes > std::numeric_limits<std::uint64_t>::max() - start)
            {
                throw std::invalid_argument("HBF request address range overflows");
            }
            return start + bytes;
        }

        void configure_mqsim(const Profile &profile,
                             const MqsimGeometry &geometry)
        {
            Device_Parameter_Set::Seed = 123;
            Device_Parameter_Set::Enabled_Preconditioning = false;
            Device_Parameter_Set::Memory_Type = NVM::NVM_Type::FLASH;
            Device_Parameter_Set::HostInterface_Type = HostInterface_Types::HBF;
            Device_Parameter_Set::IO_Queue_Depth = static_cast<std::uint16_t>(
                std::min<std::uint32_t>(profile.queue_depth,
                                        std::numeric_limits<std::uint16_t>::max()));
            Device_Parameter_Set::Caching_Mechanism =
                SSD_Components::Caching_Mechanism::SIMPLE;
            Device_Parameter_Set::Address_Mapping =
                SSD_Components::Flash_Address_Mapping_Type::PAGE_LEVEL;
            Device_Parameter_Set::Plane_Allocation_Scheme =
                to_mqsim_scheme(profile.plane_allocation_scheme);
            Device_Parameter_Set::Ideal_Mapping_Table = true;
            Device_Parameter_Set::Overprovisioning_Ratio = 0.0;
            Device_Parameter_Set::Flash_Channel_Count = geometry.channels;
            Device_Parameter_Set::Flash_Channel_Width = profile.channel_width_bits / 8;
            Device_Parameter_Set::Channel_Transfer_Rate =
                profile.channel_transfer_rate_mtps;
            Device_Parameter_Set::Chip_No_Per_Channel = geometry.chips_per_channel;
            Device_Parameter_Set::Flash_Comm_Protocol =
                SSD_Components::ONFI_Protocol::NVDDR2;

            Flash_Parameter_Set::Flash_Technology = to_mqsim_technology(profile.nand_technology);
            Flash_Parameter_Set::CMD_Suspension_Support =
                NVM::FlashMemory::Command_Suspension_Mode::NONE;
            Flash_Parameter_Set::Page_Read_Latency_LSB = profile.page_read_latency_lsb_ns;
            Flash_Parameter_Set::Page_Read_Latency_CSB = profile.page_read_latency_csb_ns;
            Flash_Parameter_Set::Page_Read_Latency_MSB = profile.page_read_latency_msb_ns;
            Flash_Parameter_Set::Page_Read_Latency_TSB = profile.page_read_latency_tsb_ns;
            Flash_Parameter_Set::Page_Program_Latency_LSB = profile.page_program_latency_lsb_ns;
            Flash_Parameter_Set::Page_Program_Latency_CSB = profile.page_program_latency_csb_ns;
            Flash_Parameter_Set::Page_Program_Latency_MSB = profile.page_program_latency_msb_ns;
            Flash_Parameter_Set::Page_Program_Latency_TSB = profile.page_program_latency_tsb_ns;
            Flash_Parameter_Set::Block_Erase_Latency = profile.program_latency_ns * 10;
            Flash_Parameter_Set::Suspend_Erase_Time = 0;
            Flash_Parameter_Set::Suspend_Program_Time = 0;
            Flash_Parameter_Set::Die_No_Per_Chip = geometry.dies_per_chip;
            Flash_Parameter_Set::Plane_No_Per_Die = geometry.planes_per_die;
            Flash_Parameter_Set::Block_No_Per_Plane =
                static_cast<unsigned int>(blocks_per_plane(profile, geometry));
            Flash_Parameter_Set::Page_No_Per_Block = profile.pages_per_block;
            Flash_Parameter_Set::Page_Capacity = profile.page_bytes;
            Flash_Parameter_Set::Page_Metadat_Capacity = 0;
        }

    } // namespace

    class ArrivalInjector final : public MQSimEngine::Sim_Object
    {
    public:
        using Handler = std::function<void(MQSimEngine::Sim_Event *)>;

        explicit ArrivalInjector(Handler handler, const char* name = "HBFSim.ArrivalInjector")
            : Sim_Object(name), handler_(std::move(handler))
        {
        }

        void Start_simulation() override {}
        void Validate_simulation_config() override {}
        void Execute_simulator_event(MQSimEngine::Sim_Event *event) override;

    private:
        Handler handler_;
    };

    class MqsimOnlineEngine::Impl
    {
    public:
        struct Submission
        {
            HbfRequest descriptor;
            SSD_Components::User_Request *mqsim_request;
            bool readmitted{false};
        };

        explicit Impl(const Profile &requested_profile,
                      std::optional<ucie::HbfBankLayout> requested_layout = std::nullopt)
            : profile(requested_profile),
              hbf_layout(std::move(requested_layout)),
              geometry(hbf_layout
                  ? ucie::hbf_mqsim_geometry(profile, *hbf_layout)
                  : MqsimGeometry{profile.channels, profile.chips_per_channel,
                                   profile.dies_per_channel, profile.planes_per_die}),
              queue_depth(std::max<std::size_t>(1, requested_profile.queue_depth))
        {
            validate_profile(profile, geometry);
            if (profile.channel_width_bits % 8 != 0)
            {
                throw std::invalid_argument(
                    "channel_width_bits must be divisible by eight for MQSim");
            }
            if (blocks_per_plane(profile, geometry) < 4)
            {
                throw std::invalid_argument(
                    "MQSim requires at least four blocks per plane");
            }

            Simulator->Reset();
            configure_mqsim(profile, geometry);

            flow.Device_Level_Data_Caching_Mode =
                SSD_Components::Caching_Mode::TURNED_OFF;
            flow.Priority_Class = IO_Flow_Priority_Class::URGENT;
            flow.Initial_Occupancy_Percentage = 0;
            flows.push_back(&flow);
            device = std::make_unique<SSD_Device>(&parameters, &flows);
            SSD_Components::NVM_PHY_ONFI_NVDDR2::HBF_Separate_Command_Path =
                profile.read_command_ns.has_value();
            if (profile.read_command_ns)
            {
                for (auto *base : device->Channels)
                {
                    auto *channel = static_cast<SSD_Components::ONFI_Channel_NVDDR2 *>(base);
                    for (unsigned planes = 1; planes <= 4; ++planes)
                        channel->ReadCommandTime[planes] = *profile.read_command_ns * planes;
                }
            }
            if (profile.request_bytes != 0)
            {
                // MQSim senses the page; transfer() below charges the bus for
                // the bytes of each request, which MQSim cannot express: it
                // counts sectors of 512 bytes and whole nanoseconds.
                for (auto *base : device->Channels)
                    static_cast<SSD_Components::ONFI_Channel_NVDDR2 *>(base)->TwoUnitDataOutTime = 0;
                bus_free_fs.resize(geometry.channels);
            }
            if (profile.page_buffers_per_bank != 0)
            {
                buffers.resize(static_cast<std::size_t>(geometry.channels) *
                               geometry.chips_per_channel * geometry.dies_per_chip *
                               geometry.planes_per_die);
                for (auto &bank : buffers)
                    bank.resize(profile.page_buffers_per_bank);
            }
            if (hbf_layout &&
                Utils::Logical_Address_Partitioning_Unit::Get_total_device_lha_count()
                    != profile.capacity_bytes / kSectorBytes)
                throw std::logic_error("native MQSim capacity differs from HBF stack profile");
            host = dynamic_cast<SSD_Components::Host_Interface_HBF *>(
                device->Host_interface);
            if (host == nullptr)
            {
                throw std::runtime_error("MQSim did not construct the HBF interface");
            }

            injector = std::make_unique<ArrivalInjector>(
                [this](MQSimEngine::Sim_Event *event)
                {
                    submit_to_device(static_cast<Submission *>(event->Parameters));
                });
            Simulator->AddObject(injector.get());
        }

        ~Impl()
        {
            flush_staged();
            while (pending_requests != 0 && Simulator->Run_next_event())
            {
            }
            // Requests still waiting for a queue slot were never handed to
            // MQSim, so this object still owns them.
            for (auto *waiting : admission_queue)
            {
                delete waiting->mqsim_request;
                delete waiting;
            }
            admission_queue.clear();
            if (native_sink_installed)
                SSD_Components::NVM_PHY_ONFI_NVDDR2::Clear_hbf_command_observation_sink();
            Simulator->Reset();
            injector.reset();
            clock_injector.reset();
            device.reset();
        }

        void flush_staged()
        {
            std::sort(staged.begin(), staged.end(),
                      [](const Submission *left, const Submission *right)
                      {
                          if (left->descriptor.arrival_ns !=
                              right->descriptor.arrival_ns)
                          {
                              return left->descriptor.arrival_ns <
                                     right->descriptor.arrival_ns;
                          }
                          return left->descriptor.sequence <
                                 right->descriptor.sequence;
                      });
            for (auto *submission : staged)
            {
                Simulator->Register_sim_event(submission->descriptor.arrival_ns,
                                              injector.get(), submission);
            }
            staged.clear();
        }

        // The device accepts at most queue_depth requests concurrently. A
        // request whose arrival event fires while the device is full waits in
        // admission_queue and is re-registered when a slot frees, so the wait
        // shows up in the request's modeled latency. Without this bound the
        // adapter handed MQSim every request the moment its arrival event
        // fired, which models a device with unlimited outstanding requests.
        void submit_to_device(Submission *submission)
        {
            if (submission->readmitted)
            {
                // release_admission_slots already took the slot for this
                // request; taking a second one here would overcount.
                submission->readmitted = false;
                dispatch_to_device(submission);
                return;
            }
            observe(MqsimEventKind::Arrival, submission->descriptor,
                    static_cast<std::uint64_t>(Simulator->Time()));
            if (!buffers.empty() && served_by_page_buffer(submission))
                return;
            if (in_device >= queue_depth)
            {
                admission_queue.push_back(submission);
                return;
            }
            ++in_device;
            dispatch_to_device(submission);
        }

        // Page buffers of the bank that holds the request's page. A read of a
        // buffered page needs no array read: it completes now, or together
        // with the array read that is filling the buffer. Any other read
        // takes the least recently used buffer of its bank. Returns true when
        // the request needs no array read of its own.
        bool served_by_page_buffer(Submission *submission)
        {
            const auto &request = submission->descriptor;
            const auto page = request.logical_address / profile.page_bytes;
            auto &bank = buffers[page % buffers.size()];
            const auto held = std::find_if(bank.begin(), bank.end(), [page](const PageBuffer &b)
                                           { return b.state != PageBuffer::Empty && b.page == page; });
            if (request.operation == static_cast<std::uint32_t>(RequestOperation::Write))
            {
                if (held != bank.end() && held->state == PageBuffer::Filled)
                    held->state = PageBuffer::Empty;
                return false;
            }
            if (request.logical_address % profile.page_bytes + request.bytes > profile.page_bytes)
                return false;
            if (held == bank.end())
            {
                auto victim = std::min_element(bank.begin(), bank.end(), [](const PageBuffer &a, const PageBuffer &b)
                                               { return std::pair(a.state == PageBuffer::Filling, a.used) <
                                                        std::pair(b.state == PageBuffer::Filling, b.used); });
                *victim = PageBuffer{page, ++buffer_clock, PageBuffer::Filling};
                return false;
            }
            held->used = ++buffer_clock;
            ++buffer_hits;
            if (held->state == PageBuffer::Filling)
                buffer_waiters[page].push_back(request);
            else
                complete(request, static_cast<std::uint64_t>(Simulator->Time()));
            delete submission->mqsim_request;
            delete submission;
            return true;
        }

        // With request_bytes: the data of a read whose page is in a buffer at
        // ready_ns crosses the bus of its channel, first come first served,
        // and counts against the aggregate bandwidth. Times are in fs, because
        // 64 bytes take 0.67 ns on a channel of 96 GB/s.
        std::uint64_t transfer(const HbfRequest &request, std::uint64_t ready_ns)
        {
            constexpr Femto ns = 1'000'000;
            const auto page = request.logical_address / profile.page_bytes;
            const auto cost = [&request](std::uint64_t bytes_per_s)
            {
                return static_cast<Femto>(request.bytes) * ns * 1'000'000'000 / bytes_per_s;
            };
            auto &bus = bus_free_fs[page % bus_free_fs.size()];
            bus = std::max(bus, ready_ns * ns) +
                  cost(std::uint64_t{profile.channel_width_bits} / 8 *
                       profile.channel_transfer_rate_mtps * 1'000'000);
            aggregate_fs = std::max(aggregate_fs, request.arrival_ns * ns) +
                           cost(profile.aggregate_bandwidth_bytes_per_s);
            return static_cast<std::uint64_t>((std::max(bus, aggregate_fs) + ns - 1) / ns);
        }

        [[nodiscard]] bool sized_read(const HbfRequest &request) const
        {
            return profile.request_bytes != 0 &&
                   request.operation == static_cast<std::uint32_t>(RequestOperation::Read);
        }

        void complete(const HbfRequest &request, std::uint64_t completion_ns)
        {
            completion_ns = std::max(completion_ns, request.arrival_ns);
            if (sized_read(request))
                completion_ns = transfer(request, completion_ns);
            // Channels drain independently, so a later read can be ready first.
            auto at = completions.end();
            if (profile.request_bytes != 0)
                while (at != completions.begin() && std::prev(at)->modeled_completion_ns > completion_ns)
                    --at;
            completions.insert(at, HbfCompletion{
                .request_id = request.request_id,
                .modeled_completion_ns = completion_ns,
                .modeled_ns = completion_ns - request.arrival_ns,
                .service_ns = 0,
                .cache_frame_address = 0,
                .page_generation = request.page_generation,
                .status = static_cast<std::uint32_t>(RequestStatus::Ready),
                .checksum = 0,
                .reserved = 0,
            });
        }

        void fill_page_buffer(const HbfRequest &request, std::uint64_t completion_ns)
        {
            if (buffers.empty() ||
                request.operation == static_cast<std::uint32_t>(RequestOperation::Write))
                return;
            const auto page = request.logical_address / profile.page_bytes;
            for (auto &buffer : buffers[page % buffers.size()])
                if (buffer.state == PageBuffer::Filling && buffer.page == page)
                    buffer.state = PageBuffer::Filled;
            if (const auto waiting = buffer_waiters.find(page); waiting != buffer_waiters.end())
            {
                for (const auto &waiter : waiting->second)
                    complete(waiter, completion_ns);
                buffer_waiters.erase(waiting);
            }
        }

        // The caller has already taken the slot in in_device.
        void dispatch_to_device(Submission *submission)
        {
            observe(MqsimEventKind::Admission, submission->descriptor,
                    static_cast<std::uint64_t>(Simulator->Time()));
            host->Submit_hbf_request(
                submission->mqsim_request,
                [this, descriptor = submission->descriptor](
                    SSD_Components::User_Request *, sim_time_type completion_ns)
                {
                    auto bounded_completion = static_cast<std::uint64_t>(completion_ns);
                    if (sized_read(descriptor))
                    {
                        complete(descriptor, bounded_completion);
                        fill_page_buffer(descriptor, bounded_completion);
                        --in_device;
                        observe(MqsimEventKind::Completion, descriptor, bounded_completion,
                                bounded_completion);
                        release_admission_slots();
                        return;
                    }
                    const auto transfer_ns = static_cast<std::uint64_t>(
                        (static_cast<unsigned __int128>(descriptor.bytes) *
                             1000000000ULL +
                         profile.aggregate_bandwidth_bytes_per_s - 1) /
                        profile.aggregate_bandwidth_bytes_per_s);
                    bandwidth_cursor_ns =
                        std::max(bandwidth_cursor_ns, descriptor.arrival_ns) +
                        transfer_ns;
                    bounded_completion =
                        std::max(bounded_completion, bandwidth_cursor_ns);
                    completions.push_back(HbfCompletion{
                        .request_id = descriptor.request_id,
                        .modeled_completion_ns = bounded_completion,
                        .modeled_ns = bounded_completion - descriptor.arrival_ns,
                        .service_ns = 0,
                        .cache_frame_address = 0,
                        .page_generation = descriptor.page_generation,
                        .status =
                            static_cast<std::uint32_t>(RequestStatus::Ready),
                        .checksum = 0,
                        .reserved = 0,
                    });
                    fill_page_buffer(descriptor, bounded_completion);
                    --in_device;
                    observe(MqsimEventKind::Completion, descriptor,
                            static_cast<std::uint64_t>(completion_ns),
                            bounded_completion);
                    release_admission_slots();
                });
            delete submission;
        }

        // Called from inside a completion callback, which runs while MQSim is
        // servicing an event. Handing the next request straight to
        // Submit_hbf_request here would re-enter request segmentation from
        // within request completion, so the waiting request is registered as a
        // fresh arrival event at the current simulation time instead.
        void release_admission_slots()
        {
            while (in_device < queue_depth && !admission_queue.empty())
            {
                auto *next = admission_queue.front();
                admission_queue.pop_front();
                next->readmitted = true;
                ++in_device;
                Simulator->Register_sim_event(Simulator->Time(),
                                              injector.get(), next);
            }
        }

        void ensure_clock()
        {
            if (clock_injector) return;
            clock_injector = std::make_unique<ArrivalInjector>(
                [this](MQSimEngine::Sim_Event* event)
                {
                    if (event->Type == 1) horizon_reached = true;
                    else ready_marker_reached = true;
                }, "HBFSim.ExternalClock");
            Simulator->AddObject(clock_injector.get());
        }

        void observe(MqsimEventKind kind, const HbfRequest &request,
                     std::uint64_t time_ns,
                     std::uint64_t modeled_completion_ns = 0)
        {
            if (!observations_enabled)
            {
                return;
            }
            observations.push_back(MqsimObservation{
                .kind = kind,
                .request_id = request.request_id,
                .arrival_ns = request.arrival_ns,
                .time_ns = time_ns,
                .modeled_completion_ns = modeled_completion_ns,
                .bytes = request.bytes,
                .device_outstanding = in_device,
            });
        }

        Profile profile;
        std::optional<ucie::HbfBankLayout> hbf_layout;
        MqsimGeometry geometry;
        Device_Parameter_Set parameters;
        IO_Flow_Parameter_Set flow;
        std::vector<IO_Flow_Parameter_Set *> flows;
        std::unique_ptr<SSD_Device> device;
        SSD_Components::Host_Interface_HBF *host{nullptr};
        std::unique_ptr<ArrivalInjector> injector;
        std::unique_ptr<ArrivalInjector> clock_injector;
        bool horizon_reached{false};
        bool ready_marker_reached{false};
        std::vector<Submission *> staged;
        std::deque<HbfCompletion> completions;
        std::size_t pending_requests{0};
        std::uint64_t bandwidth_cursor_ns{0};
        using Femto = unsigned __int128;
        std::vector<Femto> bus_free_fs; // per channel, with request_bytes
        Femto aggregate_fs{0};
        // queue_depth is the profile's declared depth. in_device counts the
        // requests holding one of those slots: handed to MQSim and not yet
        // completed, plus any re-registered at the current time by
        // release_admission_slots. admission_queue holds the requests that
        // arrived while every slot was taken.
        std::size_t queue_depth{1};
        std::size_t in_device{0};
        std::deque<Submission *> admission_queue;
        struct PageBuffer
        {
            enum State { Empty, Filling, Filled };
            std::uint64_t page{0};
            std::uint64_t used{0};
            State state{Empty};
        };
        std::vector<std::vector<PageBuffer>> buffers; // per bank
        std::unordered_map<std::uint64_t, std::vector<HbfRequest>> buffer_waiters;
        std::uint64_t buffer_clock{0};
        std::uint64_t buffer_hits{0};
        bool has_submitted{false};
        bool observations_enabled{false};
        std::vector<MqsimObservation> observations;
        struct NativeExpected {
            ucie::HbfReadBank bank;
            NativeReadProof proof;
            std::set<std::uint64_t> transaction_ids;
        };
        std::map<std::uint64_t,NativeExpected> native_expected;
        bool native_sink_installed{false};
    };

    void ArrivalInjector::Execute_simulator_event(MQSimEngine::Sim_Event *event)
    {
        handler_(event);
    }

    MqsimOnlineEngine::MqsimOnlineEngine(const Profile &profile)
        : impl_(std::make_unique<Impl>(profile))
    {
    }

    MqsimOnlineEngine::MqsimOnlineEngine(
        const Profile &profile, const ucie::HbfBankLayout &layout)
        : impl_(std::make_unique<Impl>(profile, layout))
    {
    }

    MqsimOnlineEngine::~MqsimOnlineEngine() = default;
    MqsimOnlineEngine::MqsimOnlineEngine(MqsimOnlineEngine &&) noexcept = default;
    MqsimOnlineEngine &MqsimOnlineEngine::operator=(MqsimOnlineEngine &&) noexcept =
        default;

    void MqsimOnlineEngine::submit(const HbfRequest &request)
    {
        const bool sized = impl_->sized_read(request);
        if (sized && (request.bytes != impl_->profile.request_bytes ||
                      request.logical_address % request.bytes != 0))
        {
            throw std::invalid_argument("a read must be one aligned unit of request_bytes");
        }
        if (!sized && (request.bytes == 0 || request.bytes % kSectorBytes != 0 ||
                       request.logical_address % kSectorBytes != 0))
        {
            throw std::invalid_argument(
                "MQSim requests must be non-empty and 512-byte aligned");
        }
        if (checked_end(request.logical_address, request.bytes) >
            impl_->profile.capacity_bytes)
        {
            throw std::out_of_range("MQSim request exceeds profile capacity");
        }
        if (Simulator->Has_started() && request.arrival_ns < Simulator->Time())
        {
            throw std::invalid_argument(
                "MQSim request arrival precedes current simulation time");
        }

        auto mqsim_request = std::make_unique<SSD_Components::User_Request>();
        const auto page_bytes = impl_->profile.page_bytes;
        const auto start = sized ? request.logical_address / page_bytes * page_bytes
                                 : request.logical_address;
        const auto length = sized ? page_bytes : request.bytes;
        mqsim_request->Start_LBA = start / kSectorBytes;
        mqsim_request->Size_in_byte = length;
        mqsim_request->SizeInSectors = length / kSectorBytes;
        mqsim_request->Type = request.operation ==
                                      static_cast<std::uint32_t>(
                                          RequestOperation::Write)
                                  ? SSD_Components::UserRequestType::WRITE
                                  : SSD_Components::UserRequestType::READ;
        mqsim_request->Stream_id = 0;
        mqsim_request->Priority_class = IO_Flow_Priority_Class::URGENT;
        mqsim_request->IO_command_info = nullptr;
        mqsim_request->Data = nullptr;
        // Patched MQSim carries this immutable identity into native transaction
        // and command observations. It is not used by scheduling or completion.
        mqsim_request->HBF_External_Request_ID = request.request_id;

        auto submission = new Impl::Submission{
            .descriptor = request,
            .mqsim_request = mqsim_request.release(),
        };
        impl_->staged.push_back(submission);
        impl_->has_submitted = true;
        ++impl_->pending_requests;
    }

    std::optional<HbfCompletion> MqsimOnlineEngine::run_next_completion()
    {
        // Ignored clock markers stay in MQSim's event tree. Once a caller has
        // opted into external-clock control, an empty legacy poll must not
        // advance through those cancelled horizons. Legacy-only use is intact.
        if (impl_->clock_injector && impl_->pending_requests == 0)
            return std::nullopt;
        impl_->flush_staged();
        while (impl_->completions.empty() && Simulator->Run_next_event())
        {
        }
        if (impl_->completions.empty())
        {
            return std::nullopt;
        }

        auto completion = impl_->completions.front();
        impl_->completions.pop_front();
        --impl_->pending_requests;
        return completion;
    }

    std::optional<HbfCompletion> MqsimOnlineEngine::run_next_completion_until(
        std::uint64_t deadline_ns)
    {
        if (deadline_ns < current_time_ns())
            throw std::invalid_argument("MQSim horizon precedes current simulation time");
        impl_->flush_staged();
        impl_->ensure_clock();
        impl_->horizon_reached = false;
        impl_->ready_marker_reached = false;
        auto* horizon = Simulator->Register_sim_event(
            deadline_ns, impl_->clock_injector.get(), nullptr, 1);
        MQSimEngine::Sim_Event* ready_marker = nullptr;
        const auto cancel_markers = [&]
        {
            if (!impl_->horizon_reached) Simulator->Ignore_sim_event(horizon);
            if (ready_marker != nullptr && !impl_->ready_marker_reached)
                Simulator->Ignore_sim_event(ready_marker);
        };
        try
        {
            while (true)
            {
                if (!impl_->completions.empty() &&
                    impl_->completions.front().modeled_completion_ns <= current_time_ns())
                {
                    auto completion = impl_->completions.front();
                    impl_->completions.pop_front();
                    --impl_->pending_requests;
                    cancel_markers();
                    return completion;
                }
                if (impl_->horizon_reached)
                {
                    cancel_markers();
                    return std::nullopt;
                }
                if (ready_marker == nullptr && !impl_->completions.empty() &&
                    impl_->completions.front().modeled_completion_ns < deadline_ns)
                {
                    ready_marker = Simulator->Register_sim_event(
                        impl_->completions.front().modeled_completion_ns,
                        impl_->clock_injector.get(), nullptr, 2);
                }
                if (!Simulator->Run_next_event())
                    throw std::runtime_error("MQSim stopped before external clock horizon");
            }
        }
        catch (...)
        {
            cancel_markers();
            throw;
        }
    }

    void MqsimOnlineEngine::advance_to(std::uint64_t deadline_ns)
    {
        if (deadline_ns < current_time_ns())
            throw std::invalid_argument("MQSim horizon precedes current simulation time");
        impl_->flush_staged();
        impl_->ensure_clock();
        impl_->horizon_reached = false;
        Simulator->Register_sim_event(deadline_ns, impl_->clock_injector.get(), nullptr, 1);
        while (!impl_->horizon_reached)
            if (!Simulator->Run_next_event())
                throw std::runtime_error("MQSim stopped before external clock horizon");
    }

    std::optional<HbfCompletion> MqsimOnlineEngine::take_ready()
    {
        if (impl_->completions.empty() ||
            impl_->completions.front().modeled_completion_ns > current_time_ns())
            return std::nullopt;
        auto completion = impl_->completions.front();
        impl_->completions.pop_front();
        --impl_->pending_requests;
        return completion;
    }

    std::size_t MqsimOnlineEngine::pending() const noexcept
    {
        return impl_->pending_requests;
    }

    std::uint64_t MqsimOnlineEngine::page_buffer_hits() const noexcept
    {
        return impl_->buffer_hits;
    }

    std::uint64_t MqsimOnlineEngine::current_time_ns() const noexcept
    {
        return Simulator->Has_started()
                   ? static_cast<std::uint64_t>(Simulator->Time())
                   : 0;
    }

    std::optional<std::uint64_t> MqsimOnlineEngine::next_event_ns()
    {
        // These are the same preparatory steps used by bounded execution.
        // They may register events, but do not execute or advance any event.
        impl_->flush_staged();
        Simulator->Initialize_objects_once();
        sim_time_type key{};
        std::optional<std::uint64_t> next;
        if (Simulator->Peek_next_event_time(key))
            next=static_cast<std::uint64_t>(key);
        if (!impl_->completions.empty()) {
            const auto ready=impl_->completions.front().modeled_completion_ns;
            if (!next || ready<*next) next=ready;
        }
        if (!next && impl_->pending_requests)
            throw std::logic_error("pending MQSim request has no future event");
        return next;
    }

    ucie::HbfReadBank MqsimOnlineEngine::inspect_read_bank(
        std::uint64_t media_page_address) const
    {
        if (!impl_->hbf_layout)
            throw std::logic_error("HBF bank inspection requires HBF layout");
        if (media_page_address % impl_->profile.page_bytes != 0 ||
            media_page_address >= impl_->profile.capacity_bytes)
            throw std::out_of_range("HBF bank inspection requires an in-range aligned page");
        const auto lpa = media_page_address / impl_->profile.page_bytes;
        auto* ftl = dynamic_cast<SSD_Components::FTL*>(impl_->device->Firmware);
        if (!ftl || !ftl->Address_Mapping_Unit ||
            !ftl->Address_Mapping_Unit->Is_ideal_mapping_table() ||
            lpa >= ftl->Address_Mapping_Unit->Get_logical_pages_count(0))
            throw std::logic_error("HBF bank inspection requires in-range ideal page mapping");

        auto predicted = ucie::hbf_cold_read_bank(lpa, *impl_->hbf_layout);
        PPA_type ppa = NO_PPA;
        page_status_type page_state = 0;
        ftl->Address_Mapping_Unit->Get_data_mapping_info_for_gc(
            0, lpa, ppa, page_state);
        (void)page_state;
        if (ppa == NO_PPA) return predicted;

        const auto address = ftl->Address_Mapping_Unit->Convert_ppa_to_address(ppa);
        if (address.ChannelID != predicted.native_channel ||
            address.ChipID != predicted.native_chip ||
            address.DieID != predicted.native_die ||
            address.PlaneID != predicted.native_plane)
            throw std::logic_error("mapped MQSim bank differs from HBF CWDP placement");
        predicted.mapped = true;
        return predicted;
    }

    void MqsimOnlineEngine::expect_native_read(
        std::uint64_t request_id, std::uint64_t media_page_address,
        const ucie::HbfReadBank& expected)
    {
        if (!impl_->hbf_layout || request_id==0 ||
            impl_->native_expected.contains(request_id) ||
            media_page_address%impl_->profile.page_bytes ||
            media_page_address>=impl_->profile.capacity_bytes)
            throw std::invalid_argument("invalid or duplicate native read expectation");
        if (!impl_->native_sink_installed) {
            SSD_Components::NVM_PHY_ONFI_NVDDR2::Set_hbf_command_observation_sink(
                [state=impl_.get()](const SSD_Components::HBF_Command_Observation& o) {
                    std::map<std::uint64_t,bool> seen;
                    for (const auto& tr:o.transactions) {
                        const auto it=state->native_expected.find(tr.external_request_id);
                        if (it==state->native_expected.end()) continue;
                        auto& proof=it->second.proof;
                        const auto& bank=it->second.bank;
                        if (o.command_code!=CMD_READ ||
                            tr.channel!=bank.native_channel ||
                            tr.chip!=bank.native_chip ||
                            tr.die!=bank.native_die ||
                            tr.plane!=bank.native_plane)
                            proof.bank_match=false;
                        if (!tr.logical_page_known ||
                            tr.logical_page!=proof.expected_logical_page)
                            proof.logical_page_match=false;
                        if (proof.phase_events[0]==0)
                            proof.observed_logical_page=tr.logical_page;
                        if (o.phase==SSD_Components::HBF_Command_Observation_Phase::COMMAND_ISSUED &&
                            it->second.transaction_ids.insert(tr.transaction_id).second)
                            proof.observed_media_bytes+=tr.bytes;
                        seen.emplace(tr.external_request_id,true);
                    }
                    for (const auto& [id,unused]:seen) {
                        (void)unused;
                        auto& proof=state->native_expected.at(id).proof;
                        const auto phase=static_cast<std::size_t>(o.phase);
                        if (phase>=proof.phase_events.size()) {
                            proof.bank_match=false;
                            continue;
                        }
                        ++proof.phase_events[phase];
                        if (phase==0) {
                            if (proof.issued_commands==0) proof.first_issued_ns=o.time;
                            ++proof.issued_commands;
                            proof.last_issued_ns=o.time;
                        } else if (phase==1) {
                            if (proof.phase_events[phase]==1)
                                proof.first_media_begin_ns=o.time;
                        } else if (phase==2) {
                            proof.last_media_end_ns=o.time;
                        }
                    }
                });
            impl_->native_sink_installed=true;
        }
        impl_->native_expected.emplace(request_id,Impl::NativeExpected{
            expected,NativeReadProof{.request_id=request_id,
                .expected_logical_page=media_page_address/impl_->profile.page_bytes,
                .logical_page_match=true,.bank_match=true}});
    }

    NativeReadProof MqsimOnlineEngine::finish_native_read(std::uint64_t request_id)
    {
        const auto it=impl_->native_expected.find(request_id);
        if (it==impl_->native_expected.end())
            throw std::invalid_argument("unknown native read expectation");
        auto result=it->second.proof;
        result.observer_failed=
            SSD_Components::NVM_PHY_ONFI_NVDDR2::Hbf_command_observation_failed();
        impl_->native_expected.erase(it);
        return result;
    }

    void MqsimOnlineEngine::enable_observations()
    {
        if (impl_->has_submitted)
        {
            throw std::logic_error("enable MQSim observations before submission");
        }
        impl_->observations_enabled = true;
    }

    std::vector<MqsimObservation> MqsimOnlineEngine::take_observations()
    {
        std::vector<MqsimObservation> result;
        result.swap(impl_->observations);
        return result;
    }

    std::vector<HbfCompletion> run_mqsim_trace(
        const Profile &profile, const std::filesystem::path &trace_path)
    {
        std::ifstream trace(trace_path);
        if (!trace)
        {
            throw std::runtime_error("failed to open MQSim trace: " +
                                     trace_path.string());
        }

        MqsimOnlineEngine engine(profile);
        std::string line;
        std::uint64_t request_id = 1;
        std::uint64_t previous_arrival = 0;
        std::size_t line_number = 0;
        while (std::getline(trace, line))
        {
            ++line_number;
            if (line.empty())
            {
                continue;
            }

            std::uint64_t arrival_ns = 0;
            std::uint64_t device = 0;
            std::uint64_t start_sector = 0;
            std::uint64_t sector_count = 0;
            std::uint32_t operation = 0;
            std::string trailing;
            std::istringstream fields(line);
            if (!(fields >> arrival_ns >> device >> start_sector >> sector_count >>
                  operation) ||
                (fields >> trailing))
            {
                throw std::invalid_argument("invalid MQSim trace line " +
                                            std::to_string(line_number));
            }
            if (device != 0)
            {
                throw std::invalid_argument(
                    "MQSim HBF trace device must be zero at line " +
                    std::to_string(line_number));
            }
            if (request_id > 1 && arrival_ns < previous_arrival)
            {
                throw std::invalid_argument(
                    "MQSim trace arrivals must be monotonic");
            }
            if (start_sector >
                    std::numeric_limits<std::uint64_t>::max() / kSectorBytes ||
                sector_count >
                    std::numeric_limits<std::uint32_t>::max() / kSectorBytes)
            {
                throw std::overflow_error(
                    "MQSim trace address or size overflows");
            }
            if (operation > 1)
            {
                throw std::invalid_argument(
                    "MQSim trace operation must be 0 or 1 at line " +
                    std::to_string(line_number));
            }

            engine.submit(HbfRequest{
                .request_id = request_id,
                .sequence = request_id,
                .arrival_ns = arrival_ns,
                .logical_address = start_sector * kSectorBytes,
                .deadline_ns = 0,
                .bytes = static_cast<std::uint32_t>(sector_count * kSectorBytes),
                .range_id = 1,
                .stream_id = 0,
                .operation = operation == 0
                                 ? static_cast<std::uint32_t>(
                                       RequestOperation::Write)
                                 : static_cast<std::uint32_t>(
                                       RequestOperation::Read),
                .page_generation = 1,
                .flags = 0,
            });
            previous_arrival = arrival_ns;
            ++request_id;
        }

        std::vector<HbfCompletion> completions;
        completions.reserve(request_id - 1);
        while (engine.pending() != 0)
        {
            auto completion = engine.run_next_completion();
            if (!completion.has_value())
            {
                throw std::runtime_error(
                    "MQSim trace ended with pending requests");
            }
            completions.push_back(*completion);
        }
        return completions;
    }

} // namespace hbfsim
