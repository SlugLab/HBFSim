#include "../../src/host_service/capacity_program_obligations.hpp"
#include "../../src/host_service/capacity_page_service.hpp"
#include "../../src/host_service/capacity_worker.hpp"
#include "../../src/host_service/request_dispatcher.hpp"
#include <hbfsim/api.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <stdexcept>
#include <thread>
#include <vector>

#define CHECK(x) do { if(!(x)) { std::fprintf(stderr,"obligation CHECK line %d: %s\n",__LINE__,#x);std::exit(1); } } while(false)
using namespace hbfsim;
using namespace hbfsim::host_service;
using Clock=std::chrono::steady_clock;

struct Region {
    void* data{};std::size_t bytes;
    explicit Region(std::size_t size):bytes(size) {
        CHECK(::posix_memalign(&data,64,size)==0);
    }
    ~Region(){std::free(data);}
};
std::uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now().time_since_epoch()).count();
}
void table_lifetime()
{
    Region memory(CapacityProgramObligationTable::region_bytes(1));
    CapacityProgramObligationTable table(memory.data,memory.bytes);
    CHECK(table.initialize(1,77));
    HbfRequest request{};request.request_id=1;request.page_generation=9;
    CHECK(table.publish_origin(request));
    auto origin=table.copy_origin(0,1);CHECK(origin);
    auto key=table.reserve(*origin,1,0,4096);CHECK(key);
    // Reuse the attachment before backing success. Reserved record is authority.
    request.sequence=1;request.request_id=2;request.page_generation=10;
    CHECK(table.publish_origin(request));
    CHECK(!table.copy_origin(0,1));
    CHECK(table.commit(*key));
    CHECK(table.claim(*key));CHECK(!table.claim(*key));
    CHECK(table.mark_submitted(*key,100));
    CHECK(!table.acknowledge_ready(*key,101,10,10));
    CHECK(table.acknowledge_ready(*key,100,10,10));
    CHECK(!table.reclaim(*key)); // producer still constructing its result
    table.producer_done(*key);
    CHECK(!table.reclaim(*key)); // dispatcher has not detached its references
    table.detach_dispatcher(*key);CHECK(table.reclaim(*key));
    auto second=table.reserve({77,1,2,10},1,0,4096);CHECK(second);
    CHECK(second->sequence!=key->sequence);
    CHECK(!table.acknowledge_ready(*key,100,10,10));
    CHECK(!table.reserve({77,2,3,11},1,0,4096)); // full before side effect
    CHECK(table.commit(*second));table.producer_done(*second);
    CHECK(table.claim(*second));CHECK(table.mark_submitted(*second,101));
    table.mark_unknown(*second,ProgramFailure::SubmitAmbiguous);
    CHECK(!table.claim(*second));CHECK(!table.reclaim(*second));
    CHECK(table.unresolved());
}

void real_consumer(int fault, int backend_failure=0)
{
    Region control_memory(control_region_bytes(8));
    ControlView control(control_memory.data,control_memory.bytes);
    CHECK(control.initialize(8));
    control.header()->request_timeout_ns=500000000;
    control.ranges()[0]={.base=0x100000,.length=8*4096,
        .file_offset=0,.range_id=1,.mode=HBFSIM_RANGE_MODE_CAPACITY,
        .page_bytes=4096};
    atomic_store(control.header()->range_count,1,std::memory_order_release);
    Region program_memory(CapacityProgramObligationTable::region_bytes(control.header()->page_capacity));
    CapacityProgramObligationTable table(program_memory.data,program_memory.bytes);
    CHECK(table.initialize(control.header()->page_capacity,77));
    runtime::HbmCache cache({0x1000});
    std::vector<std::byte> frame(4096),persisted(4096);
    bool inject=false;std::size_t writes=0,programs=0,reads=0;
    std::mutex barrier_mutex;
    std::condition_variable barrier;
    bool release_fill=false;
    CapacityPageService service({
        .read_page=[&](std::uint64_t page,std::size_t bytes) {
            if(inject && page==1 && fault==0) {
                inject=false;return RoutedPage{.status=RequestStatus::IoError};
            }
            if(inject && page==1 && fault==3) {
                std::unique_lock lock(barrier_mutex);
                barrier.wait(lock,[&]{return release_fill;});
                inject=false;
            }
            return RoutedPage{.status=RequestStatus::Ready,.range_id=1,
                .bytes=std::vector<std::byte>(bytes)};
        },
        .write_page=[&](std::uint64_t page,std::size_t,std::span<const std::byte> data) {
            CHECK(page==0);++writes;
            std::ranges::copy(data,persisted.begin());return RequestStatus::Ready;
        },
        .flush=[] {return RequestStatus::Ready;}
    },cache,4096,{
        .host_to_frame=[&](std::uint64_t,std::span<const std::byte> data) {
            if(inject && (fault==1 || fault==2)) {
                inject=false;
                if(fault==2)throw std::runtime_error("injected H2D exception");
                return false;
            }
            std::ranges::copy(data,frame.begin());return true;
        },
        .frame_to_host=[&](std::uint64_t,std::span<std::byte> data) {
            if(inject && fault==4) {
                std::unique_lock lock(barrier_mutex);
                barrier.wait(lock,[&]{return release_fill;});
                inject=false;
            }
            std::ranges::copy(frame,data.begin());return true;
        }
    },true,&table);
    CapacityWorker worker(control,service);
    std::deque<HbfCompletion> completed;
    RequestDispatcher dispatcher(control,{
        .prepare=[&](const HbfRequest& request) {
            return prepare_host_dispatch(control,request,now_ns,
                []{std::this_thread::yield();},true,&table);
        },
        .submit=[&](const HbfRequest& request) {
            const bool program=request.operation==static_cast<std::uint32_t>(RequestOperation::Write);
            if(program) {
                ++programs;CHECK(request.logical_address==0);
                if(backend_failure==1)throw std::runtime_error("ambiguous submit");
            } else ++reads;
            completed.push_back({.request_id=request.request_id+(program && backend_failure==3?1:0),
                .modeled_completion_ns=20,.modeled_ns=20,
                .page_generation=request.page_generation,
                .status=static_cast<std::uint32_t>(program && backend_failure==2?
                    RequestStatus::IoError:RequestStatus::Ready)});
        },
        .run_next_completion=[&]() -> std::optional<HbfCompletion> {
            if(completed.empty())return {};
            auto value=completed.front();completed.pop_front();return value;
        }
    },&table);
    auto transact=[&](std::uint64_t id,std::uint64_t page,bool write) {
        HbfRequest request{.request_id=id,.logical_address=page*4096,
            .bytes=4096,.range_id=1,.operation=static_cast<std::uint32_t>(write?RequestOperation::Write:RequestOperation::Read),
            .page_generation=id};
        std::uint64_t ticket=0;CHECK(control.try_push_request(request,ticket));
        CHECK(dispatcher.poll_once());
        HbfCompletion result{};CHECK(control.try_consume_completion(ticket,result));
        CHECK(result.request_id==id && result.page_generation==id);
        return result;
    };
    CHECK(transact(1,0,true).status==static_cast<std::uint32_t>(RequestStatus::Ready));
    std::ranges::fill(frame,std::byte{0x6d});inject=true;
    auto failure=transact(2,1,false);
    CHECK(failure.status!=static_cast<std::uint32_t>(RequestStatus::Ready));
    if(fault==4) {
        CHECK(failure.status==static_cast<std::uint32_t>(RequestStatus::Timeout));
        CHECK(writes==0 && programs==0 && reads==1);
        {
            std::lock_guard lock(barrier_mutex);release_fill=true;
        }
        barrier.notify_one();
        const auto deadline=Clock::now()+std::chrono::seconds(1);
        while(table.unresolved() && Clock::now()<deadline) {
            dispatcher.poll_once();table.reclaim_acked();std::this_thread::yield();
        }
        CHECK(!table.unresolved() && !table.header()->fault.load());
        CHECK(programs==1 && writes==1 && reads==1);
        CHECK(persisted==std::vector<std::byte>(4096,std::byte{0x6d}));
        CHECK(worker.stop_until(deadline)==RequestStatus::Ready);
        return;
    }
    CHECK(failure.cache_frame_address==0 && writes==1 && programs==1 && reads==1);
    CHECK(persisted==std::vector<std::byte>(4096,std::byte{0x6d}));
    if(backend_failure) {
        CHECK(table.header()->fault.load());
        CHECK(table.unresolved());
        CHECK(!dispatcher.poll_once()); // unknown is never replayed
    } else {
        CHECK(failure.status==static_cast<std::uint32_t>(fault==3?RequestStatus::Timeout:
            fault==0?RequestStatus::IoError:RequestStatus::CopyError));
        CHECK(failure.modeled_ns==20);
        if(fault==3) {
            table.reclaim_acked();CHECK(table.unresolved());
            {
                std::lock_guard lock(barrier_mutex);release_fill=true;
            }
            barrier.notify_one();
            const auto deadline=Clock::now()+std::chrono::seconds(1);
            while(table.unresolved() && Clock::now()<deadline) {
                table.reclaim_acked();std::this_thread::yield();
            }
            CHECK(!table.unresolved());
            CHECK(worker.stop_until(deadline)==RequestStatus::Ready);
            return; // timeout closed admission; never reuse this context
        }
        table.reclaim_acked();CHECK(!table.unresolved());
        CHECK(transact(3,1,false).status==static_cast<std::uint32_t>(RequestStatus::Ready));
        CHECK(programs==1 && reads==2);
        CHECK(worker.flush_until([](std::uint32_t,std::uint64_t){return RequestStatus::Ready;},
            {},Clock::now()+std::chrono::seconds(1))==RequestStatus::Ready);
    }
    CHECK(worker.stop_until(Clock::now()+std::chrono::seconds(1))==RequestStatus::Ready);
}

void finite_blocked_flush()
{
    Region memory(control_region_bytes(8));
    ControlView control(memory.data,memory.bytes);CHECK(control.initialize(8));
    runtime::HbmCache cache({0x1000});
    std::mutex mutex;std::condition_variable released;
    bool release=false;std::atomic<bool> entered{false};
    CapacityPageService service({
        .read_page=[](std::uint64_t,std::size_t bytes){
            return RoutedPage{.status=RequestStatus::Ready,.range_id=1,
                .bytes=std::vector<std::byte>(bytes)};
        },
        .write_page=[](std::uint64_t,std::size_t,std::span<const std::byte>){
            return RequestStatus::Ready;
        },
        .flush=[&]{
            entered.store(true);
            std::unique_lock lock(mutex);
            released.wait(lock,[&]{return release;});
            return RequestStatus::Ready;
        }
    },cache,4096,{
        .host_to_frame=[](std::uint64_t,std::span<const std::byte>){return true;},
        .frame_to_host=[](std::uint64_t,std::span<std::byte>){return true;}
    });
    CapacityWorker worker(control,service);
    CHECK(worker.flush_until([](std::uint32_t,std::uint64_t){return RequestStatus::Ready;},
        {},Clock::now()+std::chrono::milliseconds(100))==RequestStatus::Timeout);
    CHECK(entered.load());
    CHECK(worker.stop_until(Clock::now()+std::chrono::milliseconds(20))==RequestStatus::Timeout);
    // Keep service, control and worker alive after timeout; no unsafe detach.
    {std::lock_guard lock(mutex);release=true;}
    released.notify_one();
    CHECK(worker.stop_until(Clock::now()+std::chrono::seconds(1))==RequestStatus::Ready);
}

int main()
{
    table_lifetime();
    real_consumer(0);real_consumer(1);real_consumer(2);
    real_consumer(3);
    real_consumer(4);
    real_consumer(0,1);real_consumer(0,2);real_consumer(0,3);
    finite_blocked_flush();
    std::puts("Program obligation fixed CPU consumers passed");
}
