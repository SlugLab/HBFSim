// Exercise the actual CUDA driver, interposed encoder, launch gate and plugin PTX.
#include "settle_live_fixture.hpp"
#include <hbfsim/launch_gate_abi.hpp>
#include <array>
#include <iostream>
#include <string_view>

extern "C" const void* hbfsim_launch_gate_get_api(std::uint32_t) noexcept;
extern "C" std::uint64_t hbfsim_begin_module_load_from_ptx(const char*,std::size_t) noexcept;
extern "C" void hbfsim_end_module_load(std::uint64_t) noexcept;
using namespace settle_live;
using u64 = std::uint64_t;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)
#define CUDA(expr) ck((expr), #expr)

struct Output {
    u64 issue, issued, work_done, consumed;
    unsigned checksum, first, tile[2048];
};

int main(int argc, char** argv) try {
    const bool near = argc == 5 && std::string_view(argv[4]) == "--short-delay";
    CHECK(argc == 4 || near);
    const auto pairs = std::stoi(argv[3]);
    const auto init = cuInit(0);
    if (init == CUDA_ERROR_NO_DEVICE) return 77;
    ck(init, "cuInit");
    int major=0;
    CUDA(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,0));
    if (major != 12) return 77;
    CUcontext ctx;
    CUDA(cuDevicePrimaryCtxRetain(&ctx, 0));
    CUDA(cuCtxSetCurrent(ctx));
    CUdeviceptr allocation, descriptor, out, control, stats{};
    CUDA(cuMemAlloc(&allocation, 16384));
    const auto data = allocation+8192;
    CUDA(cuMemAlloc(&descriptor, 128));
    CUDA(cuMemAlloc(&out, sizeof(Output)));
    CUDA(cuMemAlloc(&control, control_bytes()));
    unsigned pattern[4096];
    for (unsigned i=0; i<4096; ++i) pattern[i] = i * 2654435761u + 12345u;
    CUDA(cuMemcpyHtoD(allocation, pattern, sizeof(pattern)));
    const auto* api = static_cast<const hbfsim::LaunchGateApiV3*>(hbfsim_launch_gate_get_api(3));
    const auto owner = reinterpret_cast<std::uintptr_t>(&ctx);
    u64 generation = 0;
    std::vector<std::byte> bytes(control_bytes());
    auto* h = reinterpret_cast<SharedControlHeader*>(bytes.data());
    h->magic = hbfsim::device::kControlMagic;
    h->abi_version = hbfsim::device::kControlAbiVersion;
    h->header_bytes = sizeof(*h);
    h->region_bytes = bytes.size();
    h->ring_capacity = h->page_capacity = kRing;
    h->range_capacity = hbfsim::device::kRangeCapacity;
    h->range_count = 1;
    h->range_offset = sizeof(*h);
    h->request_offset = h->range_offset + sizeof(SharedRangeRecord)*h->range_capacity;
    h->completion_offset = h->request_offset + sizeof(SharedRequestSlot)*kRing;
    h->page_offset = h->completion_offset + sizeof(SharedCompletionSlot)*kRing;
    h->heartbeat_ns = 1;
    h->request_timeout_ns = h->heartbeat_timeout_ns = 1000000000;
    h->time_scale = h->timing_model = 1;
    h->aggregate_bandwidth_bytes_per_s = 48000000000ULL;
    auto& r = *reinterpret_cast<SharedRangeRecord*>(bytes.data()+h->range_offset);
    r.base = data;
    r.length = 8192;
    r.range_id = r.mode = r.permissions = 1;
    r.page_bytes = kPage;
    auto publish = +[](void*) noexcept { return 0; };
    std::cout << "bytes,x,work,pair,latency_us,zero,issue,issued,work_done,consumed,first,checksum,base,hbm,hbf,oob,first_hbf,end_hbf,generation,target,polls\n";
    for (bool live : {false,true}) {
        if (live) {
            CHECK(api && api->activate(owner,control,reinterpret_cast<std::uintptr_t>(ctx),0,&generation)==0);
            h->control_generation = generation;
            CHECK(!api->register_range_with_policy(owner,generation,data,data+8192,
                hbfsim::LaunchGateRangePolicy::TimingBacked,publish,nullptr));
        }
        CUmodule mod;
        CUfunction fn;
        const auto ptx=read_file(argv[1+live]);
        const auto transaction = live ? hbfsim_begin_module_load_from_ptx(ptx.data(),ptx.size()) : 0;
        CHECK(!live || transaction);
        CUDA(cuModuleLoadDataEx(&mod,ptx.c_str(),0,nullptr,nullptr));
        if (live) hbfsim_end_module_load(transaction);
        CUDA(cuModuleGetFunction(&fn,mod,"tma_tiled_live"));
        if (live) {
            std::size_t n = 0;
            CUDA(cuModuleGetGlobal(&stats,&n,mod,"__hbfsim_tma_stats"));
            CHECK(n==9*sizeof(u64));
        }
        for (unsigned length : {256u,8192u}) {
            alignas(128) CUtensorMap map{};
            cuuint64_t dims[]{64,length/256}, stride[]{256};
            cuuint32_t box[]{64,length/256}, element[]{1,1};
            CUDA(cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT32,2,
                reinterpret_cast<void*>(data),dims,stride,box,element,
                CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
            CUDA(cuMemcpyHtoD(descriptor,&map,sizeof(map)));
            CUdeviceptr base = data;
            auto run = [&](int x, unsigned work, int pair, unsigned us, bool zero=false) {
                void* args[] = {&descriptor,&out,&x,&work,&length};
                u64 s[9]{};
                if (live) {
                    h->reserved0 = zero ? hbfsim::control_flags::kZeroInjectedWait : 0;
                    h->read_latency_ns = h->program_latency_ns = us*1000;
                    CUDA(cuMemcpyHtoD(control,bytes.data(),bytes.size()));
                    CUDA(cuMemsetD8(stats,0,sizeof(s)));
                }
                CUDA(cuMemsetD8(out,0xff,sizeof(Output)));
                CUDA(cuLaunchKernel(fn,1,1,1,1,1,1,0,nullptr,args,nullptr));
                CUDA(cuCtxSynchronize());
                Output o{};
                CUDA(cuMemcpyDtoH(&o,out,sizeof(o)));
                if (live) CUDA(cuMemcpyDtoH(s,stats,sizeof(s)));
                std::cout << length<<','<<x<<','<<work<<','<<pair<<','<<us<<','<<zero<<','
                    <<o.issue<<','<<o.issued<<','<<o.work_done<<','<<o.consumed<<','
                    <<o.first<<','<<o.checksum<<','<<base;
                for (unsigned i=1;i<9;++i) std::cout << ',' << s[i];
                std::cout << std::endl;
                unsigned checksum=7, valid=0, hbf=0;
                CUdeviceptr begin=0, end=0;
                for (unsigned i=0;i<work;++i) checksum=checksum*1664525u+1013904223u;
                CHECK(o.checksum==checksum && o.first==o.tile[0]);
                for (int i=0;i<int(length/4);++i) {
                    const bool inside = i%64+x>=0 && i%64+x<64;
                    const auto address = base + (i+x)*4;
                    CHECK(o.tile[i]==(inside?pattern[(address-allocation)/4]:0u));
                    valid += inside*4;
                    if (inside && address >= data) {
                        if (!hbf) begin=address;
                        hbf+=4;
                        end=address+4;
                    }
                }
                if (live) {
                    CHECK(s[0]==1 && s[1]==valid-hbf && s[2]==hbf && s[3]==length-valid);
                    CHECK(s[6]!=0 && s[8]==1);
                    CHECK(s[4]==begin && s[5]==end);
                    if (hbf) {
                        CHECK(zero || (s[7]>=o.issue+us*1000 && o.consumed>=s[7]));
                    }
                }
            };
            for (int x : {0,32,-32,64}) run(x,0,-1,live?200:0);
            for (const auto offset : {length/2,8192u,0u}) {
                base = data - offset;
                CUDA(cuTensorMapReplaceAddress(&map,reinterpret_cast<void*>(base)));
                CUDA(cuMemcpyHtoD(descriptor,&map,sizeof(map)));
                run(0,0,-3,live?200:0);
            }
            if (near) {
                // Alternate the order of Zero and the three timed transfers.
                // The same tile and independent work also run without probes.
                for (unsigned work : {0u,length==256?3335u:3352u,length==256?9769u:9787u}) {
                    run(0, work, -2, live ? 20 : 0, live);
                    for (int pair = 0; pair < pairs; ++pair) {
                        if (!live) {
                            run(0, work, pair, 0);
                            continue;
                        }
                        constexpr unsigned delay[] = {20, 10, 20, 50};
                        for (int j = 0; j < 4; ++j) {
                            const int arm = (pair + j) % 4;
                            run(0, work, pair, delay[arm], arm == 0);
                        }
                    }
                }
                continue;
            }
            if (!live) continue;
            for (unsigned work : {0u,length==256?3335u:3352u,length==256?9769u:9787u}) {
                run(0,work,-2,1000,true);
                for (int pair=0;pair<pairs;++pair)
                    for (int order : {0,1}) run(0,work,pair,(order^(pair%2))?1000:200);
            }
        }
        CUDA(cuModuleUnload(mod));
    }
    std::uintptr_t token{};
    CHECK(!api->unregister_range(owner,generation,data,data+8192,publish,nullptr));
    CHECK(!api->begin_retire(owner,generation,&token));
    CHECK(!api->invalidate_retire(token) && !api->finish_retire(token));
    for (auto p : {control,out,descriptor,allocation}) CUDA(cuMemFree(p));
    CUDA(cuDevicePrimaryCtxRelease(0));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
