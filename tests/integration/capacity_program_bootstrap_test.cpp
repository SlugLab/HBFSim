#include "../../src/cuda_runtime/context.hpp"
#include "../../src/host_service/capacity_program_obligations.hpp"
#include <hbfsim/api.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define CHECK(x) do {if(!(x)){std::fprintf(stderr,"bootstrap CHECK %d: %s\n",__LINE__,#x);std::exit(1);}}while(false)

int main(int argc,char** argv)
{
    CHECK(argc==2);
    const auto directory=std::filesystem::temp_directory_path()/
        ("hbfsim-program-bootstrap-"+std::to_string(::getpid()));
    CHECK(std::filesystem::create_directory(directory));
    const auto profile=directory/"profile.json";
    std::ofstream(profile)<<R"({
      "name":"cpu-program-bootstrap","capacity_bytes":1048576,"page_bytes":4096,
      "read_latency_ns":10000,"program_latency_ns":100000,
      "channels":1,"dies_per_channel":1,"planes_per_die":1,"pages_per_block":8,
      "channel_width_bits":8,"channel_transfer_rate_mtps":800,"queue_depth":1,
      "aggregate_bandwidth_bytes_per_s":1000000000,"hbm_cache_bytes":4096,
      "reference_sample_rate":0.01,"reference_warmup_requests":1024,
      "time_scale":1,"timing_tolerance_ns":10000
    })";
    const auto profile_text=profile.string(),report=directory.string();
    const hbfsim_options options{profile_text.c_str(),report.c_str(),
        HBFSIM_MODEL_REFERENCE,8,1000000000};
    const auto original=hbfsim::runtime::capacity_program_context_count_for_test();
    CHECK(::setenv("HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS","1",1)==0);
    hbfsim_context* context=nullptr;
    CHECK(hbfsim::runtime::create_cpu_test_context(&options,argv[1],&context)==HBFSIM_OK);
    CHECK(context);
    const auto fd=hbfsim::runtime::capacity_program_fd_for_test(context);
    CHECK(fd>=0 && (::fcntl(fd,F_GETFD)&FD_CLOEXEC));
    struct stat info{};CHECK(::fstat(fd,&info)==0);
    auto* memory=::mmap(nullptr,info.st_size,PROT_READ,MAP_SHARED,fd,0);
    CHECK(memory!=MAP_FAILED);
    hbfsim::host_service::CapacityProgramObligationTable table(memory,info.st_size);
    CHECK(table.valid() && table.header()->peer_ready.load());
    CHECK(table.header()->peer_session.load()==table.header()->session);
    CHECK(table.header()->peer_version.load()==table.version);
    CHECK(::munmap(memory,info.st_size)==0);
    hbfsim_context_destroy(context);
    CHECK(::fcntl(fd,F_GETFD)<0 && errno==EBADF);
    CHECK(hbfsim::runtime::capacity_program_context_count_for_test()==original);
    context=nullptr;
    // A process accepting exec but providing no sidecar readiness is refused.
    CHECK(hbfsim::runtime::create_cpu_test_context(&options,"/bin/true",&context)!=HBFSIM_OK);
    CHECK(!context);
    CHECK(hbfsim::runtime::capacity_program_context_count_for_test()==original);
    CHECK(::setenv("HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS","invalid",1)==0);
    CHECK(hbfsim::runtime::create_cpu_test_context(&options,argv[1],&context)==HBFSIM_INVALID_ARGUMENT);
    CHECK(!context);
    CHECK(hbfsim::runtime::capacity_program_context_count_for_test()==original);
    CHECK(::unsetenv("HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS")==0);
    std::filesystem::remove_all(directory); // this test's synthetic files only
    std::puts("private Program sidecar CPU bootstrap passed");
}
