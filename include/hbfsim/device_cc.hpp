#pragma once

// The device a rewritten module will run on, for decisions the PTX pass makes
// per device rather than per module .target (host only, no CUDA link: the
// driver is reached through dlopen).

#include <dlfcn.h>

#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace hbfsim::fast_impl {

// Whether cp.async may carry the L2 hint, from the device the module will run
// on (compute capability major * 10 + minor, 0 unknown), never from the
// module's .target: a module built for an older target is JIT-compiled for
// the card in the machine. Empty: hint copies; else the manifest note.
//   sm_12x  cp.async with .L2::cache_hint is an illegal instruction (measured
//           on an RTX PRO 6000 Blackwell, sm_120a)
//   0       the device is not known (no driver, no visible device)
inline const char* copy_hint_note(int device_cc)
{
    if (device_cc <= 0) return "not_emitted_device_unknown";
    if (device_cc / 10 == 12) return "not_emitted_sm_12x_cache_hint_fault";
    return "";
}

// "major.minor" -> major * 10 + minor; anything else 0.
inline int parse_device_cc(std::string_view text)
{
    const auto dot = text.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 2 != text.size()) return 0;
    int major = 0;
    for (char c : text.substr(0, dot)) {
        if (c < '0' || c > '9') return 0;
        major = major * 10 + (c - '0');
    }
    const char minor = text[dot + 1];
    if (minor < '0' || minor > '9' || major == 0) return 0;
    return major * 10 + (minor - '0');
}

// The device that decides for several visible devices: an sm_12x one if any
// (the transformed module may be loaded on any of them), else the oldest.
inline int copy_hint_device(const std::vector<int>& devices)
{
    int chosen = 0;
    for (int cc : devices) {
        if (cc / 10 == 12) return cc;
        if (cc > 0 && (chosen == 0 || cc < chosen)) chosen = cc;
    }
    return chosen;
}

// HBFSIM_DEVICE_CC ("major.minor") if set; else the visible devices the CUDA
// driver reports (libcuda.so.1 through dlopen, so the pass does not link the
// driver); 0 when there is no driver or no device.
inline int device_cc_from_environment()
{
    const char* forced = std::getenv("HBFSIM_DEVICE_CC");
    if (forced != nullptr && *forced != '\0') return parse_device_cc(forced);
    void* cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (cuda == nullptr) cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (cuda == nullptr) return 0;
    using Init = int (*)(unsigned);
    using Count = int (*)(int*);
    using Get = int (*)(int*, int);
    using Attribute = int (*)(int*, int, int);
    const auto init = reinterpret_cast<Init>(dlsym(cuda, "cuInit"));
    const auto count = reinterpret_cast<Count>(dlsym(cuda, "cuDeviceGetCount"));
    const auto get = reinterpret_cast<Get>(dlsym(cuda, "cuDeviceGet"));
    const auto attribute = reinterpret_cast<Attribute>(dlsym(cuda, "cuDeviceGetAttribute"));
    std::vector<int> devices;
    int n = 0;
    if (init != nullptr && count != nullptr && get != nullptr && attribute != nullptr &&
        init(0) == 0 && count(&n) == 0) {
        constexpr int kMajor = 75;  // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
        constexpr int kMinor = 76;  // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
        for (int i = 0; i < n; ++i) {
            int device = 0, major = 0, minor = 0;
            if (get(&device, i) == 0 && attribute(&major, kMajor, device) == 0 &&
                attribute(&minor, kMinor, device) == 0) {
                devices.push_back(major * 10 + minor);
            }
        }
    }
    dlclose(cuda);
    return copy_hint_device(devices);
}

// Whether a driver of this version text (/proc/driver/nvidia/version) compiles
// PTX ISA 9.0, which has .pragma "frequency": 580 (CUDA 13) or later.
inline bool compiles_block_frequency(const std::string& version)
{
    for (std::size_t at = 0; at < version.size(); ++at) {
        if (version[at] < '0' || version[at] > '9') continue;
        std::size_t end = at;
        while (end < version.size() && version[end] >= '0' && version[end] <= '9') ++end;
        if (end - at == 3 && end < version.size() && version[end] == '.') return version.compare(at, 3, "580") >= 0;
        at = end;
    }
    return false;
}

// HBFSIM_FAST_BLOCK_FREQUENCY=0 or 1 decides, else the driver's version. It is
// read from the kernel: bpftime loads the pass in a linker namespace of its own,
// where libcuda would be loaded a second time and crash.
inline bool block_frequency_from_environment()
{
    const char* forced = std::getenv("HBFSIM_FAST_BLOCK_FREQUENCY");
    if (forced != nullptr && *forced != '\0') return *forced == '1';
    std::ifstream file("/proc/driver/nvidia/version");
    std::string line;
    return std::getline(file, line) && compiles_block_frequency(line);
}

// An ordinary load is waited for at the first use of its own value
// (TransformRequest::fast_wait_each_load). HBFSIM_FAST_LOAD_WAIT=together: the
// first use of any pending load waits for all of them, and so does a branch.
inline bool each_load_from_environment()
{
    const char* value = std::getenv("HBFSIM_FAST_LOAD_WAIT");
    return value == nullptr || std::string_view{value} != "together";
}

// HBFSIM_FAST_COPY_CLAIMS=exposed: TransformRequest::fast_wait_exposed_copies.
inline bool exposed_copies_from_environment()
{
    const char* value = std::getenv("HBFSIM_FAST_COPY_CLAIMS");
    return value != nullptr && std::string_view{value} == "exposed";
}

}  // namespace hbfsim::fast_impl
