#!/usr/bin/env python3
"""CPU regression: native-binding caches of the patched bpftime agent.

With HBFSIM_NATIVE_BINDING_MANIFEST_PATH set, the agent calls
nv_attach_impl::auto_bind_registered_function on every launch of a natively
registered kernel.  Without caches each call reads and hashes the whole shared
library that registered the kernel (container), plus the staged and raw PTX.

This test prepares the patched bpftime source from patches/bpftime (the same
PreparePatchedBpftime.cmake the build uses), compiles the actual
bind_ptx_variant and auto_bind_registered_function bodies from it against
synthetic registration tables (no CUDA, no GPU), and checks:

* switches on (HBFSIM_NATIVE_BINDING_DSO_DIGEST_CACHE_V1=1,
  HBFSIM_NATIVE_BINDING_PTX_INPUT_AUTH_CACHE_V1=1,
  HBFSIM_NATIVE_BINDING_CHUNKED_READ_V1=1): the second launch of the same kernel
  reads 0 bytes of the shared library and hashes it 0 times, does not hash the
  raw PTX again, and still publishes the binding to the gate;
* a changed shared library is read and hashed again (no stale digest);
* switches off: every launch reads and hashes the shared library (unchanged
  behaviour).
"""
import argparse
import pathlib
import shutil
import subprocess
import tempfile

SCAFFOLD = r'''
#include <json.hpp>
#include <openssl/sha.h>
#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>
#if __has_include("native_binding_ptx_input_cache.hpp")
#include "native_binding_ptx_input_cache.hpp"
#endif
namespace fmt_lib = spdlog::fmt_lib;
using CUfunction = void *;
struct registered_symbol_identity_record {
	std::pair<int, void *> handle_key;
	std::uint64_t generation = 0;
	std::string symbol, dso_path;
};
struct fatbin_record;
struct fatbin_handle_identity {
	fatbin_record *record = nullptr;
	std::uint64_t generation = 0;
};
static std::mutex fatbin_identity_mutex, cuda_symbol_map_mutex;
static std::map<std::pair<int, void *>, registered_symbol_identity_record>
	registered_symbol_identity;
static std::map<std::pair<int, void *>, fatbin_handle_identity>
	fatbin_handle_to_record;
static std::map<std::string, CUfunction> patched_kernel_by_ptx_variant;
static std::map<CUfunction, CUfunction> patched_kernel_by_original_function;
static std::map<CUfunction, std::string> kernel_name_by_cufunction;
static bool is_late_bootstrap_done() { return true; }
// launch_routes.hpp is tested by test_bpftime_launch_routes.py.
namespace launch_routes
{
static int epochs = 0;
static void start_new_epoch() { ++epochs; }
}
static int gate_calls = 0;
extern "C" int hbfsim_bind_original_cuda_function(CUfunction, CUfunction)
{
	++gate_calls;
	return 0;
}

// Byte and hash counters for the synthetic shared library and raw PTX.
static std::string container_path, container_payload, raw_payload;
static std::atomic<long long> container_bytes_read{0};
static std::atomic<int> container_hashes{0}, raw_hashes{0};
// Interposes read(2) for this process (libstdc++'s ifstream included) and
// counts the bytes read from the container file.
extern "C" ssize_t read(int fd, void *buffer, size_t count)
{
	const auto result = static_cast<ssize_t>(syscall(SYS_read, fd, buffer, count));
	if (result > 0 && !container_path.empty()) {
		char link[64], target[4097];
		std::snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
		const auto n = readlink(link, target, sizeof(target) - 1);
		if (n > 0 && container_path == std::string(target, static_cast<size_t>(n)))
			container_bytes_read += result;
	}
	return result;
}
/*ACTUAL_SHA*/
static std::string sha256(const void *data, size_t length)
{
	const std::string_view text(length ? static_cast<const char *>(data) : "", length);
	if (text == container_payload) ++container_hashes;
	if (text == raw_payload) ++raw_hashes;
	return actual_sha256(data, length);
}
/*ACTUAL_KEY*/
struct nv_attach_impl {
	int bind_ptx_variant(CUfunction, const char *, size_t, const char *);
	int auto_bind_registered_function(int, void *, CUfunction);
};
/*ACTUAL_FUNCTIONS*/

using json = nlohmann::json;
static void need(bool ok, const std::string &message)
{
	if (!ok) {
		std::cerr << "FAIL: " << message << "\n";
		std::exit(1);
	}
}
static void put(const std::filesystem::path &path, const std::string &bytes)
{
	std::ofstream out(path, std::ios::binary | std::ios::trunc);
	out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
	need(bool(out), "fixture write " + path.string());
}
static std::string digest(const std::string &bytes)
{
	return actual_sha256(bytes.data(), bytes.size());
}
static void switches(const char *value)
{
	for (const char *name : {"HBFSIM_NATIVE_BINDING_DSO_DIGEST_CACHE_V1",
				 "HBFSIM_NATIVE_BINDING_PTX_INPUT_AUTH_CACHE_V1",
				 "HBFSIM_NATIVE_BINDING_CHUNKED_READ_V1"}) {
		if (value == nullptr)
			unsetenv(name);
		else
			setenv(name, value, 1);
	}
}
struct launch_cost {
	int result;
	long long bytes;
	int container, raw, gate;
};
static void *const host_stub = reinterpret_cast<void *>(0x33);
static CUfunction const original = reinterpret_cast<CUfunction>(0x11);
// One launch of kernel K: the agent's per-launch auto-bind call.
static launch_cost launch(nv_attach_impl &impl)
{
	const auto bytes = container_bytes_read.load();
	const int container = container_hashes, raw = raw_hashes, gate = gate_calls;
	const int result = impl.auto_bind_registered_function(12, host_stub, original);
	return {result, container_bytes_read - bytes, container_hashes - container,
		raw_hashes - raw, gate_calls - gate};
}
static std::string pseudo_random(size_t size, unsigned seed)
{
	std::string bytes(size, '\0');
	unsigned state = seed;
	for (auto &byte : bytes) {
		state = state * 1103515245u + 12345u;
		byte = static_cast<char>(state >> 24);
	}
	return bytes;
}

int main(int argc, char **argv)
{
	need(argc == 2, "usage: harness <fresh scratch dir>");
	const std::filesystem::path dir(argv[1]);
	std::filesystem::create_directory(dir);
	const auto container = std::filesystem::canonical(dir) / "libfake-kernels.so";
	const auto raw = dir / "raw.ptx", staged = dir / "staged.ptx";
	const auto provenance = dir / "provenance.json", manifest = dir / "manifest.json";
	container_payload = pseudo_random(4 << 20, 1);  // a 4 MiB "shared library"
	raw_payload = ".version 8.8\n.target sm_120\n// raw PTX of K\n";
	const std::string staged_payload = "// staged PTX of K\n";
	put(container, container_payload);
	put(raw, raw_payload);
	put(staged, staged_payload);
	container_path = container.string();

	const auto container_sha = digest(container_payload);
	const auto member = digest(raw_payload);
	const auto module = "ptx:sha256:" + member;
	const json membership = {{"container_sha256", container_sha},
				 {"member_sha256", member},
				 {"module_id", module},
				 {"entries", json::array({"K"})}};
	const json sidecar = {
		{"schema", "hbfsim.native_ptx_stage_provenance_join.v2"},
		{"status", "READY"},
		{"staging", {{"status", "READY"}, {"policy", "strict"}}},
		{"entry_memberships", {{"K", json::array({membership})}}},
		{"module_joins",
		 json::array({{{"raw_sha256", member},
			       {"module_id", module},
			       {"staged_path", staged.string()},
			       {"staged_sha256", digest(staged_payload)},
			       {"members", json::array({membership})}}})}};
	put(provenance, sidecar.dump());
	const json binding = {{"runtime_domain", 12},
			      {"kernel", "K"},
			      {"container_path", container.string()},
			      {"container_sha256", container_sha},
			      {"provenance_sidecar", provenance.string()},
			      {"provenance_sha256", digest(sidecar.dump())},
			      {"member_sha256", member},
			      {"module_id", module},
			      {"staged_path", staged.string()},
			      {"staged_sha256", digest(staged_payload)},
			      {"raw_ptx_path", raw.string()}};
	put(manifest, json({{"schema_version", 1},
			    {"status", "READY"},
			    {"bindings", json::array({binding})}}).dump());
	setenv("HBFSIM_NATIVE_BINDING_MANIFEST_PATH", manifest.c_str(), 1);

	const std::pair<int, void *> handle{12, reinterpret_cast<void *>(0x44)};
	registered_symbol_identity[{12, host_stub}] = {handle, 1, "K", container.string()};
	fatbin_handle_to_record[handle] = {nullptr, 1};
	patched_kernel_by_ptx_variant[member + ":K"] = reinterpret_cast<CUfunction>(0x22);
	nv_attach_impl impl;
	const auto size = static_cast<long long>(container_payload.size());

	switches(nullptr);
	for (int i = 1; i <= 2; ++i) {
		const auto cost = launch(impl);
		need(cost.result == 0, "switches off: launch " + std::to_string(i) +
					     " auto-bind result " + std::to_string(cost.result));
		need(cost.bytes >= size && cost.container == 1,
		     "switches off: launch " + std::to_string(i) + " read " +
			     std::to_string(cost.bytes) + " bytes and hashed the library " +
			     std::to_string(cost.container) + " times (expected a full read and one hash)");
	}
	std::cout << "switches off: every launch reads and hashes the shared library\n";

	switches("1");
	const auto first = launch(impl);
	need(first.result == 0 && first.gate == 1,
	     "switches on: first launch result " + std::to_string(first.result));
	need(first.bytes >= size && first.container == 1,
	     "switches on: first launch must read and hash the shared library once");
	const auto second = launch(impl);
	need(second.result == 0, "switches on: second launch result " +
					 std::to_string(second.result));
	need(second.bytes == 0 && second.container == 0,
	     "second launch of the same kernel re-read " + std::to_string(second.bytes) +
		     " bytes and re-hashed the shared library " +
		     std::to_string(second.container) + " times");
	need(second.raw == 0, "second launch re-hashed the raw PTX " +
				      std::to_string(second.raw) + " times");
	need(second.gate == 1, "second launch did not publish the binding to the gate");
	std::cout << "switches on: second launch read 0 library bytes, 0 library hashes, "
		     "0 raw PTX hashes\n";
	need(launch_routes::epochs == 1,
	     "binding the same kernel again dropped the remembered launch routes");

	// Same size, new content: the cached digest must not be reused.
	put(container, pseudo_random(4 << 20, 2));
	container_payload = pseudo_random(4 << 20, 2);
	const auto changed = launch(impl);
	need(changed.bytes >= size && changed.container == 1,
	     "changed shared library was not read and hashed again");
	need(changed.result == 5, "changed shared library still matched the manifest: " +
					  std::to_string(changed.result));
	std::cout << "switches on: a changed shared library is read and hashed again\n";
	std::cout << "PASS\n";
	return 0;
}
'''


def extract(text: str, begin: str, end: str) -> str:
    if text.count(begin) != 1:
        raise RuntimeError(f"expected one occurrence of {begin!r}")
    start = text.index(begin)
    return text[start:text.index(end, start)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpftime", type=pathlib.Path, required=True,
                        help="pinned bpftime submodule")
    parser.add_argument("--prepare", type=pathlib.Path, required=True,
                        help="cmake/PreparePatchedBpftime.cmake")
    parser.add_argument("--patch-dir", type=pathlib.Path, required=True,
                        help="patches/bpftime")
    parser.add_argument("--cxx", default="c++")
    args = parser.parse_args()
    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("cmake is unavailable")
    with tempfile.TemporaryDirectory(prefix="hbfsim-binding-caches-") as directory:
        root = pathlib.Path(directory)
        source = root / "bpftime-hbfsim-src"
        subprocess.run(
            [cmake, f"-DBPFTIME_SOURCE={args.bpftime.resolve()}",
             f"-DPATCH_DIR={args.patch_dir.resolve()}",
             f"-DOUTPUT_SOURCE={source}", "-P", str(args.prepare.resolve())],
            check=True, stdout=subprocess.DEVNULL)
        attach = source / "attach/nv_attach_impl"
        impl = (attach / "nv_attach_impl.cpp").read_text()
        utils = (attach / "nv_attach_utils.cpp").read_text()
        sha_begin = "std::string sha256(const void *data, size_t length)"
        sha = utils[utils.index(sha_begin):utils.index("\n}\n", utils.index(sha_begin)) + 3]
        sha = sha.replace("std::string sha256(", "static std::string actual_sha256(", 1)
        key = extract(impl, "static std::string ptx_variant_key(",
                      "\nvoid nv_attach_impl::record_patched_kernel_variant(")
        bind = extract(impl, "int nv_attach_impl::bind_ptx_variant(",
                       "\nint nv_attach_impl::native_binding_candidate(")
        auto_bind = extract(
            impl, "int nv_attach_impl::auto_bind_registered_function(",
            '\nextern "C" __attribute__((visibility("default")))\n'
            "int bpftime_nv_bind_ptx_variant")
        harness = (SCAFFOLD.replace("/*ACTUAL_SHA*/", sha)
                   .replace("/*ACTUAL_KEY*/", key)
                   .replace("/*ACTUAL_FUNCTIONS*/", bind + "\n" + auto_bind))
        (root / "harness.cpp").write_text(harness)
        binary = root / "harness"
        subprocess.run(
            [args.cxx, "-std=c++20", "-O1", "-pthread", "-rdynamic",
             "-DFMT_HEADER_ONLY",
             "-I", str(attach), "-I", str(source / "third_party"),
             "-I", str(source / "third_party/spdlog/include"),
             str(root / "harness.cpp"), "-lcrypto", "-ldl", "-o", str(binary)],
            check=True)
        subprocess.run([str(binary), str(root / "scratch")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
