#!/usr/bin/env python3
"""CPU regression: host-symbol lookups of the patched bpftime agent per launch.

For every cudaLaunchKernel of a kernel the agent did not register itself (all
PyTorch/vLLM kernels under the partial policy) the agent's late-attach path
calls nv_attach_impl::resolve_host_function_symbol on the host stub.  That
function calls dladdr, which searches the whole symbol table of the shared
library that holds the stub (libtorch_cuda.so for most launches).  On a
Qwen3-30B request this took about a third of the host time of the
instrumented generation (perf, 2026-12-18).

The test prepares the patched bpftime source from patches/bpftime (the same
PreparePatchedBpftime.cmake the build uses), compiles the actual
resolve_host_function_symbol body against a stand-in class with a dladdr that
counts its calls, and checks that

* repeated lookups of one address call dladdr at most once and return the
  same name dladdr reports (a libc function, a __device_stub__ symbol of the
  test program, which keeps its stub-name normalisation);
* a null address still gives no name.
"""
import argparse
import pathlib
import shutil
import subprocess
import tempfile

SCAFFOLD = r'''
#include <dlfcn.h>
#include <link.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

static unsigned long dladdr_calls = 0;
extern "C" int dladdr(const void *address, Dl_info *info)
{
	using real_type = int (*)(const void *, Dl_info *);
	static auto real = reinterpret_cast<real_type>(dlsym(RTLD_NEXT, "dladdr"));
	++dladdr_calls;
	return real(address, info);
}

struct nv_attach_impl {
	std::optional<std::string> resolve_host_function_symbol(void *addr);
	void build_host_symbol_cache_once() { ++cache_builds; }
	int cache_builds = 0;
	mutable std::mutex host_symbol_cache_mutex;
	struct host_symbol_range {
		std::uintptr_t start = 0;
		std::uintptr_t end = 0;
		std::string name;
	};
	std::vector<host_symbol_range> host_symbol_ranges;
};

std::optional<std::string>
/*ACTUAL_FUNCTION*/

extern "C" __attribute__((noinline, used)) void __device_stub__Z9hbf_probev() {}

static void need(bool ok, const std::string &message)
{
	if (!ok) {
		std::cerr << "FAIL: " << message << "\n";
		std::exit(1);
	}
}

static std::string direct_name(void *address)
{
	Dl_info info{};
	const auto before = dladdr_calls;
	const int found = dladdr(address, &info);
	dladdr_calls = before;
	return found != 0 && info.dli_sname != nullptr ? info.dli_sname : "";
}

int main()
{
	nv_attach_impl impl;
	need(!impl.resolve_host_function_symbol(nullptr).has_value(),
	     "a null address gave a name");
	struct probe { const char *what; void *address; std::string expected; };
	const probe probes[] = {
		{"libc function", reinterpret_cast<void *>(&std::puts),
		 direct_name(reinterpret_cast<void *>(&std::puts))},
		{"device stub in the program",
		 reinterpret_cast<void *>(&__device_stub__Z9hbf_probev), "_Z9hbf_probev"},
	};
	for (const auto &p : probes) {
		need(!p.expected.empty(), std::string(p.what) + ": dladdr found no symbol");
		const auto before = dladdr_calls;
		for (int i = 0; i < 1000; ++i) {
			const auto name = impl.resolve_host_function_symbol(p.address);
			need(name.has_value() && *name == p.expected,
			     std::string(p.what) + ": lookup " + std::to_string(i) + " gave " +
				     (name ? *name : std::string("no name")) + ", expected " +
				     p.expected);
		}
		const auto calls = dladdr_calls - before;
		std::cout << p.what << ": 1000 lookups, " << calls << " dladdr calls\n";
		need(calls <= 1, std::string(p.what) + ": 1000 lookups of one address made " +
					 std::to_string(calls) + " dladdr calls (expected at most 1)");
	}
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
    with tempfile.TemporaryDirectory(prefix="hbfsim-host-symbol-") as directory:
        root = pathlib.Path(directory)
        source = root / "bpftime-hbfsim-src"
        subprocess.run(
            [cmake, f"-DBPFTIME_SOURCE={args.bpftime.resolve()}",
             f"-DPATCH_DIR={args.patch_dir.resolve()}",
             f"-DOUTPUT_SOURCE={source}", "-P", str(args.prepare.resolve())],
            check=True, stdout=subprocess.DEVNULL)
        impl = (source / "attach/nv_attach_impl/nv_attach_impl.cpp").read_text()
        body = extract(impl, "nv_attach_impl::resolve_host_function_symbol(void *addr)",
                       "\nvoid nv_attach_impl::prefill_patched_kernel_functions_from_loaded_fatbins(")
        (root / "harness.cpp").write_text(SCAFFOLD.replace("/*ACTUAL_FUNCTION*/", body))
        binary = root / "harness"
        subprocess.run(
            [args.cxx, "-std=c++20", "-O1", "-pthread", "-rdynamic",
             str(root / "harness.cpp"), "-ldl", "-o", str(binary)],
            check=True)
        subprocess.run([str(binary)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
