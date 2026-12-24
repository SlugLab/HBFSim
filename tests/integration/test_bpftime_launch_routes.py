#!/usr/bin/env python3
"""CPU regression: what the patched bpftime agent remembers about launches.

attach/nv_attach_impl/launch_routes.hpp lets a launch the agent does not
redirect go straight to the original kernel, and a redirected one to its
patched kernel, without the locked maps.  A remembered route must not outlive
what it was derived from.  The test prepares the patched source the way the
build does, compiles the header against a fake driver and checks that

* a route is found again for the same handle, module and name, and only then;
* a new epoch (any change of the agent's kernel maps) drops every route;
* threads do not see each other's routes;
* a host stub is known only while its shared object stays loaded;
* the strict policy set, replaced or removed at run time is noticed.
"""
import argparse
import pathlib
import shutil
import subprocess
import tempfile

FAKE_CUDA = r'''
#pragma once
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
enum CUresult { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_HANDLE = 400 };
extern "C" CUresult cuFuncGetModule(CUmodule *, CUfunction);
extern "C" CUresult cuFuncGetName(const char **, CUfunction);
'''

HARNESS = r'''
#include "launch_routes.hpp"
#include <iostream>
#include <string>
#include <thread>
namespace lr = bpftime::attach::launch_routes;

static CUmodule module_now = reinterpret_cast<CUmodule>(0x100);
static const char *name_now = "kernel";
extern "C" CUresult cuFuncGetModule(CUmodule *out, CUfunction)
{
	*out = module_now;
	return module_now ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}
extern "C" CUresult cuFuncGetName(const char **out, CUfunction)
{
	*out = name_now;
	return CUDA_SUCCESS;
}
static void need(bool ok, const char *what)
{
	if (!ok) {
		std::cerr << "FAIL: " << what << "\n";
		std::exit(1);
	}
}
int main(int, char **argv)
{
	const auto f = reinterpret_cast<CUfunction>(0x5000);
	const auto g = reinterpret_cast<CUfunction>(0x6000);
	const auto patched = reinterpret_cast<CUfunction>(0x7000);
	need(lr::find(f) == nullptr && lr::find(nullptr) == nullptr, "unknown handle");
	lr::remember(f, nullptr, false, lr::current_epoch());
	lr::remember(g, patched, true, lr::current_epoch());
	need(lr::find(f) != nullptr && lr::find(f)->patched == nullptr, "original route");
	need(lr::find(g) != nullptr && lr::find(g)->patched == patched && lr::find(g)->gated,
	     "patched route");
	std::thread([&] { need(lr::find(f) == nullptr, "route seen by another thread"); }).join();
	module_now = reinterpret_cast<CUmodule>(0x200);
	need(lr::find(f) == nullptr, "handle reused by another module");
	module_now = reinterpret_cast<CUmodule>(0x100);
	name_now = "other";
	need(lr::find(f) == nullptr, "handle reused by another kernel");
	name_now = nullptr;
	need(lr::find(f) == nullptr, "handle without a name");
	name_now = "kernel";
	module_now = nullptr;
	need(lr::find(f) == nullptr, "handle the driver does not know");
	module_now = reinterpret_cast<CUmodule>(0x100);
	const auto before = lr::current_epoch();
	lr::start_new_epoch();
	need(lr::find(f) == nullptr && lr::find(g) == nullptr, "new epoch");
	// Resolved before the change, remembered after it: not used.
	lr::remember(f, nullptr, false, before);
	need(lr::find(f) == nullptr, "route of an old epoch");
	// Handles that share a table slot replace each other.
	for (std::uintptr_t i = 1; i < 5000; ++i)
		lr::remember(reinterpret_cast<CUfunction>(i << 4),
			     reinterpret_cast<CUfunction>(i), false, lr::current_epoch());
	for (std::uintptr_t i = 1; i < 5000; ++i) {
		const auto *route = lr::find(reinterpret_cast<CUfunction>(i << 4));
		need(route == nullptr || route->patched == reinterpret_cast<CUfunction>(i),
		     "route of another handle");
	}

	void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
	need(library != nullptr, "dlopen of the stub library");
	void *stub = dlsym(library, "stub");
	need(!lr::launches_original(stub), "unknown stub");
	lr::remember_original(stub, lr::current_epoch());
	need(lr::launches_original(stub), "known stub");
	lr::start_new_epoch();
	need(!lr::launches_original(stub), "stub after a new epoch");
	lr::remember_original(stub, lr::current_epoch());
	need(lr::launches_original(stub), "known stub again");
	dlclose(library);
	need(!lr::launches_original(stub), "stub of an unloaded library");

	unsetenv("HBFSIM_INSTRUMENTATION_POLICY");
	need(!lr::strict_policy(), "no policy");
	setenv("HBFSIM_INSTRUMENTATION_POLICY", "strict", 1);
	need(lr::strict_policy() && lr::strict_policy(), "strict");
	setenv("HBFSIM_INSTRUMENTATION_POLICY", "partial", 1);
	need(!lr::strict_policy(), "partial");
	setenv("HBFSIM_INSTRUMENTATION_POLICY", "strict", 1);
	setenv("HBFSIM_TEST_OTHER", "1", 1);
	need(lr::strict_policy(), "strict with another variable added");
	unsetenv("HBFSIM_INSTRUMENTATION_POLICY");
	need(!lr::strict_policy(), "policy removed");
	unsetenv("HBFSIM_TEST_OTHER");
	setenv("HBFSIM_INSTRUMENTATION_POLICY", "strict", 1);
	need(lr::strict_policy(), "policy added in the place of another variable");
	std::cout << "PASS\n";
	return 0;
}
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpftime", type=pathlib.Path, required=True)
    parser.add_argument("--prepare", type=pathlib.Path, required=True)
    parser.add_argument("--patch-dir", type=pathlib.Path, required=True)
    parser.add_argument("--cxx", default="c++")
    args = parser.parse_args()
    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("cmake is unavailable")
    with tempfile.TemporaryDirectory(prefix="hbfsim-launch-routes-") as directory:
        root = pathlib.Path(directory)
        source = root / "bpftime-hbfsim-src"
        subprocess.run(
            [cmake, f"-DBPFTIME_SOURCE={args.bpftime.resolve()}",
             f"-DPATCH_DIR={args.patch_dir.resolve()}",
             f"-DOUTPUT_SOURCE={source}", "-P", str(args.prepare.resolve())],
            check=True, stdout=subprocess.DEVNULL)
        attach = source / "attach/nv_attach_impl"
        # The launch entries, and only they, are entered without Gum's context,
        # so their replacements must not ask for it.
        hooks = (attach / "nv_attach_impl_frida_setup.cpp").read_text()
        for name in ("cuda_runtime_function__cudaLaunchKernel(const",
                     "cuda_runtime_function__cudaLaunchKernel_12(",
                     "cuda_runtime_function__cudaLaunchKernel_ptsz(",
                     "cuda_driver_function__cuLaunchKernel(",
                     "cuda_driver_function__cuLaunchKernel_ptsz(",
                     "cuda_driver_function__cuLaunchKernelEx(",
                     "cuda_driver_function__cuLaunchKernelEx_ptsz(",
                     "static CUresult sass_driver_launch(",
                     "static CUresult sass_driver_launch_ex("):
            start = hooks.index(name)
            body = hooks[start:hooks.index("\n}\n", start)]
            if "launch_hook_state()" not in body or "gum_" in body or "current_hook_state" in body:
                raise RuntimeError(f"{name} uses Gum's invocation context")
        (root / "cuda.h").write_text(FAKE_CUDA)
        (root / "harness.cpp").write_text(HARNESS)
        (root / "stub.c").write_text("void stub(void) {}\n")
        subprocess.run([args.cxx, "-x", "c", "-shared", "-fPIC", str(root / "stub.c"),
                        "-o", str(root / "libstub.so")], check=True)
        subprocess.run([args.cxx, "-std=c++20", "-O1", "-pthread", "-I", str(root), "-I", str(attach),
                        str(root / "harness.cpp"), "-ldl", "-o", str(root / "harness")], check=True)
        subprocess.run([str(root / "harness"), str(root / "libstub.so")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
