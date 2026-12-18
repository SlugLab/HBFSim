#!/usr/bin/env python3
"""CPU regression: on-disk cache of compiled PTX modules in the patched agent.

The agent compiles every rewritten PTX module in its own process with the
nvPTXCompiler library (fatbin_record::compile_ptxs) and keeps the result only in
an in-process map, so each new process compiles every module again.  With
HBFSIM_MODULE_CACHE_DIR=<absolute directory> the compiled module is also
written there under a key derived from the exact compiler input (PTX after
target preparation plus compiler options) and the compiler version, and a later
process loads it instead of compiling.

This test prepares the patched bpftime source from patches/bpftime, compiles
the actual compile_ptxs body against a fake compiler (no CUDA, no GPU), and
uses a fresh fatbin_record (empty in-process map) to stand for a new process.
"""
import argparse
import importlib.util
import pathlib
import shutil
import subprocess
import tempfile

# Standard headers the patched compile_ptxs body uses beyond the shared
# fixture prelude (nv_attach_fatbin_record.cpp includes them).
MODULE_CACHE_INCLUDES = ("#include <algorithm>\n#include <filesystem>\n#include <fstream>\n"
                         "#include <iostream>\n#include <optional>\n#include <unistd.h>\n")

MAIN = r'''
std::atomic<int> calls{0};
} // namespace bpftime::attach
static const unsigned char fake_cubin[] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0, 42};
int main(int argc, char **argv) {
    using namespace bpftime::attach;
    assert(argc == 2);
    const std::filesystem::path dir(argv[1]);
    nv_attach_impl impl;
    impl.ptx_compiler = {
        +[](){return new nv_attach_impl_ptx_compiler;},
        +[](nv_attach_impl_ptx_compiler *p){delete p; ++destroyed;},
        +[](nv_attach_impl_ptx_compiler *,const char *,const char **,int){++calls; return 0;},
        +[](nv_attach_impl_ptx_compiler *){return "";},
        +[](nv_attach_impl_ptx_compiler *){return "";},
        +[](nv_attach_impl_ptx_compiler *,uint8_t **out,std::size_t *size){
            *out=const_cast<uint8_t *>(fake_cubin); *size=sizeof(fake_cubin); return 0;}
    };
    const std::string text = ".version 8.8\n.target sm_121a\n.address_size 64\n";
    const std::map<std::string,std::tuple<std::string,bool>> plan{{"patched.raw.ptx",{text,false}}};
    const std::vector<uint8_t> expected(fake_cubin, fake_cubin + sizeof(fake_cubin));
    auto process = [&]() { fatbin_record record; record.original_ptx["raw.ptx"]="RAW_A";
                           return record.compile_ptxs(impl, plan, false); };
    auto cached_files = [&]() { std::size_t n = 0;
        for (const auto &entry : std::filesystem::directory_iterator(dir))
            if (entry.path().extension() == ".cubin") ++n;
        return n; };

    unsetenv("HBFSIM_MODULE_CACHE_DIR");
    assert(process().at("patched.raw.ptx") == expected && calls == 1);
    assert(process().at("patched.raw.ptx") == expected && calls == 2);
    assert(cached_files() == 0);
    std::cout << "cache dir unset: every process compiles\n";

    setenv("HBFSIM_MODULE_CACHE_DIR", dir.c_str(), 1);
    assert(process().at("patched.raw.ptx") == expected && calls == 3);
    if (cached_files() != 1) { std::cerr << "FAIL: compiled module was not written to HBFSIM_MODULE_CACHE_DIR\n"; return 1; }
    const auto second = process();
    if (calls != 3) { std::cerr << "FAIL: a second process compiled the same module again\n"; return 1; }
    assert(second.at("patched.raw.ptx") == expected);
    std::cout << "cache dir set: a second process loads the module without compiling\n";

    setenv("HBFSIM_NVPTX_MAX_REGISTERS", "64", 1);
    process();
    assert(calls == 4 && cached_files() == 2);
    unsetenv("HBFSIM_NVPTX_MAX_REGISTERS");
    std::cout << "a different compiler option compiles and adds an entry\n";

    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
        std::ofstream damaged(entry.path(), std::ios::binary | std::ios::trunc);
        damaged << "not a module";
    }
    assert(process().at("patched.raw.ptx") == expected && calls == 5);
    std::cout << "a damaged entry is ignored and replaced\n";
    assert(process().at("patched.raw.ptx") == expected && calls == 5);

    setenv("HBFSIM_MODULE_CACHE_DIR", "relative-dir", 1);
    bool threw = false;
    try { process(); } catch (const std::exception &) { threw = true; }
    assert(threw);
    std::cout << "a relative cache directory is refused\n";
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
    here = pathlib.Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "shared_compatibility_cases", here / "test_bpftime_ptx_compatibility.py")
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("cmake is unavailable")
    with tempfile.TemporaryDirectory(prefix="hbfsim-module-cache-") as directory:
        root = pathlib.Path(directory)
        source = root / "bpftime-hbfsim-src"
        subprocess.run(
            [cmake, f"-DBPFTIME_SOURCE={args.bpftime.resolve()}",
             f"-DPATCH_DIR={args.patch_dir.resolve()}",
             f"-DOUTPUT_SOURCE={source}", "-P", str(args.prepare.resolve())],
            check=True, stdout=subprocess.DEVNULL)
        attach = source / "attach/nv_attach_impl"
        # The fixture of the supported-weights worker (see
        # test_bpftime_supported_compatibility.py), with a hex digest so that
        # digests can name files, and the headers the cache needs.
        prelude = ('#include "nvptx_opt_policy.hpp"\n' + MODULE_CACHE_INCLUDES
                   + common.WORKER_PRELUDE)
        prelude = prelude.replace(
            "std::string sha256(const void *p,std::size_t n) { return std::string(static_cast<const char *>(p),n); }",
            "std::string sha256(const void *p,std::size_t n) { const std::string s(static_cast<const char *>(p),n);"
            " if (s==\"RAW_A\") return std::string(64,'a'); char out[65]; std::uint64_t h=1469598103934665603ull;"
            " for (unsigned char c:s){h^=c;h*=1099511628211ull;} for(int i=0;i<4;++i)"
            " std::snprintf(out+16*i,17,\"%016llx\",(unsigned long long)(h*(i+3))); return std::string(out,64); }")
        prelude = prelude.replace("struct fatbin_record {",
                                  "struct fatbin_record {\nstd::map<std::string,std::string> original_ptx;")
        prelude = prelude.replace("std::map<std::string,std::tuple<std::string,bool>>);",
                                  "std::map<std::string,std::tuple<std::string,bool>>,bool);")
        body = (attach / "nv_attach_fatbin_record.cpp").read_text()
        begin = body.index("std::map<std::string, std::vector<uint8_t>> fatbin_record::compile_ptxs(")
        end = body.index("void fatbin_record::try_loading_ptxs", begin)
        worker = body[begin:end].replace("std::mutex map_lock;", "lifetime_observer_mutex map_lock;")
        (root / "spdlog").mkdir()
        (root / "spdlog/spdlog.h").write_text(
            "#pragma once\n#include <iostream>\n"
            "template<class... T> void fake_log(const T&... a){((std::cerr<<a<<\" \"),...);std::cerr<<\"\\n\";}\n"
            "#define SPDLOG_INFO(...) fake_log(__VA_ARGS__)\n#define SPDLOG_ERROR(...) fake_log(__VA_ARGS__)\n"
            "#define SPDLOG_WARN(...) fake_log(__VA_ARGS__)\n#define SPDLOG_DEBUG(...) fake_log(__VA_ARGS__)\n")
        (root / "worker.cpp").write_text(prelude + worker + MAIN)
        binary = root / "worker"
        subprocess.run([args.cxx, "-std=c++20", "-pthread", "-I", str(root), "-I", str(attach),
                        str(root / "worker.cpp"), "-ldl", "-o", str(binary)], check=True)
        cache = root / "cache"
        cache.mkdir()
        run = subprocess.run([str(binary), str(cache)], text=True, capture_output=True)
        print(run.stdout, end="")
        failures = [line for line in run.stderr.splitlines()
                    if line.startswith("FAIL") or "Assertion" in line]
        if run.returncode != 0:
            raise SystemExit("\n".join(failures) or f"worker exit {run.returncode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
