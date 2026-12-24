#!/usr/bin/env python3
"""CPU test of SASS discovery and recovered-kernel binding logic in the agent.

Prepares the patched bpftime source (patches/bpftime, in name order) and
compiles attach/nv_attach_impl/sass_recovered_binding.hpp, the logic the
agent's cuModuleLoadData*/cuModuleGetFunction/cuLaunchKernel hooks call, with
a fake driver: byte images built here stand for what an application hands to
cuModuleLoadData.

Checked:
- discovery: a PTX-less ELF or fatbin image is saved once as <sha256>.bin with
  exactly its bytes and one discovery.jsonl line; PTX alone is skipped, but mixed
  fatbins can carry entries available only as SASS; function and unmodeled-launch lines are written
  once per (kernel, image);
- binding lookup in recovered-variants.json by (kernel, image sha256): only a
  variant whose admission passed is bound;
- launch parameters: the original kernelParams are packed with the original
  layout, the recovered kernel gets pointers into that block through the
  parameter byte map, and a launch outside the admitted domain (another
  scalar, block or grid) is refused while a different pointer is accepted.
No CUDA and no GPU.
"""
import argparse
import pathlib
import subprocess
import tempfile

HARNESS = r'''
#include "json.hpp"
#include "sass_recovered_binding.hpp"
#include <cassert>
#include <iostream>
#include <openssl/sha.h>

using json = nlohmann::json;
using namespace hbfsim_sass;

static std::string sha(const void *p, std::size_t n) {
    unsigned char d[32]; SHA256(static_cast<const unsigned char *>(p), n, d);
    static const char *x = "0123456789abcdef"; std::string s;
    for (auto b : d) { s += x[b >> 4]; s += x[b & 15]; }
    return s;
}
static void need(bool ok, const char *what) {
    if (!ok) { std::cerr << "FAIL: " << what << "\n"; std::exit(1); }
}
static std::size_t lines(const std::filesystem::path &p) {
    std::ifstream in(p); std::size_t n = 0; std::string l;
    while (std::getline(in, l)) ++n;
    return n;
}
// 64-bit ELF: header, 0x30 bytes of section data at 0x40, two section headers at 0x70.
static std::vector<unsigned char> fake_elf() {
    std::vector<unsigned char> e(0x70 + 2 * 0x40, 0);
    e[0] = 0x7f; e[1] = 'E'; e[2] = 'L'; e[3] = 'F'; e[4] = 2; e[5] = 1;
    std::uint64_t shoff = 0x70; std::memcpy(&e[0x28], &shoff, 8);
    std::uint16_t shentsize = 0x40, shnum = 2; std::memcpy(&e[0x3a], &shentsize, 2); std::memcpy(&e[0x3c], &shnum, 2);
    std::uint32_t progbits = 1; std::uint64_t off = 0x40, size = 0x30;
    std::memcpy(&e[0x70 + 0x40 + 4], &progbits, 4); std::memcpy(&e[0x70 + 0x40 + 0x18], &off, 8);
    std::memcpy(&e[0x70 + 0x40 + 0x20], &size, 8);
    for (int i = 0; i < 0x30; ++i) e[0x40 + i] = static_cast<unsigned char>(i * 7 + 1);
    return e;
}
static std::vector<unsigned char> fake_fatbin(std::uint16_t kind, const std::vector<unsigned char> &member) {
    std::vector<unsigned char> f(16 + 64, 0);
    std::uint32_t magic = 0xBA55ED50u; std::uint16_t version = 1, header = 16;
    std::uint64_t payload = 64 + member.size();
    std::memcpy(&f[0], &magic, 4); std::memcpy(&f[4], &version, 2); std::memcpy(&f[6], &header, 2); std::memcpy(&f[8], &payload, 8);
    std::uint32_t entry_header = 64; std::uint64_t entry_size = member.size();
    std::memcpy(&f[16], &kind, 2); std::memcpy(&f[16 + 4], &entry_header, 4); std::memcpy(&f[16 + 8], &entry_size, 8);
    f.insert(f.end(), member.begin(), member.end());
    f.resize(f.size() + 32, 0xEE); // bytes after the image are not part of it
    return f;
}

int main(int argc, char **argv) {
    const std::filesystem::path dir(argv[1]);
    discovery d(dir, sha);
    auto elf = fake_elf();
    const auto elf_bytes = elf.size();
    elf.resize(elf.size() + 64, 0xEE);
    auto info = inspect_image(elf.data());
    need(info.format == image_format::elf && info.bytes == elf_bytes && !info.has_ptx, "ELF image size");
    auto s1 = d.record_module(elf.data());
    need(s1.has_value(), "PTX-less ELF image was not recorded");
    need(*s1 == sha(elf.data(), elf_bytes), "image sha256 covers exactly the ELF bytes");
    const auto saved = dir / (*s1 + ".bin");
    need(std::filesystem::file_size(saved) == elf_bytes, "saved image has the image size");
    need(lines(dir / "discovery.jsonl") == 1, "one module line");
    need(d.record_module(elf.data()) == s1 && lines(dir / "discovery.jsonl") == 1, "image recorded once");
    std::cout << "discovery: PTX-less ELF saved once as <sha256>.bin\n";

    const char *ptx = ".version 8.7\n.target sm_120\n";
    need(!d.record_module(ptx).has_value(), "PTX text image must not be recorded");
    auto with_ptx = fake_fatbin(1, std::vector<unsigned char>(ptx, ptx + std::strlen(ptx)));
    need(!d.record_module(with_ptx.data()).has_value(), "PTX-only fatbin must not be recorded");
    auto elf_only = fake_fatbin(2, fake_elf());
    auto s2 = d.record_module(elf_only.data());
    need(s2.has_value() && *s2 == sha(elf_only.data(), elf_only.size() - 32), "ELF-only fatbin recorded with its size");
    need(lines(dir / "discovery.jsonl") == 2, "two module lines");
    auto mixed = with_ptx;
    mixed.resize(mixed.size() - 32);
    mixed.insert(mixed.end(), elf_only.begin() + 16, elf_only.end() - 32);
    const std::uint64_t payload = mixed.size() - 16;
    std::memcpy(mixed.data() + 8, &payload, 8);
    need(d.record_module(mixed.data()) == sha(mixed.data(), mixed.size()),
         "mixed fatbin must be discoverable by exact image digest");

    need(d.record_function("k", *s1) && !d.record_function("k", *s1), "function line once");
    need(d.record_unmodeled_launch("k", *s1) && !d.record_unmodeled_launch("k", *s1), "unmodeled launch line once");
    need(lines(dir / "discovery.jsonl") == 5, "function and unmodeled launch lines");
    {
        std::ifstream in(dir / "discovery.jsonl"); std::string l; std::size_t unmodeled = 0;
        while (std::getline(in, l)) {
            auto j = json::parse(l);
            need(j["schema"] == "hbfsim.sass_discovery.v1", "line schema");
            if (j["event"] == "unmodeled_launch") { ++unmodeled; need(j["image_sha256"] == *s1, "unmodeled launch names the image"); }
        }
        need(unmodeled == 1, "one unmodeled launch line");
    }
    std::cout << "discovery: unmodeled launch record carries the image sha256\n";

    // Original kernel: (u64 out, u64 in, u32 hidden at 0x10, u32 n at 0x14); the
    // recovered entry named slots so that 'param2' reads 8 bytes at 0x10.
    json domain = {{"grid", {8, 1, 1}}, {"block", {256, 1, 1}}, {"shared_bytes", 0},
                   {"pointer_offsets", {0, 8}},
                   {"parameters_hex", "0000000000000000" "0000000000000000" "00080000" "08000000"}};
    json manifest = {{"schema", "hbfsim.sass_recovered_variants.v1"}, {"variants", json::array({
        {{"kernel", "k"}, {"source_image_sha256", *s1}, {"recovered_ptx", "a.recovered.ptx"},
         {"recovered_ptx_sha256", std::string(64, 'a')},
         {"admission", {{"status", "passed"}, {"domains", {domain}},
                        {"parameter_byte_map", {{{"source_offset", 0}, {"bytes", 8}}, {{"source_offset", 8}, {"bytes", 8}},
                                                {{"source_offset", 16}, {"bytes", 8}}}}}}},
        {{"kernel", "k"}, {"source_image_sha256", *s2}, {"recovered_ptx", "b.recovered.ptx"},
         {"recovered_ptx_sha256", std::string(64, 'b')}, {"admission", {{"status", "failed"}}}}})}};
    variant v;
    need(find_variant(manifest, "/r", "k", *s1, v) == lookup_status::found, "admitted variant found");
    need(v.recovered_ptx == "/r/a.recovered.ptx" && v.byte_map.size() == 3, "variant fields");
    variant w;
    need(find_variant(manifest, "/r", "k", *s2, w) == lookup_status::not_admitted, "variant that failed admission is not bound");
    need(find_variant(manifest, "/r", "other", *s1, w) == lookup_status::no_variant, "unknown kernel");
    need(find_variant(manifest, "/r", "k", std::string(64, 'c'), w) == lookup_status::no_variant, "other image");
    std::cout << "binding: only an admitted variant of the same (kernel, image) is bound\n";

    std::uint64_t out = 0x7000, in = 0x8000; std::uint32_t hidden = 2048, n = 8;
    void *params[] = {&out, &in, &hidden, &n};
    const std::vector<std::pair<std::size_t, std::size_t>> layout{{0, 8}, {8, 8}, {16, 4}, {20, 4}};
    auto packed = pack_parameters(params, layout);
    unsigned grid[3] = {8, 1, 1}, block[3] = {256, 1, 1};
    need(in_domain(v, grid, block, 0, packed), "launch in the admitted domain");
    std::vector<void *> rec;
    need(recovered_parameters(packed, v, rec) && rec.size() == 3, "recovered parameters");
    need(*static_cast<std::uint64_t *>(rec[1]) == 0x8000, "slot 1 gets the original in pointer");
    std::uint64_t slot2; std::memcpy(&slot2, rec[2], 8);
    need(slot2 == (std::uint64_t(8) << 32 | 2048), "slot 2 reads the two u32 parameters at 0x10");
    // A library may expose the same bytes as one by-value aggregate.
    void *aggregate[] = {packed.data()};
    auto by_value = pack_parameters(aggregate, {{0, packed.size()}});
    need(recovered_parameters(by_value, v, rec) && rec.size() == 3 &&
         rec[1] == by_value.data() + 8, "aggregate expands to the recovered pointer slots");
    out = 0x9000;
    need(in_domain(v, grid, block, 0, pack_parameters(params, layout)), "another pointer stays in the domain");
    hidden = 1024;
    need(!in_domain(v, grid, block, 0, pack_parameters(params, layout)), "another scalar leaves the domain");
    hidden = 2048; block[0] = 128;
    need(!in_domain(v, grid, block, 0, pack_parameters(params, layout)), "another block leaves the domain");
    block[0] = 256; grid[0] = 4;
    need(!in_domain(v, grid, block, 0, pack_parameters(params, layout)), "another grid leaves the domain");
    std::cout << "binding: parameters follow the byte map; launches outside the admitted domain are refused\n";

    // A by-value struct has padding and unused fields that hold whatever was on the caller's stack. The admission
    // test lists the bytes that neither kernel reads; only those may differ from the admitted launch.
    grid[0] = 8;
    auto strict_domain = manifest;
    manifest["variants"][0]["admission"]["domains"][0]["ignored_ranges"] = {{20, 4}};
    variant loose;
    need(find_variant(manifest, "/r", "k", *s1, loose) == lookup_status::found, "variant with ignored bytes found");
    n = 0x77d8;
    need(in_domain(loose, grid, block, 0, pack_parameters(params, layout)), "bytes no kernel reads do not leave the domain");
    need(!in_domain(v, grid, block, 0, pack_parameters(params, layout)), "without the list every byte counts");
    hidden = 1024;
    need(!in_domain(loose, grid, block, 0, pack_parameters(params, layout)), "a byte next to the ignored ones still counts");
    hidden = 2048; n = 8;
    for (auto bad : {json::array({json::array({20, 8})}), json::array({json::array({24, 1})})}) {
        strict_domain["variants"][0]["admission"]["domains"][0]["ignored_ranges"] = bad;
        need(find_variant(strict_domain, "/r", "k", *s1, w) == lookup_status::invalid, "ignored bytes outside the parameters are invalid");
    }
    std::cout << "binding: only bytes that the admission test proved unread are ignored\n";

    // Outside the domain the original kernel may run only when partial instrumentation was asked for and no address can
    // be a Capacity address.
    need(!native_outside_domain(nullptr, nullptr) && !native_outside_domain("strict", nullptr) &&
         !native_outside_domain("auto", "0"), "refused by default");
    need(native_outside_domain("partial", nullptr) && native_outside_domain("partial", "0"), "partial runs the original");
    need(!native_outside_domain("partial", "1"), "never with Capacity ranges");

    // vLLM's Triton kernels arrive already rewritten (BPFTIME_CUDA_LATE_PTX_PREPATCHED=1); a recovered kernel never does.
    need(ptx_is_prepatched("1", 0) && !ptx_is_prepatched("1", 1), "recovered PTX goes through the pass next to prepatched PTX");
    need(!ptx_is_prepatched(nullptr, 0) && !ptx_is_prepatched("0", 0) && !ptx_is_prepatched("10", 0), "prepatched only when asked for");

    // Wrapping a rewritten module into bpftime's trampoline replaces its header; the rewritten code may need a newer
    // PTX version than the trampoline's (.pragma "frequency": 9.0).
    const std::string trampoline = "// head\n.version 8.1\n.target sm_120\n.entry k() { }\n";
    need(with_ptx_version_of(".version 9.0\n.target sm_120\n", trampoline) ==
         "// head\n.version 9.0\n.target sm_120\n.entry k() { }\n", "the newer version survives the trampoline");
    need(with_ptx_version_of(".version 8.0\n.target sm_120\n", trampoline) == trampoline, "an older one does not lower it");
    need(with_ptx_version_of(".version 10.0\n", ".version 9.2\n") == ".version 10.0\n", "versions compare as numbers");

    // Each attached kernel is one pass over the module. A recovered module has one kernel; a pass for another would
    // number the labels of the already rewritten code again.
    need(defines_entry(".visible .entry k(\n.param .u64 a)\n{ }", "k") && defines_entry(".entry  k\n()", "k"), "its own kernel");
    need(!defines_entry(".visible .entry k2(", "k") && !defines_entry(".entry ak(", "k") && !defines_entry(".func k(", "k"),
         "no other kernel");

    // Every launch with its shape and parameter bytes, in order: the input of the admission cases.
    need(d.record_launch("k", *s1, grid, block, 64, packed, "unbound") &&
         d.record_launch("k", *s1, grid, block, 64, packed, "recovered"), "launch lines are not merged");
    {
        std::ifstream in(dir / "launches.jsonl"); std::string l; std::vector<json> rows;
        while (std::getline(in, l)) rows.push_back(json::parse(l));
        need(rows.size() == 2 && rows[0]["sequence"] == 1 && rows[1]["sequence"] == 2, "launches are numbered");
        need(rows[0]["schema"] == "hbfsim.sass_launch.v1" && rows[0]["kernel"] == "k" && rows[0]["image_sha256"] == *s1 &&
             rows[0]["grid"] == json({8, 1, 1}) && rows[0]["block"] == json({256, 1, 1}) && rows[0]["shared_bytes"] == 64 &&
             rows[0]["path"] == "unbound" && rows[1]["path"] == "recovered", "launch fields");
        need(rows[0]["parameters_hex"] == "00700000000000000080000000000000" "0008000008000000", "launch parameter bytes");
    }
    std::cout << "discovery: every launch is recorded with its parameters and the kernel that ran\n";
    return 0;
}
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bpftime', required=True, type=pathlib.Path)
    parser.add_argument('--prepare', required=True, type=pathlib.Path)
    parser.add_argument('--patch-dir', required=True, type=pathlib.Path)
    parser.add_argument('--cxx', default='c++')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='hbfsim-sass-binding-') as tmp:
        root = pathlib.Path(tmp)
        source = root / 'bpftime-hbfsim-src'
        subprocess.run(['cmake', f'-DBPFTIME_SOURCE={args.bpftime.resolve()}',
                        f'-DPATCH_DIR={args.patch_dir.resolve()}', f'-DOUTPUT_SOURCE={source}',
                        '-P', str(args.prepare.resolve())], check=True, stdout=subprocess.DEVNULL)
        attach = source / 'attach/nv_attach_impl'
        header = attach / 'sass_recovered_binding.hpp'
        if not header.is_file():
            raise SystemExit('FAIL: the patched agent has no attach/nv_attach_impl/sass_recovered_binding.hpp')
        (root / 'harness.cpp').write_text(HARNESS)
        binary = root / 'harness'
        subprocess.run([args.cxx, '-std=c++20', '-O1', '-I', str(attach), '-I', str(source / 'third_party'),
                        str(root / 'harness.cpp'), '-lcrypto', '-o', str(binary)], check=True)
        subprocess.run([str(binary), str(root / 'discovery')], check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
