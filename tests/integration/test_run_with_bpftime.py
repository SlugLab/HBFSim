#!/usr/bin/env python3

import hashlib
import math  # Ensure the host libm fixture is mapped on either CPU architecture.
import os
import pathlib
import stat
import subprocess
import sys
import tempfile


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def executable(path: pathlib.Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def main() -> int:
    wrapper = pathlib.Path(sys.argv[1]).resolve()
    patch_dir = pathlib.Path(sys.argv[2]).resolve()
    require(patch_dir.is_dir(), f"patch series directory is missing: {patch_dir}")
    with tempfile.TemporaryDirectory(prefix="hbfsim-wrapper-") as directory:
        root = pathlib.Path(directory)
        hbfsim_build = root / "hbfsim-build"
        bpftime_build = root / "bpftime-build"
        (bpftime_build / "runtime/agent").mkdir(parents=True)
        (bpftime_build / "runtime/syscall-server").mkdir(parents=True)
        hbfsim_build.mkdir()

        # Resolve an existing host DSO instead of assuming an x86-64 layout.
        candidates = [pathlib.Path(line.split()[-1])
                      for line in pathlib.Path("/proc/self/maps").read_text().splitlines()
                      if "/libm.so" in line and line.split()[-1].startswith("/")]
        require(bool(candidates), "cannot locate the host libm preload fixture")
        preload = candidates[0]
        for artifact in [
            hbfsim_build / "libhbfsim_launch_gate.so",
            hbfsim_build / "libptxpass_hbf.so",
            bpftime_build / "runtime/agent/libbpftime-agent.so",
            bpftime_build / "runtime/syscall-server/libbpftime-syscall-server.so",
        ]:
            artifact.symlink_to(preload)

        probe = root / "probe.bpf.o"
        probe.touch()
        loader = root / "loader"
        loader_started = root / "loader-started"
        executable(
            loader,
            "#!/usr/bin/env bash\n"
            "set -eu\n"
            "test -r \"$1\"\n"
            f"touch {loader_started}\n"
            "printf 'HBFSIM_BPFTIME_ATTACH_READY v1\\nshm=bpftime\\nattach_type=8\\nentries=1\\n' > \"$2\"\n"
            "exec /bin/sleep 30\n",
        )
        command = root / "command"
        output = root / "environment"
        validation_preload = root / "validation-preload"
        bin_dir = root / "bin"
        bin_dir.mkdir()
        executable(
            bin_dir / "python3",
            "#!/usr/bin/env bash\n"
            "set -eu\n"
            f"printf '%s\\n' \"${{LD_PRELOAD:-}}\" >> {validation_preload}\n"
            "exec /usr/bin/python3 \"$@\"\n",
        )
        executable(
            command,
            "#!/usr/bin/env bash\n"
            "set -eu\n"
            "printf '%s\\n%s\\n%s\\n' \"$BPFTIME_PTXPASS_LIBRARIES\" \"$BPFTIME_CUDA_ROOT\" \"$LD_PRELOAD\" > \"$1\"\n"
            "printf '%s\\n' '{\"module_id\":\"ptx:test\",\"kernel\":\"k\",\"instrumented\":true}' > \"$HBFSIM_PASS_MANIFEST_PATH\"\n"
            "printf '%s\\n' '{\"allowed\":true,\"reason\":\"allowed\",\"module_id\":\"ptx:test\",\"kernel\":\"k\",\"modeled\":true}' > \"$HBFSIM_COVERAGE_PATH\"\n",
        )

        env = os.environ.copy()
        # This is a wrapper/provenance test using fake loaders, not CUDA work.
        # Give it an isolated existing root rather than requiring one host's SDK.
        cuda_root = root / "cuda-fixture"
        cuda_root.mkdir()
        env.update(
            {
                "HBFSIM_CUDA_ROOT": str(cuda_root),
                "HBFSIM_BUILD_DIR": str(hbfsim_build),
                "HBFSIM_BPFTIME_BUILD_DIR": str(bpftime_build),
                "HBFSIM_BPFTIME_LOADER": str(loader),
                "HBFSIM_BPFTIME_PROBE": str(probe),
                "HBFSIM_ATTACH_TIMEOUT_MS": "3000",
                "HBFSIM_PASS_MANIFEST_PATH": str(root / "manifest.jsonl"),
                "HBFSIM_COVERAGE_PATH": str(root / "coverage.json"),
                "LD_PRELOAD": str(preload),
                "PATH": f"{bin_dir}:{env['PATH']}",
            }
        )
        missing_stamp = subprocess.run(
            [str(wrapper), "--", str(command), str(output)],
            env=env,
            text=True,
            capture_output=True,
        )
        require(missing_stamp.returncode == 66 and
                "bpftime build provenance is missing" in missing_stamp.stderr,
                f"wrapper accepted missing provenance: {missing_stamp.stderr}")
        require(not loader_started.exists(),
                "wrapper started loader before checking missing provenance")

        commit = "ec26daecc8e787fb80fd95dd596a576404a5e36e"
        # The stamp names every patches/bpftime/*.patch in name order and the
        # SHA-256 of their sha256sum listing (scripts/build_patched_bpftime.sh).
        names = sorted(path.name for path in patch_dir.glob("*.patch")
                       if path.is_file())
        require(bool(names), f"no patches in {patch_dir}")
        listing = "".join(
            f"{hashlib.sha256((patch_dir / name).read_bytes()).hexdigest()}  {name}\n"
            for name in names)
        digest = hashlib.sha256(listing.encode()).hexdigest()
        series = " ".join(names)
        stamp = bpftime_build / "hbfsim-bpftime.provenance"

        def write_stamp(stamp_commit: str, stamp_digest: str,
                        version: str, stamp_series: str = series) -> None:
            stamp.write_text(
                f"bpftime_commit={stamp_commit}\n"
                f"patch_series={stamp_series}\n"
                f"patch_series_sha256={stamp_digest}\n"
                f"bridge_version={version}\n"
            )

        for label, stamp_commit, stamp_digest, version in (
            ("commit", "0" * 40, digest, "3"),
            ("digest", commit, "0" * 64, "3"),
            ("version", commit, digest, "2"),
        ):
            write_stamp(stamp_commit, stamp_digest, version)
            rejected_stamp = subprocess.run(
                [str(wrapper), "--", str(command), str(output)],
                env=env,
                text=True,
                capture_output=True,
            )
            require(rejected_stamp.returncode == 66 and
                    "bpftime build provenance mismatch" in rejected_stamp.stderr,
                    f"wrapper accepted wrong {label}: {rejected_stamp.stderr}")
            require(not loader_started.exists(),
                    f"wrapper started loader before rejecting wrong {label}")

        # A build of a shorter series (for example before a patch was added)
        # must be rejected even when its digest line is copied unchanged.
        write_stamp(commit, digest, "3", " ".join(names[:-1]))
        stale_series = subprocess.run(
            [str(wrapper), "--", str(command), str(output)],
            env=env, text=True, capture_output=True)
        require(stale_series.returncode == 66 and not loader_started.exists(),
                "wrapper accepted a stamp for a different patch series")
        # The provenance format of the two-patch builder is not accepted.
        stamp.write_text(
            f"bpftime_commit={commit}\n"
            f"patch_sha256={'0' * 64}\n"
            f"compatibility_patch_sha256={'0' * 64}\n"
            "bridge_version=3\n")
        old_format = subprocess.run(
            [str(wrapper), "--", str(command), str(output)],
            env=env, text=True, capture_output=True)
        require(old_format.returncode == 66 and not loader_started.exists(),
                "wrapper accepted the superseded two-patch provenance format")
        write_stamp(commit, digest, "3")
        invalid_sass = env.copy()
        invalid_sass["HBFSIM_ENABLE_SASS_LIFTER"] = "invalid"
        invalid_switch = subprocess.run(
            [str(wrapper), "--", str(command), str(output)],
            env=invalid_sass, text=True, capture_output=True)
        require(invalid_switch.returncode == 64
                and "HBFSIM_ENABLE_SASS_LIFTER must be 0 or 1" in invalid_switch.stderr
                and not loader_started.exists(),
                "wrapper started loader with an invalid SASS switch")
        # Public SASS binding: the agent must read the switch itself
        # (exports hbfsim_sass_recovered_binding_abi_v1) and the recovered
        # manifest must exist; checked before the loader starts.
        agent = bpftime_build / "runtime/agent/libbpftime-agent.so"
        sass_on = env.copy()
        sass_on["HBFSIM_ENABLE_SASS_LIFTER"] = "1"
        old_agent = subprocess.run(
            [str(wrapper), "--", str(command), str(output)],
            env=sass_on, text=True, capture_output=True)
        require(old_agent.returncode == 66
                and "does not read HBFSIM_ENABLE_SASS_LIFTER" in old_agent.stderr
                and not loader_started.exists(),
                f"wrapper accepted the SASS switch with an agent that ignores it: {old_agent.stderr}")
        discovery_env = env.copy()
        discovery_env["HBFSIM_SASS_DISCOVERY_DIR"] = str(root / "discovery")
        old_discovery = subprocess.run(
            [str(wrapper), "--", str(command), str(output)],
            env=discovery_env, text=True, capture_output=True)
        require(old_discovery.returncode == 66 and not loader_started.exists(),
                f"wrapper accepted SASS discovery with an agent that ignores it: {old_discovery.stderr}")
        switch_source = root / "switch-agent.c"
        switch_source.write_text("int hbfsim_sass_recovered_binding_abi_v1(void) { return 1; }\n")
        switch_agent = root / "switch-agent.so"
        # The real agent exports it with a version (BPFTIME_AGENT_1.0).
        version_script = root / "switch-agent.version"
        version_script.write_text("BPFTIME_AGENT_1.0 { global: hbfsim_sass_recovered_binding_abi_v1; local: *; };\n")
        subprocess.run(["cc", "-shared", "-fPIC", str(switch_source), f"-Wl,--version-script={version_script}",
                        "-o", str(switch_agent)], check=True)
        agent.unlink()
        agent.symlink_to(switch_agent)
        no_manifest = subprocess.run(
            [str(wrapper), "--", str(command), str(output)],
            env=sass_on, text=True, capture_output=True)
        require(no_manifest.returncode == 64
                and "HBFSIM_SASS_RECOVERED_MANIFEST" in no_manifest.stderr
                and not loader_started.exists(),
                f"wrapper accepted the SASS switch without a recovered manifest: {no_manifest.stderr}")
        relative_discovery = env.copy()
        relative_discovery["HBFSIM_SASS_DISCOVERY_DIR"] = "discovery"
        relative = subprocess.run(
            [str(wrapper), "--", str(command), str(output)],
            env=relative_discovery, text=True, capture_output=True)
        require(relative.returncode == 64 and not loader_started.exists(),
                f"wrapper accepted a relative SASS discovery directory: {relative.stderr}")
        recovered_manifest = root / "recovered-variants.json"
        recovered_manifest.write_text('{"schema": "hbfsim.sass_recovered_variants.v1", "variants": []}\n')
        sass_on["HBFSIM_SASS_RECOVERED_MANIFEST"] = str(recovered_manifest)
        sass_on["HBFSIM_SASS_DISCOVERY_DIR"] = str(root / "discovery")
        sass_run = subprocess.run(
            [str(wrapper), "--", str(command), str(output)],
            env=sass_on, text=True, capture_output=True)
        require(sass_run.returncode == 0 and (root / "discovery").is_dir(),
                f"wrapper refused public SASS binding with a switch-aware agent: {sass_run.stderr}")
        agent.unlink()
        agent.symlink_to(preload)
        loader_started.unlink()
        completed = subprocess.run(
            [str(wrapper), "--", str(command), str(output)],
            env=env,
            text=True,
            capture_output=True,
        )
        require(completed.returncode == 0,
                f"wrapper failed: {completed.stderr}")
        lines = output.read_text().splitlines()
        require(lines[0] == str(hbfsim_build / "libptxpass_hbf.so"),
                "wrapper exported wrong PTX pass library")
        require(lines[1] == str(cuda_root),
                "wrapper exported wrong CUDA root")
        require(
            lines[2].split(":") == [
                str(bpftime_build / "runtime/agent/libbpftime-agent.so"),
                str(hbfsim_build / "libhbfsim_launch_gate.so"),
                str(preload),
            ],
            f"wrapper exported wrong preload order: {lines[2]}",
        )
        require(validation_preload.read_text().splitlines()[-1] == str(preload),
                "wrapper kept the bpftime agent preloaded for artifact validation")

        prestaged = root / "prestaged-manifest.jsonl"
        prestaged.write_text(
            '{"module_id":"ptx:sha256:prestage","kernel":"k",'
            '"instrumented":true}\n'
        )
        coverage_only = root / "coverage-only-command"
        executable(
            coverage_only,
            "#!/usr/bin/env bash\n"
            "set -eu\n"
            "printf '%s\\n' '{\"allowed\":true,\"reason\":\"allowed\","
            "\"module_id\":\"ptx:test\",\"kernel\":\"k\","
            "\"modeled\":true}' > \"$HBFSIM_COVERAGE_PATH\"\n",
        )
        prestaged_env = env.copy()
        prestaged_env.update({
            "HBFSIM_PRESTAGED_PASS_MANIFEST_PATH": str(prestaged),
            "HBFSIM_PASS_MANIFEST_PATH": str(root / "copied-manifest.jsonl"),
            "HBFSIM_COVERAGE_PATH": str(root / "prestaged-coverage.jsonl"),
        })
        prestaged_run = subprocess.run(
            [str(wrapper), "--", str(coverage_only)], env=prestaged_env,
            text=True, capture_output=True,
        )
        require(prestaged_run.returncode == 0,
                f"wrapper rejected prestaged pass manifest: "
                f"{prestaged_run.stderr}")
        require(
            pathlib.Path(prestaged_env["HBFSIM_PASS_MANIFEST_PATH"])
            .read_text() == prestaged.read_text(),
            "wrapper did not preserve the prestaged pass manifest",
        )

        default_timeout = env.copy()
        default_timeout.pop("HBFSIM_ATTACH_TIMEOUT_MS")
        completed_with_default = subprocess.run(
            [str(wrapper), "--", str(command), str(output)],
            env=default_timeout,
            text=True,
            capture_output=True,
        )
        require(
            completed_with_default.returncode == 0,
            "wrapper failed with its default attach timeout: "
            f"{completed_with_default.stderr}",
        )

        no_activation = env.copy()
        no_activation["HBFSIM_PASS_MANIFEST_PATH"] = str(root / "missing-manifest.jsonl")
        no_activation["HBFSIM_COVERAGE_PATH"] = str(root / "missing-coverage.json")
        inactive = subprocess.run(
            [str(wrapper), "--", "/bin/true"], env=no_activation,
            text=True, capture_output=True
        )
        require(inactive.returncode != 0,
                "wrapper accepted a run without activation artifacts")
        require(
            "target produced no valid instrumentation activation artifacts"
            in inactive.stderr,
            f"wrapper reported wrong activation failure: {inactive.stderr}",
        )

        opaque_command = root / "opaque-command"
        executable(
            opaque_command,
            "#!/usr/bin/env bash\n"
            "set -eu\n"
            "printf '%s\\n' '{\"module_id\":\"cubin:test\",\"kernel\":\"k\",\"instrumented\":false}' > \"$HBFSIM_PASS_MANIFEST_PATH\"\n"
            "printf '%s\\n' '{\"allowed\":true,\"reason\":\"opaque_unmodeled_timing\",\"module_id\":\"cubin:test\",\"kernel\":\"k\",\"modeled\":false}' > \"$HBFSIM_COVERAGE_PATH\"\n",
        )
        opaque = subprocess.run(
            [str(wrapper), "--", str(opaque_command)], env=env,
            text=True, capture_output=True
        )
        require(opaque.returncode == 70,
                "wrapper accepted opaque-only timing as modeled access")

        invalid = env.copy()
        invalid["HBFSIM_BUILD_DIR"] = "relative-build"
        rejected = subprocess.run(
            [str(wrapper), "--", "/bin/true"], env=invalid,
            text=True, capture_output=True
        )
        require(rejected.returncode != 0,
                "wrapper accepted a relative build directory")
        require("absolute directory" in rejected.stderr,
                f"wrapper reported wrong path failure: {rejected.stderr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
