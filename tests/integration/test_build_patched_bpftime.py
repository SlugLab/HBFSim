#!/usr/bin/env python3

import hashlib
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile


SERIES_APPLIES = "bpftime patch series applies to pinned source in name order"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def series_patches(patch_dir: pathlib.Path) -> list[pathlib.Path]:
    """The patch series: every *.patch file directly in patch_dir, by name."""
    return sorted((path for path in patch_dir.glob("*.patch")
                   if path.is_file()), key=lambda path: path.name)


def git_status(bpftime: pathlib.Path) -> str:
    return subprocess.run(
        ["git", "-C", str(bpftime), "status", "--porcelain",
         "--untracked-files=all"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout


def executable(path: pathlib.Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def require_dirty_refusal(
    label: str,
    helper: pathlib.Path,
    bpftime: pathlib.Path,
    prepare: pathlib.Path,
    scratch: pathlib.Path,
    real_cmake: str,
) -> None:
    expected = "pinned bpftime source worktree is dirty"
    checked = subprocess.run(
        [str(helper), "--check"], text=True, capture_output=True
    )
    require(checked.returncode != 0 and expected in checked.stderr,
            f"helper accepted {label} bpftime state: {checked.stderr}")

    fake_bin = scratch / f"fake-bin-{label}"
    fake_bin.mkdir()
    cmake_started = scratch / f"cmake-started-{label}"
    executable(
        fake_bin / "cmake",
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        f"touch {cmake_started}\n"
        "exit 91\n",
    )
    build_dir = scratch / f"build-{label}"
    environment = os.environ.copy()
    environment["PATH"] = f"{fake_bin}:{environment['PATH']}"
    built = subprocess.run(
        [str(helper), str(build_dir)], env=environment,
        text=True, capture_output=True
    )
    require(built.returncode != 0 and expected in built.stderr,
            f"build helper accepted {label} bpftime state: {built.stderr}")
    require(not cmake_started.exists(),
            f"build helper invoked CMake for {label} bpftime state")
    require(not (build_dir / "hbfsim-bpftime.provenance").exists(),
            f"build helper stamped {label} bpftime state")

    output_source = scratch / f"prepare-{label}" / "bpftime-hbfsim-src"
    patch_dir = helper.parent.parent / "patches/bpftime"
    prepared = subprocess.run(
        [
            real_cmake,
            f"-DBPFTIME_SOURCE={bpftime}",
            f"-DPATCH_DIR={patch_dir}",
            f"-DOUTPUT_SOURCE={output_source}",
            "-P", str(prepare),
        ],
        text=True,
        capture_output=True,
    )
    require(prepared.returncode != 0 and expected in prepared.stderr,
            f"prepare script accepted {label} bpftime state: "
            f"{prepared.stderr}")
    require(not output_source.exists(),
            f"prepare script copied {label} bpftime state")


def copy_test_layout(
    helper: pathlib.Path,
    bpftime: pathlib.Path,
    prepare: pathlib.Path,
    scratch: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    root = scratch / "hbfsim"
    isolated_helper = root / "scripts/build_patched_bpftime.sh"
    isolated_prepare = root / "cmake/PreparePatchedBpftime.cmake"
    isolated_patches = root / "patches/bpftime"
    isolated_bpftime = root / "third_party/bpftime"
    isolated_helper.parent.mkdir(parents=True)
    isolated_prepare.parent.mkdir(parents=True)
    isolated_patches.mkdir(parents=True)
    isolated_bpftime.parent.mkdir(parents=True)
    shutil.copy2(helper, isolated_helper)
    shutil.copy2(prepare, isolated_prepare)
    for patch in series_patches(helper.parent.parent / "patches/bpftime"):
        shutil.copy2(patch, isolated_patches / patch.name)
    # Superseded patches live in archive/ and must never be applied.
    (isolated_patches / "archive").mkdir()
    (isolated_patches / "archive/0000-superseded.patch").write_text(
        "not a patch\n")
    revision = subprocess.run(
        ["git", "-C", str(bpftime), "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    subprocess.run(
        [
            "git", "clone", "--quiet", "--no-local", "--no-checkout",
            "--no-recurse-submodules", str(bpftime), str(isolated_bpftime),
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(isolated_bpftime), "checkout", "--quiet",
         "--detach", revision],
        check=True,
    )
    require(git_status(isolated_bpftime) == "",
            "isolated bpftime copy is not clean")
    return isolated_helper, isolated_bpftime, isolated_prepare


def run_isolated_worker(
    helper: pathlib.Path,
    bpftime: pathlib.Path,
    prepare: pathlib.Path,
) -> int:
    real_cmake = shutil.which("cmake")
    require(real_cmake is not None, "cmake is unavailable")
    with tempfile.TemporaryDirectory(prefix="hbfsim-bpftime-dirty-") as root:
        scratch = pathlib.Path(root)
        isolated_helper, isolated_bpftime, isolated_prepare = copy_test_layout(
            helper, bpftime, prepare, scratch
        )
        checked = subprocess.run(
            [str(isolated_helper), "--check"], text=True, capture_output=True
        )
        require(checked.returncode == 0,
                f"isolated helper check failed: {checked.stderr}")
        require(SERIES_APPLIES in checked.stdout,
                f"isolated helper reported wrong result: {checked.stdout}")

        patches = series_patches(isolated_helper.parent.parent / "patches/bpftime")
        last = patches[-1]
        original_patch = last.read_bytes()
        last.write_bytes(b"not a patch\n")
        invalid_chain = subprocess.run(
            [str(isolated_helper), "--check"], text=True, capture_output=True)
        require(invalid_chain.returncode != 0,
                "helper accepted an invalid patch in the series")
        last.write_bytes(original_patch)

        # Name order is the application order: moving the first patch to the
        # end makes the later patches apply before the one they build on.
        first = patches[0]
        moved = first.with_name("9999-" + first.name)
        first.rename(moved)
        reordered = subprocess.run(
            [str(isolated_helper), "--check"], text=True, capture_output=True)
        require(reordered.returncode != 0,
                "helper applied the series in an order other than name order")
        moved.rename(first)

        hidden = isolated_helper.parent.parent / "patches/hidden"
        hidden.mkdir()
        for patch in patches:
            patch.rename(hidden / patch.name)
        empty_series = subprocess.run(
            [str(isolated_helper), "--check"], text=True, capture_output=True)
        require(empty_series.returncode != 0,
                "helper accepted an empty patch series")
        for patch in patches:
            (hidden / patch.name).rename(patch)

        tracked = isolated_bpftime / "CMakeLists.txt"
        original = tracked.read_bytes()
        untracked = isolated_bpftime / ".hbfsim-dirty-regression"

        tracked.write_bytes(original + b"\n# hbfsim dirty regression\n")
        require_dirty_refusal(
            "unstaged", isolated_helper, isolated_bpftime,
            isolated_prepare, scratch, real_cmake)
        tracked.write_bytes(original)
        require(git_status(isolated_bpftime) == "",
                "failed to restore isolated unstaged source")

        tracked.write_bytes(original + b"\n# hbfsim dirty regression\n")
        subprocess.run(
            ["git", "-C", str(isolated_bpftime), "add", "--",
             "CMakeLists.txt"],
            check=True,
        )
        require_dirty_refusal(
            "staged", isolated_helper, isolated_bpftime,
            isolated_prepare, scratch, real_cmake)
        subprocess.run(
            ["git", "-C", str(isolated_bpftime), "reset", "-q", "HEAD",
             "--", "CMakeLists.txt"],
            check=True,
        )
        tracked.write_bytes(original)
        require(git_status(isolated_bpftime) == "",
                "failed to restore isolated staged source")

        untracked.write_text("hbfsim dirty regression\n")
        require_dirty_refusal(
            "untracked", isolated_helper, isolated_bpftime,
            isolated_prepare, scratch, real_cmake)
        untracked.unlink()
        require(git_status(isolated_bpftime) == "",
                "failed to remove isolated untracked source")
    return 0


def require_series_build(
    helper: pathlib.Path,
    bpftime: pathlib.Path,
    prepare: pathlib.Path,
) -> None:
    """Build mode applies every patches/bpftime/*.patch in name order.

    Two probe patches are added after the real series: the second edits the
    file the first creates, so it applies only after it.  The prepared source
    must hold the second probe's content, the archived patch must be ignored,
    and the provenance stamp must name the whole series with the digest that
    scripts/run_with_bpftime.sh recomputes.
    """
    with tempfile.TemporaryDirectory(prefix="hbfsim-bpftime-series-") as root:
        scratch = pathlib.Path(root)
        isolated_helper, _, _ = copy_test_layout(
            helper, bpftime, prepare, scratch)
        patch_dir = isolated_helper.parent.parent / "patches/bpftime"
        (patch_dir / "9998-hbfsim-order-probe-a.patch").write_text(
            "diff --git a/hbfsim-order-probe.txt b/hbfsim-order-probe.txt\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/hbfsim-order-probe.txt\n"
            "@@ -0,0 +1 @@\n"
            "+first\n")
        (patch_dir / "9999-hbfsim-order-probe-b.patch").write_text(
            "diff --git a/hbfsim-order-probe.txt b/hbfsim-order-probe.txt\n"
            "--- a/hbfsim-order-probe.txt\n"
            "+++ b/hbfsim-order-probe.txt\n"
            "@@ -1 +1 @@\n"
            "-first\n"
            "+second\n")
        build_dir = scratch / "build"
        built = run_with_fake_build(isolated_helper, scratch, build_dir)
        require(built.returncode == 0,
                f"build helper failed with a fake cmake: {built.stderr}")
        probe = build_dir / "_deps/bpftime-hbfsim-src/hbfsim-order-probe.txt"
        require(probe.is_file() and probe.read_text() == "second\n",
                "build mode did not apply the whole series in name order")
        names = [patch.name for patch in series_patches(patch_dir)]
        listing = "".join(
            f"{hashlib.sha256((patch_dir / name).read_bytes()).hexdigest()}"
            f"  {name}\n" for name in names)
        stamp = (build_dir / "hbfsim-bpftime.provenance").read_text()
        expected = (
            "bpftime_commit=ec26daecc8e787fb80fd95dd596a576404a5e36e\n"
            f"patch_series={' '.join(names)}\n"
            f"patch_series_sha256={hashlib.sha256(listing.encode()).hexdigest()}\n"
            "bridge_version=3\n")
        require(stamp == expected,
                f"provenance stamp does not record the series:\n{stamp}")


def run_with_fake_build(
    isolated_helper: pathlib.Path,
    scratch: pathlib.Path,
    build_dir: pathlib.Path,
    extra_env: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess:
    """Run build mode with a cmake stand-in that records each argv.

    Script-mode calls (-P, the patch preparation) run the real cmake; the
    configure and build calls only create the two expected libraries.
    """
    real_cmake = shutil.which("cmake")
    require(real_cmake is not None, "cmake is unavailable")
    calls = scratch / "cmake-calls"
    calls.mkdir()
    fake_bin = scratch / "fake-bin-targets"
    fake_bin.mkdir()
    executable(
        fake_bin / "cmake",
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        f"n=$(ls {calls} | wc -l)\n"
        f"printf '%s\\n' \"$@\" > {calls}/$n\n"
        "for argument in \"$@\"; do\n"
        f"    if [[ $argument == -P ]]; then exec {real_cmake} \"$@\"; fi\n"
        "done\n"
        "if [[ $# -gt 1 && $1 == --build ]]; then\n"
        "    mkdir -p \"$2/runtime/agent\" \"$2/runtime/syscall-server\"\n"
        "    touch \"$2/runtime/agent/libbpftime-agent.so\" \\\n"
        "        \"$2/runtime/syscall-server/libbpftime-syscall-server.so\"\n"
        "fi\n"
        "exit 0\n",
    )
    environment = os.environ.copy()
    environment["PATH"] = f"{fake_bin}:{environment['PATH']}"
    environment.update(extra_env or {})
    return subprocess.run(
        [str(isolated_helper), str(build_dir), *(extra_args or [])], env=environment,
        text=True, capture_output=True)


def require_agent_only_build(
    helper: pathlib.Path,
    bpftime: pathlib.Path,
    prepare: pathlib.Path,
) -> None:
    """Build mode must build only the agent and syscall-server targets.

    The full bpftime tree also builds bpftool and the llvm-jit CLI, whose
    vendored libbpf copies compile with -Werror and fail against glibc 2.43
    headers (const-preserving strchr).  The helper must not request them, and
    it must forward the LLVM CMake package directory chosen through
    HBFSIM_BPFTIME_LLVM_DIR to the bpftime configure step.
    """
    with tempfile.TemporaryDirectory(prefix="hbfsim-bpftime-targets-") as root:
        scratch = pathlib.Path(root)
        isolated_helper, _, _ = copy_test_layout(
            helper, bpftime, prepare, scratch)
        calls = scratch / "cmake-calls"
        llvm_dir = scratch / "llvm-cmake-dir"
        build_dir = scratch / "build"
        built = run_with_fake_build(
            isolated_helper, scratch, build_dir,
            {"HBFSIM_BPFTIME_LLVM_DIR": str(llvm_dir)})
        require(built.returncode == 0,
                f"build helper failed with a fake cmake: {built.stderr}")
        invocations = [
            (calls / name).read_text().splitlines()
            for name in sorted(os.listdir(calls), key=int)
        ]
        configure = [argv for argv in invocations if argv[:1] == ["-S"]]
        build = [argv for argv in invocations if argv[:1] == ["--build"]]
        require(len(configure) == 1 and len(build) == 1,
                f"expected one configure and one build call: {invocations}")
        require(f"-DLLVM_DIR={llvm_dir}" in configure[0],
                f"configure did not use HBFSIM_BPFTIME_LLVM_DIR: {configure[0]}")
        build_argv = build[0]
        require("--target" in build_argv,
                f"build step names no target (builds everything): {build_argv}")
        start = build_argv.index("--target") + 1
        targets = []
        for argument in build_argv[start:]:
            if argument.startswith("-"):
                break
            targets.append(argument)
        require(sorted(targets) == ["bpftime-agent", "bpftime-syscall-server"],
                f"build step requested unexpected targets: {targets}")
        require((build_dir / "hbfsim-bpftime.provenance").is_file(),
                "build helper did not write the provenance stamp")
        # bpftime's own CMakeLists defaults to Debug (-g -D_DEBUG, no -O);
        # the agent runs on every launch, so the helper builds Release.
        require(build_type(configure[0]) == "Release",
                f"configure did not request a Release build: {configure[0]}")


def build_type(configure_argv: list[str]) -> str | None:
    """The CMAKE_BUILD_TYPE cmake will use: the last -D definition wins."""
    found = None
    for argument in configure_argv:
        if argument.startswith("-DCMAKE_BUILD_TYPE="):
            found = argument.split("=", 1)[1]
    return found


def require_explicit_build_type_wins(
    helper: pathlib.Path,
    bpftime: pathlib.Path,
    prepare: pathlib.Path,
) -> None:
    """A build type passed to the helper overrides its Release default."""
    with tempfile.TemporaryDirectory(prefix="hbfsim-bpftime-buildtype-") as root:
        scratch = pathlib.Path(root)
        isolated_helper, _, _ = copy_test_layout(
            helper, bpftime, prepare, scratch)
        calls = scratch / "cmake-calls"
        built = run_with_fake_build(
            isolated_helper, scratch, scratch / "build",
            extra_args=["-DCMAKE_BUILD_TYPE=Debug"])
        require(built.returncode == 0,
                f"build helper failed with a fake cmake: {built.stderr}")
        invocations = [
            (calls / name).read_text().splitlines()
            for name in sorted(os.listdir(calls), key=int)
        ]
        configure = [argv for argv in invocations if argv[:1] == ["-S"]]
        require(len(configure) == 1 and build_type(configure[0]) == "Debug",
                f"an explicit build type did not reach configure: {configure}")


def main() -> int:
    if sys.argv[1] == "--isolated-worker":
        return run_isolated_worker(
            pathlib.Path(sys.argv[2]).resolve(),
            pathlib.Path(sys.argv[3]).resolve(),
            pathlib.Path(sys.argv[4]).resolve(),
        )

    helper = pathlib.Path(sys.argv[1]).resolve()
    bpftime = pathlib.Path(sys.argv[2]).resolve()
    prepare = pathlib.Path(sys.argv[3]).resolve()
    before = git_status(bpftime)
    require(before == "",
            "bpftime must be clean before the isolated dirty regression")
    checked = subprocess.run(
        [str(helper), "--check"], text=True, capture_output=True
    )
    require(checked.returncode == 0,
            f"patched bpftime helper check failed: {checked.stderr}")
    require(SERIES_APPLIES in checked.stdout,
            f"helper did not report exact applicability: {checked.stdout}")

    command = [
        sys.executable, __file__, "--isolated-worker",
        str(helper), str(bpftime), str(prepare),
    ]
    workers = [
        subprocess.Popen(command, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE)
        for _ in range(2)
    ]
    results = [worker.communicate() for worker in workers]
    for index, (worker, (stdout, stderr)) in enumerate(zip(workers, results)):
        require(worker.returncode == 0,
                f"isolated worker {index} failed:\n{stdout}{stderr}")
    require(git_status(bpftime) == before,
            "concurrent isolated regressions dirtied the real submodule")
    require_agent_only_build(helper, bpftime, prepare)
    require(git_status(bpftime) == before,
            "agent-only build regression dirtied the real submodule")
    require_explicit_build_type_wins(helper, bpftime, prepare)
    require_series_build(helper, bpftime, prepare)
    require(git_status(bpftime) == before,
            "series build regression dirtied the real submodule")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
