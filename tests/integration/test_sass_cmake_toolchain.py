#!/usr/bin/env python3
"""sass.cmake must build the lifter in a shell whose PATH does not hold cargo.

cmake finds cargo through its hints (CARGO_HOME, ~/.cargo/bin) even when that
directory is not on PATH, which is the usual case in a non-interactive shell.
cargo then runs `rustc -vV` from PATH, so the build fails unless the build
command passes the toolchain directory of the cargo that was found. This test
configures a small project that includes cmake/packages/sass.cmake with a fake
cargo/rustc pair kept off PATH, and builds the lifter target.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[2]

FAKE_CARGO = textwrap.dedent('''\
    #!/bin/sh
    # Fake cargo: like the real one, it needs rustc (RUSTC or PATH) before building.
    rustc_bin="${RUSTC:-rustc}"
    "$rustc_bin" -vV >/dev/null 2>&1 || { echo "error: could not execute process \`rustc -vV\` (never executed)" >&2; exit 101; }
    target=
    while [ $# -gt 0 ]; do
        case "$1" in --target-dir) target="$2"; shift ;; esac
        shift
    done
    mkdir -p "$target/release" && echo fake > "$target/release/hbfsim_sass_recovery_diagnostic"
''')

FAKE_RUSTC = '#!/bin/sh\necho "rustc 0.0.0-fake"\n'


class SassCmakeToolchain(unittest.TestCase):
    def test_lifter_builds_without_cargo_on_path(self):
        cmake = shutil.which('cmake')
        if cmake is None:
            self.skipTest('cmake not found')
        generator = ['-G', 'Ninja'] if shutil.which('ninja') else []
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tools = tmp / 'toolchain'
            tools.mkdir()
            for name, text in (('cargo', FAKE_CARGO), ('rustc', FAKE_RUSTC)):
                (tools / name).write_text(text)
                (tools / name).chmod(0o755)
            src = tmp / 'src'
            crate = src / 'sass' / 'lifter'
            (crate / 'src').mkdir(parents=True)
            (crate / 'Cargo.toml').write_text('[package]\nname = "fake"\n')
            (crate / 'Cargo.lock').write_text('')
            (crate / 'src' / 'main.rs').write_text('fn main() {}\n')
            (src / 'CMakeLists.txt').write_text(
                'cmake_minimum_required(VERSION 3.20)\nproject(sass_toolchain NONE)\nenable_testing()\n'
                f'include("{ROOT / "cmake" / "packages" / "sass.cmake"}")\n')
            env = dict(os.environ)
            # Some distributions install Rust, Ninja and CMake together in
            # /usr/bin. Keep the build tools accessible without exposing Rust.
            path = tmp / 'bin'
            path.mkdir()
            for name in ('cmake', 'ctest', 'ninja', 'make', 'mkdir', 'sh', 'python3'):
                executable = shutil.which(name)
                if executable:
                    (path / name).symlink_to(executable)
            env['PATH'] = str(path)
            env.pop('RUSTC', None)
            build = tmp / 'build'
            configure = subprocess.run(
                [cmake, '-S', str(src), '-B', str(build), *generator,
                 '-DHBFSIM_ENABLE_SASS_LIFTER=ON', f'-DHBFSIM_CARGO={tools / "cargo"}',
                 f'-DHBFSIM_PTXAS={cmake}', f'-DHBFSIM_CUOBJDUMP={cmake}', f'-DHBFSIM_FATBINARY={cmake}'],
                env=env, capture_output=True, text=True)
            self.assertEqual(configure.returncode, 0, configure.stdout + configure.stderr)
            result = subprocess.run([cmake, '--build', str(build), '--target', 'hbfsim_sass_lifter'],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0,
                             'lifter build failed without cargo on PATH:\n'
                             + result.stdout[-2000:] + result.stderr[-2000:])
            lifter = build / 'sass-lifter' / 'release' / 'hbfsim_sass_recovery_diagnostic'
            self.assertTrue(lifter.is_file())
            # Other CTests verify this exact binary against its recorded digest.
            lifter.write_bytes(b'installed')
            subprocess.run(['ctest', '--test-dir', str(build), '-R', '^sass_lifter_cargo_test$',
                            '--no-tests=error', '--output-on-failure'], env=env, check=True)
            self.assertEqual(lifter.read_bytes(), b'installed')


if __name__ == '__main__':
    sys.exit(unittest.main())
