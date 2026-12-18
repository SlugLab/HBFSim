Superseded bpftime patches. `scripts/build_patched_bpftime.sh` applies only
`patches/bpftime/*.patch`; nothing in this directory is applied.

- `0001-exact-module-load-provenance.patch` and
  `0002-ptx-target-compatibility-and-diagnostics.patch`: the former ordinary agent
  chain. `0002-supported-weights-from-ec26.patch` and
  `0003-supported-weights-ptx-compatibility.patch` contain its function (exact
  module-load provenance, exact PTX-variant binding, PTX target compatibility). The
  chain does not compile with CUDA 13.0 (`cuCtxCreate` takes four arguments there).
  Kept because earlier validation records cite these files by hash
  (`docs/build/validation-20261015.json`).
