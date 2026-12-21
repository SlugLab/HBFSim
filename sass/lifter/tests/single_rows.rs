//! Single SASS rows through the diagnostic binary, no NVIDIA tools needed
//! (the ptxas check is switched off with --ptxas off).
//! Under --strict each row is either lowered to the PTX named here or
//! rejected with a diagnostic at its address. The rows include the forms an
//! independent review found accepted with wrong PTX (sign and complement
//! prefixes, combining predicates, unordered comparisons, F2I and SHF variants,
//! MUFU sin/cos, carries, constant-bank operands, unparsed addresses).
//! In the default best-effort mode an exactly lowered row gives the same PTX
//! and status RECOVERED_EXACT; a row the strict mode rejects is lowered
//! approximately and listed in the report with its kind (numerical or
//! structural), or, when no lowering exists at all, still rejected.

use serde_json::Value;
use std::process::Command;

/// Expected best-effort result of a row that --strict rejects.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Approx {
    /// Lowered approximately; the error is numerical (rounding, approximate math, NaN order).
    N,
    /// Lowered approximately; the error is structural (operand, sign, predicate, width, memory layout).
    S,
    /// No lowering exists; the kernel stays rejected.
    None,
}
use Approx::{N, S};

enum Outcome {
    /// Recovered exactly; the PTX contains every string.
    Lowered(&'static [&'static str]),
    /// Rejected under --strict; in best-effort mode the given outcome.
    Rejected(Approx),
}
use Outcome::*;

const ROWS: &[(&str, Outcome)] = &[
    // Operand sign and complement prefixes.
    ("FADD R1, R2, -R3", Lowered(&["neg.f32 %fop0, %r3;", "add.rn.f32 %r1, %r2, %fop0;"])),
    ("FMUL R0, -R1, R2", Lowered(&["neg.f32 %fop0, %r1;", "mul.rn.f32 %r0, %fop0, %r2;"])),
    ("FFMA R0, -R4, R7, R5", Lowered(&["neg.f32 %fop0, %r4;", "fma.rn.f32 %r0, %fop0, %r7, %r5;"])),
    ("FFMA R0, -R4, R7, 1", Lowered(&["fma.rn.f32 %r0, %fop0, %r7, 0f3f800000;"])),
    ("FADD.FTZ R1, -R2, -RZ", Lowered(&["neg.f32 %fop0, %r2;", "add.rn.ftz.f32 %r1, %fop0, 0f80000000;"])),
    ("FADD R1, -|R2|, R3", Lowered(&["abs.f32 %fop0, %r2;", "neg.f32 %fop0, %fop0;", "add.rn.f32 %r1, %fop0, %r3;"])),
    ("FADD.RZ R1, R2, R3", Lowered(&["add.rz.f32 %r1, %r2, %r3;"])),
    ("FMUL.D2 R1, R2, R3", Rejected(S)),
    ("IADD R4, R2, -R3", Rejected(S)),
    ("IMUL R4, R2, -R3", Rejected(S)),
    ("IMAD R6, R4, 0x18, -R5", Lowered(&["neg.s32 %imad_c, %r5;", "mad.lo.s32 %r6, %r4, 24, %imad_c;"])),
    ("IMAD R6, -R4, 0x18, R5", Rejected(S)),
    ("IMAD R6, R4, 0x18, ~R5", Rejected(S)),
    ("MOV R1, -R2", Rejected(S)),
    ("MOV R1, ~R2", Rejected(S)),
    ("SEL R0, R1, -R2, P0", Rejected(S)),
    ("LOP3.LUT R0, ~R1, R2, R3, 0x96, !PT", Rejected(S)),
    ("IADD3 R4, R2, -R3, RZ", Lowered(&["neg.s32 %iadd3_t1, %r3;", "add.s32 %iadd3_sum, %r2, %iadd3_t1;", "add.s32 %r4, %iadd3_sum, 0;"])),
    ("IADD3 R4, PT, PT, R2, ~R3, RZ", Lowered(&["not.b32 %iadd3_t1, %r3;"])),
    ("HADD2.F32 R0, -RZ, R1.H0_H0", Rejected(S)),
    ("SEL.64 R16, R16, R30, !P0", Lowered(&["selp.b64", "{%r30, %r31}", "{%r16, %r17}"])),
    ("SEL.64 R2, R4, -0x1, P1", Lowered(&["selp.b64", "-1, %p1"])),
    ("SEL.64 R3, R4, R2, P1", Rejected(S)),
    // Carries.
    ("IMAD.WIDE.U32 R8, P1, R6, R13, R8", Lowered(&["setp.lt.u64 %p1", "mov.b64 {%r8, %r9}"])),
    ("IMAD.HI.U32 R9, P2, R11, R13, R8", Lowered(&["setp.lt.u64 %p2", "mov.b32 %r9"])),
    ("IADD3 R5, P0, PT, RZ, -R2, RZ", Lowered(&["setp.eq.u32 %p0, %r2, 0"])),
    ("IADD3.X R11, PT, PT, RZ, RZ, R8, P3, P2", Lowered(&["%p2;", "%p3;"])),
    ("IADD3 R4, P0, PT, R2, R6, RZ", Lowered(&["setp.ne.u32 %p0"])),
    ("IADD3.X R5, PT, PT, R3, R7, RZ, P0, !PT", Lowered(&["%p0;"])),
    ("IADD3.X R7, PT, PT, RZ, ~R3, RZ, P0, !PT", Lowered(&["not.b32"])),
    ("UIADD3 UR5, UP0, UPT, UR4, UR6, URZ", Lowered(&["setp.ne.u32 %up0"])),
    ("ISETP.GE.U32.AND.EX P0, PT, R3, R5, PT, P0", Rejected(S)),
    // Comparisons with combining predicates and unordered codes.
    ("ISETP.NE.OR P0, PT, R6, RZ, P0", Lowered(&["setp.ne.or.s32 %p0, %r6, 0, %p0;"])),
    ("ISETP.LT.AND P1, PT, R2, R4, P0", Lowered(&["setp.lt.and.s32 %p1, %r2, %r4, %p0;"])),
    ("ISETP.NE.OR P1, PT, R2, RZ, !P0", Lowered(&["setp.ne.or.s32 %p1, %r2, 0, !%p0;"])),
    ("ISETP.GE.AND P1, PT, R8, UR4, PT", Lowered(&["setp.ge.s32 %p1, %r8, %ur4;"])),
    ("ISETP.GE.AND P0, P1, R2, R4, PT", Rejected(S)),
    ("ISETP.GE.U64.AND P0, PT, R2, R4, PT", Lowered(&["setp.ge.u64 %p0"])),
    ("FSETP.NEU.AND P0, PT, R2, RZ, PT", Lowered(&["setp.neu.f32 %p0, %r2, 0f00000000;"])),
    ("FSETP.GTU.AND P0, PT, R2, RZ, PT", Lowered(&["setp.gtu.f32 %p0, %r2, 0f00000000;"])),
    ("FSETP.GTU.FTZ.AND P0, PT, |R5|, +INF , PT", Lowered(&["abs.f32 %fop0, %r5;", "setp.gtu.ftz.f32 %p0, %fop0, 0f7f800000;"])),
    ("FSETP.EQU.OR P0, PT, R2, R3, P1", Lowered(&["setp.equ.or.f32 %p0, %r2, %r3, %p1;"])),
    ("FSETP.T.AND P0, PT, R2, R3, PT", Rejected(S)),
    ("UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT", Lowered(&["setp.ne.u32 %up0, %ur4, 0;"])),
    // Conversions, shifts, min/max and special functions.
    ("F2I.TRUNC.NTZ R0, R1", Lowered(&["cvt.rzi.s32.f32 %r0, %r1;"])),
    ("F2I.U32.TRUNC.NTZ R0, R1", Lowered(&["cvt.rzi.u32.f32 %r0, %r1;"])),
    ("F2I.FLOOR.NTZ R0, R1", Lowered(&["cvt.rmi.s32.f32 %r0, %r1;"])),
    ("F2I.NTZ R0, R1", Lowered(&["cvt.rni.s32.f32 %r0, %r1;"])),
    ("F2I.S64.TRUNC R2, R1", Lowered(&["cvt.rzi.s64.f32"])),
    ("F2I.U64.TRUNC R6, R6", Lowered(&["cvt.rzi.u64.f32"])),
    ("F2I.TRUNC R0, R1", Rejected(S)),
    ("SHF.L.U32.HI R0, R2, 0x3, R1", Lowered(&["shf.l.clamp.b32 %r0, %r2, %r1, 3;"])),
    ("SHF.R.U32 R0, R2, 0x3, R1", Lowered(&["shf.r.clamp.b32 %r0, %r2, %r1, 3;"])),
    ("SHF.R.W.U32 R0, R1, 0x7, R1", Lowered(&["shf.r.wrap.b32 %r0, %r1, %r1, 7;"])),
    ("SHF.L.U64.HI R3, R2, 0x2, R3", Lowered(&["mov.b64 %shf64, {%r2, %r3};", "shl.b64 %shf64, %shf64, 2;", "mov.b32 %r3, %shf64_hi;"])),
    ("SHF.R.S32.HI R3, RZ, 0x1f, R2", Lowered(&["shr.s32 %r3, %r2, 31;"])),
    ("SHF.R.S32.HI R3, R4, 0x1f, R2", Rejected(S)),
    ("SHF.L.U32 R3, R4, 0x20, RZ", Rejected(S)),
    ("FMNMX R0, R1, R2, P0", Rejected(S)),
    ("FMNMX R0, R1, R2, !PT", Lowered(&["max.f32 %r0, %r1, %r2;"])),
    ("FMNMX.NAN R0, -R1, R2, PT", Lowered(&["neg.f32 %fop0, %r1;", "min.NaN.f32 %r0, %fop0, %r2;"])),
    ("MUFU.SIN R0, R0", Rejected(N)),
    ("MUFU.COS R0, R0", Rejected(N)),
    ("MUFU.EX2 R0, -R1", Rejected(S)),
    ("MUFU.EX2 R0, R1", Lowered(&["ex2.approx.ftz.f32 %r0, %r1;"])),
    ("I2F.S64 R0, R2", Lowered(&["cvt.rn.f32.s64"])),
    ("FRND.FLOOR R0, R1", Lowered(&["cvt.rmi.f32.f32 %r0, %r1;"])),
    // Constant banks, special registers, memory and control flow.
    ("IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]", Rejected(S)),
    ("IMAD R0, R0, c[0x0][0x0], R3", Rejected(S)),
    ("MOV R0, c[0x0][0x0]", Rejected(S)),
    ("LDC R0, c[0x0][0x10]", Rejected(S)),
    ("LDC R0, c[0x3][0x0]", Rejected(S)),
    ("LDC R0, c[0x0][R2+0x380]", Rejected(S)),
    ("LDC R0, c[0x0][0x360]", Lowered(&["mov.u32 %r0, %ntid.x;"])),
    ("S2R R0, SR_CgaCtaId", Rejected(S)),
    ("S2R R0, SR_LTMASK", Rejected(S)),
    ("S2R R0, SR_TID.X", Lowered(&["mov.u32 %r0, %tid.x;"])),
    ("LDG.E.S8 R1, [R8.64+R6*0x4]", Rejected(S)),
    ("LDG.E.STRONG.SYS R1, [R8.64]", Lowered(&["ld.relaxed.sys.global.u32"])),
    ("LDS R0, [R2]", Rejected(S)),
    ("STS [R2+0x10], R0", Rejected(S)),
    ("STL [R1], R0", Rejected(S)),
    ("ATOMG.E.CAS.STRONG.GPU PT, R0, [R2], R4, R5", Rejected(S)),
    ("ATOMG.E.ADD.STRONG.SYS PT, R0, [R2], R4", Rejected(S)),
    ("RET.REL.NODEC R20 0x0", Rejected(S)),
    ("BAR.SYNC 0x1", Rejected(S)),
];

fn run_with(row: &str, args: &[&str], env: &[(&str, &str)]) -> (Value, String) {
    let lifter = env!("CARGO_BIN_EXE_hbfsim_sass_recovery_diagnostic");
    let dir = tempfile::tempdir().expect("temporary directory");
    let sass = dir.path().join("k.sass");
    std::fs::write(&sass, format!(
        "code for sm_120\n\t\tFunction : k\n\t.headerflags\t@\"EF_CUDA_SM120\"\n        /*0000*/                   {row} ;\n        /*0010*/                   EXIT ;\n"))
        .expect("write listing");
    let ptx = dir.path().join("k.ptx");
    let quarantine = dir.path().join("k.quarantine.ptx");
    let report = dir.path().join("k.json");
    let mut command = Command::new(lifter);
    command.env_remove("HBFSIM_SASS_LIFTER_STRICT");
    for (key, value) in env { command.env(key, value); }
    command.args(["--kernel", "k", "--sm", "sm_120", "--ptxas", "off", "--input"]).arg(&sass)
        .arg("--ptx-out").arg(&ptx).arg("--diagnostics-out").arg(&report).arg("--quarantine-out").arg(&quarantine)
        .args(args).output().expect("run lifter");
    let report: Value = serde_json::from_str(&std::fs::read_to_string(&report).expect("report")).expect("json");
    let text = std::fs::read_to_string(&ptx).or_else(|_| std::fs::read_to_string(&quarantine)).unwrap_or_default();
    (report, text)
}

fn run(row: &str, strict: bool) -> (Value, String) {
    run_with(row, if strict { &["--strict"] } else { &[] }, &[])
}

fn names_row(report: &Value, row: &str) -> bool {
    report["upstream_diagnostics"].as_array().into_iter().flatten().any(|d|
        d["address"].as_u64() == Some(0) && d["instruction_text"].as_str().is_some_and(|t| t.contains(row)))
        || report["reasons"].as_array().into_iter().flatten().any(|r| r["detail"].as_str().is_some_and(|t| t.contains(row)))
}

fn body(ptx: &str) -> String {
    ptx.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n")
}

#[test]
fn each_row_is_lowered_exactly_or_rejected_at_its_address_under_strict() {
    let mut failures = Vec::new();
    let (report, _) = run("MOV R1, R2", true);
    assert_eq!(report["source"]["tool"], "hbfsim_sass_recovery_diagnostic", "{}", report["source"]);
    assert_eq!(report["source"]["derived_from"]["commit"], "c60cfd8ab54fd1ec4512f749ad61cccc4a390a05");
    assert_eq!(report["source"]["derived_from"]["modified"], true);
    assert_eq!(report["policy"], "strict");
    for (row, outcome) in ROWS {
        let (report, ptx) = run(row, true);
        let status = report["status"].as_str().unwrap_or("");
        match outcome {
            Lowered(parts) => {
                if status != "RECOVERED_EXACT" {
                    failures.push(format!("{row}: not recovered: {status} {} {}", report["reasons"], report["upstream_diagnostics"]));
                    continue;
                }
                for part in *parts {
                    if !ptx.contains(part) {
                        failures.push(format!("{row}: PTX lacks {part:?}:\n{}", body(&ptx)));
                    }
                }
            }
            Rejected(_) => {
                if status != "REJECTED" || !names_row(&report, row) {
                    failures.push(format!("{row}: expected a rejection naming the row at 0x0, got {status}: {} {}",
                        report["reasons"], report["upstream_diagnostics"]));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} of {} rows failed:\n{}", failures.len(), ROWS.len(), failures.join("\n"));
}

#[test]
fn best_effort_lowers_every_row_and_lists_each_approximation_with_its_kind() {
    let mut failures = Vec::new();
    let (report, _) = run("MOV R1, R2", false);
    assert_eq!(report["policy"], "best_effort");
    assert_eq!(report["schema"], "hbfsim.sass_recovery_diagnostic.v2");
    assert_eq!(report["ptxas"]["status"], "NOT_RUN", "{}", report["ptxas"]);
    for (row, outcome) in ROWS {
        let (report, ptx) = run(row, false);
        let status = report["status"].as_str().unwrap_or("");
        let approximations: Vec<&Value> = report["approximations"].as_array().into_iter().flatten().collect();
        match outcome {
            Lowered(parts) => {
                if status != "RECOVERED_EXACT" || !approximations.is_empty() {
                    failures.push(format!("{row}: expected RECOVERED_EXACT without approximations, got {status}: {:?}", approximations));
                    continue;
                }
                if report["exact_rows"] != 2 {
                    failures.push(format!("{row}: exact_rows {} != 2", report["exact_rows"]));
                }
                for part in *parts {
                    if !ptx.contains(part) {
                        failures.push(format!("{row}: PTX lacks {part:?}:\n{}", body(&ptx)));
                    }
                }
            }
            Rejected(Approx::None) => {
                if status != "REJECTED" || !names_row(&report, row) {
                    failures.push(format!("{row}: expected no lowering (REJECTED naming the row), got {status}: {:?}", approximations));
                }
            }
            Rejected(kind) => {
                let wanted = if *kind == N { "numerical" } else { "structural" };
                let found = approximations.iter().find(|a| a["address"].as_u64() == Some(0));
                match found {
                    _ if status != "RECOVERED_APPROXIMATE" => failures.push(format!(
                        "{row}: expected RECOVERED_APPROXIMATE, got {status}: {} {}", report["reasons"], report["upstream_diagnostics"])),
                    None => failures.push(format!("{row}: no approximation at 0x0: {:?}", approximations)),
                    Some(a) => {
                        if a["kind"] != wanted {
                            failures.push(format!("{row}: kind {} (what: {}), expected {wanted}", a["kind"], a["what"]));
                        }
                        for key in ["what", "exact_rejection", "source", "opcode"] {
                            if a[key].as_str().map_or(true, str::is_empty) {
                                failures.push(format!("{row}: approximation lacks {key}: {a}"));
                            }
                        }
                        if !a["instruction_text"].as_str().is_some_and(|t| t.contains(row)) {
                            failures.push(format!("{row}: approximation does not name the row: {a}"));
                        }
                        if ptx.contains("unsupported SASS") {
                            failures.push(format!("{row}: PTX still has an unsupported marker:\n{}", body(&ptx)));
                        }
                        let counts = &report["approximate_rows"];
                        if counts[wanted].as_u64() != Some(1) || report["exact_rows"] != 1 {
                            failures.push(format!("{row}: counts {counts} exact_rows {}", report["exact_rows"]));
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} of {} rows failed:\n{}", failures.len(), ROWS.len(), failures.join("\n"));
}

#[test]
fn strict_switch_and_environment_restore_rejection() {
    let (report, _) = run_with("IADD R4, R2, -R3", &[], &[("HBFSIM_SASS_LIFTER_STRICT", "1")]);
    assert_eq!(report["policy"], "strict");
    assert_eq!(report["status"], "REJECTED");
    let (report, _) = run_with("IADD R4, R2, -R3", &[], &[("HBFSIM_SASS_LIFTER_STRICT", "0")]);
    assert_eq!(report["policy"], "best_effort");
    assert_eq!(report["status"], "RECOVERED_APPROXIMATE");
}
