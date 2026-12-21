//! Semantic round trip through NVIDIA's own tools, no GPU needed.
//!
//! Each case is a small PTX kernel. ptxas compiles it for sm_120, cuobjdump
//! lists the SASS, the lifter recovers PTX from that listing, and ptxas and
//! cuobjdump run again on the recovered PTX. For a lowering that is exact the
//! two listings must agree row by row once registers are renamed in order of
//! first use: ptxas is the reference for what each SASS form means, so a
//! recovered PTX that compiles back to the same rows has the same semantics.
//! Cases whose SASS the lifter cannot lower exactly must instead be rejected
//! with a diagnostic that names the row under --strict; in the default
//! best-effort mode they must give the outcome named in the case: an
//! approximate lowering of the stated kind that ptxas assembles, an
//! approximate lowering that ptxas rejects, or no lowering at all.
//! Exact cases run in the default mode and must come back RECOVERED_EXACT
//! with no approximation listed.
//!
//! Needs HBFSIM_PTXAS (a ptxas that targets sm_120); cuobjdump is taken from
//! the same directory.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

const TEMPLATE: &str = ".version 8.7
.target sm_120
.address_size 64
.visible .entry k(.param .u64 p)
{
    .reg .b64 %rd<8>;
    .reg .f32 %f<16>;
    .reg .b32 %r<16>;
    .reg .pred %p<8>;
    .reg .b16 %rs<4>;
    .shared .align 4 .b8 smem[64];
    ld.param.u64 %rd0, [p];
    cvta.to.global.u64 %rd1, %rd0;
    ld.global.f32 %f0, [%rd1];
    ld.global.f32 %f1, [%rd1+4];
    ld.global.f32 %f2, [%rd1+8];
    ld.global.u32 %r0, [%rd1+12];
    ld.global.u32 %r1, [%rd1+16];
    ld.global.u32 %r2, [%rd1+20];
BODY
    ret;
}
";

enum Expect {
    /// Recovered, and the re-assembled listing equals the original one. The
    /// strings must occur in the original listing (registers shown as R#,
    /// UR#, P#, UP#) so that the case exercises the form it is named after.
    Exact(&'static [&'static str]),
    /// Rejected with a diagnostic whose instruction text contains the shape.
    Rejected(&'static str, BestEffort),
    /// Recovered, and the re-assembled listing has the same opcodes and
    /// modifiers row by row, but ptxas canonicalises an operand differently
    /// (the reason says how). Weaker than Exact; the difference is printed.
    Equivalent(&'static [&'static str], &'static str),
}
use Expect::*;

/// Default-mode outcome of a case that --strict rejects.
#[derive(Debug)]
enum BestEffort {
    /// RECOVERED_APPROXIMATE, the row listed with this kind, ptxas PASSED.
    Approx(&'static str),
    /// An approximate lowering exists but ptxas rejects the PTX: REJECTED.
    PtxasFails,
    /// No lowering at all: REJECTED with a diagnostic naming the row.
    NoLowering,
}
use BestEffort::*;
const NUM: BestEffort = Approx("numerical");
const STR: BestEffort = Approx("structural");

const ST_F: &str = "st.global.f32 [%rd1+32], %f3;";
const ST_R: &str = "st.global.u32 [%rd1+32], %r3;";
const SEL_P0: &str = "selp.u32 %r3, 1, 0, %p0;;st.global.u32 [%rd1+32], %r3;";

fn cases() -> Vec<(&'static str, String, Expect)> {
    let f = |body: &str| format!("{body};;{ST_F}");
    let r = |body: &str| format!("{body};;{ST_R}");
    let p = |body: &str| format!("{body};;{SEL_P0}");
    vec![
        // Float add, multiply and fused multiply-add: operand signs, absolute
        // values, signed zero, immediates, rounding, flush-to-zero, saturation.
        ("fsub", f("sub.rn.f32 %f3, %f0, %f1"), Exact(&["FADD R#, R#, -R#"])),
        ("fmulneg", f("neg.f32 %f4, %f0;;mul.rn.f32 %f3, %f4, %f1"), Exact(&["FMUL R#, R#, -R#"])),
        ("ffmaneg", f("neg.f32 %f4, %f0;;fma.rn.f32 %f3, %f4, %f1, %f2"), Exact(&["FFMA R#, -R#, R#, R#"])),
        ("ffmanegc", f("neg.f32 %f4, %f2;;fma.rn.f32 %f3, %f0, %f1, %f4"), Exact(&["FFMA R#, R#, R#, -R#"])),
        ("fneg", f("neg.f32 %f3, %f0"), Exact(&["FADD R#, -R#, -RZ"])),
        ("fnegftz", f("neg.ftz.f32 %f3, %f0"), Exact(&["FADD.FTZ R#, -R#, -RZ"])),
        ("fabs", f("abs.f32 %f3, %f0"), Exact(&["FADD R#, |R#|, -RZ"])),
        ("fabsadd", f("abs.f32 %f4, %f0;;add.rn.f32 %f3, %f4, %f1"), Exact(&["FADD R#, |R#|, R#"])),
        ("fnegabsadd", f("abs.f32 %f4, %f0;;neg.f32 %f5, %f4;;add.rn.f32 %f3, %f5, %f1"), Exact(&["FADD R#, -|R#|, R#"])),
        ("fnegzero", f("add.rn.f32 %f3, %f0, 0f80000000"), Exact(&["FADD R#, -RZ, R#"])),
        ("faddrz", f("add.rz.f32 %f3, %f0, %f1"), Exact(&["FADD.RZ R#, R#, R#"])),
        ("faddrm", f("add.rm.f32 %f3, %f0, %f1"), Exact(&["FADD.RM R#, R#, R#"])),
        ("faddrp", f("add.rp.f32 %f3, %f0, %f1"), Exact(&["FADD.RP R#, R#, R#"])),
        ("faddftz", f("add.rn.ftz.f32 %f3, %f0, %f1"), Exact(&["FADD.FTZ R#, R#, R#"])),
        ("faddsat", f("add.rn.sat.f32 %f3, %f0, %f1"), Exact(&["FADD.SAT R#, R#, R#"])),
        ("fmulrz", f("mul.rz.f32 %f3, %f0, %f1"), Exact(&["FMUL.RZ R#, R#, R#"])),
        ("fmulftz", f("mul.rn.ftz.f32 %f3, %f0, %f1"), Exact(&["FMUL.FTZ R#, R#, R#"])),
        ("fmulsat", f("mul.rn.sat.f32 %f3, %f0, %f1"), Exact(&["FMUL.SAT R#, R#, R#"])),
        ("ffmarz", f("fma.rz.f32 %f3, %f0, %f1, %f2"), Exact(&["FFMA.RZ R#, R#, R#, R#"])),
        ("ffmaftz", f("fma.rn.ftz.f32 %f3, %f0, %f1, %f2"), Exact(&["FFMA.FTZ R#, R#, R#, R#"])),
        ("ffmasat", f("fma.rn.sat.f32 %f3, %f0, %f1, %f2"), Exact(&["FFMA.SAT R#, R#, R#, R#"])),
        ("ffmaimm", f("fma.rn.f32 %f3, %f0, %f1, 0f3F800000"), Exact(&["FFMA R#, R#, R#, 1"])),
        ("fmulimm", f("mul.rn.f32 %f3, %f0, 0f3E22F983"), Exact(&["FMUL R#, R#, 0.15915493667125701904"])),
        ("faddimm", f("add.rn.f32 %f3, %f0, 0fC2FC0000"), Exact(&["FADD R#, R#, -126"])),
        // A multiply followed by an add must stay two roundings.
        ("fmuladd", f("mul.rn.f32 %f4, %f0, %f1;;add.rn.f32 %f3, %f4, %f2"), Exact(&["FMUL R#, R#, R#", "FADD R#, R#, R#"])),
        // Float min and max.
        ("fmin", f("min.f32 %f3, %f0, %f1"), Exact(&["FMNMX R#, R#, R#, PT"])),
        ("fmax", f("max.f32 %f3, %f0, %f1"), Exact(&["FMNMX R#, R#, R#, !PT"])),
        ("fminftz", f("min.ftz.f32 %f3, %f0, %f1"), Exact(&["FMNMX.FTZ R#, R#, R#, PT"])),
        ("fminnan", f("min.NaN.f32 %f3, %f0, %f1"), Exact(&["FMNMX.NAN R#, R#, R#, PT"])),
        ("fminneg", f("neg.f32 %f4, %f0;;min.f32 %f3, %f4, %f1"), Exact(&["FMNMX R#, -R#, R#, PT"])),
        ("fmaxabs", f("abs.f32 %f4, %f0;;max.f32 %f3, %f4, %f1"), Exact(&["FMNMX R#, |R#|, R#, !PT"])),
        // Float comparisons: ordered and unordered codes, NaN tests, combining
        // predicate with AND/OR/XOR, absolute and negated operands.
        ("fsetp_lt", p("setp.lt.f32 %p0, %f0, %f1"), Exact(&["FSETP.GEU.AND P#, PT, R#, R#, PT"])),
        ("fsetp_ltu", p("setp.ltu.f32 %p0, %f0, %f1"), Exact(&["FSETP.GE.AND P#, PT, R#, R#, PT"])),
        ("fsetp_neu", p("setp.neu.f32 %p0, %f0, %f1"), Exact(&["FSETP.NEU.AND P#, PT, R#, R#, PT"])),
        ("fsetp_ne", p("setp.ne.f32 %p0, %f0, %f1"), Exact(&["FSETP.NE.AND P#, PT, R#, R#, PT"])),
        ("fsetp_nan", p("setp.nan.f32 %p0, %f0, %f1"), Exact(&["FSETP.NAN.AND P#, PT, R#, R#, PT"])),
        ("fsetp_num", p("setp.num.f32 %p0, %f0, %f1"), Exact(&["FSETP.NAN.AND P#, PT, R#, R#, PT"])),
        ("fsetp_ftz", p("setp.lt.ftz.f32 %p0, %f0, %f1"), Exact(&["FSETP.GEU.FTZ.AND P#, PT, R#, R#, PT"])),
        ("fsetp_and", p("setp.lt.s32 %p1, %r0, %r1;;setp.lt.and.f32 %p0, %f0, %f1, %p1"), Exact(&["FSETP.LT.AND P#, PT, R#, R#, !P#"])),
        ("fsetp_or", p("setp.lt.s32 %p1, %r0, %r1;;setp.lt.or.f32 %p0, %f0, %f1, %p1"), Exact(&["FSETP.LT.OR P#, PT, R#, R#, !P#"])),
        ("fsetp_xor", p("setp.lt.s32 %p1, %r0, %r1;;setp.lt.xor.f32 %p0, %f0, %f1, %p1"), Exact(&["FSETP.LT.XOR P#, PT, R#, R#, !P#"])),
        ("fsetp_andp", p("setp.lt.s32 %p1, %r0, %r1;;setp.lt.and.f32 %p0, %f0, %f1, !%p1"), Exact(&["FSETP.LT.AND P#, PT, R#, R#, P#"])),
        ("fsetp_gtu", "setp.lt.s32 %p1, %r0, %r1;;setp.gtu.and.f32 %p0|%p2, %f0, %f1, %p1;;selp.u32 %r3, 1, 0, %p0;;selp.u32 %r4, 1, 0, %p2;;st.global.u32 [%rd1+32], %r3;;st.global.u32 [%rd1+36], %r4;".to_string(),
            Exact(&["FSETP.GTU.AND P#, PT, R#, R#, !P#"])),
        ("fsetp_isnan", p("abs.f32 %f4, %f0;;setp.gtu.f32 %p0, %f4, 0f7F800000"), Exact(&["FSETP.GTU.AND P#, PT, |R#|, +INF , PT"])),
        ("fsetp_abs", p("abs.f32 %f4, %f0;;setp.lt.f32 %p0, %f4, %f1"), Exact(&["FSETP.GEU.AND P#, PT, |R#|, R#, PT"])),
        ("fsetp_neg", p("neg.f32 %f4, %f0;;setp.lt.f32 %p0, %f4, %f1"), Exact(&["FSETP.GEU.AND P#, PT, -R#, R#, PT"])),
        // Integer comparisons.
        ("isetp_lt", p("setp.lt.s32 %p0, %r0, %r1"), Exact(&["ISETP.GE.AND P#, PT, R#, R#, PT"])),
        ("isetp_ltu", p("setp.lt.u32 %p0, %r0, %r1"), Exact(&["ISETP.GE.U32.AND P#, PT, R#, R#, PT"])),
        ("isetp_and", p("setp.lt.s32 %p1, %r2, %r1;;setp.ge.and.s32 %p0, %r0, %r1, %p1"), Exact(&["ISETP.GE.AND P#, PT, R#, R#, !P#"])),
        ("isetp_or", p("setp.lt.s32 %p1, %r2, %r1;;setp.ne.or.s32 %p0, %r0, 0, %p1"), Exact(&["ISETP.NE.OR P#, PT, R#, RZ, !P#"])),
        ("isetp_xor", p("setp.lt.s32 %p1, %r2, %r1;;setp.eq.xor.u32 %p0, %r0, %r1, %p1"), Exact(&["ISETP.EQ.U32.XOR P#, PT, R#, R#, !P#"])),
        ("isetp_u64", p("cvt.u64.u32 %rd2, %r0;;cvt.u64.u32 %rd3, %r1;;setp.lt.u64 %p0, %rd2, %rd3"), Exact(&["ISETP.GE.U64.AND"])),
        // Float to integer conversions.
        ("f2i_rzs", r("cvt.rzi.s32.f32 %r3, %f0"), Exact(&["F2I.TRUNC.NTZ R#, R#"])),
        ("f2i_rzu", r("cvt.rzi.u32.f32 %r3, %f0"), Exact(&["F2I.U32.TRUNC.NTZ R#, R#"])),
        ("f2i_rms", r("cvt.rmi.s32.f32 %r3, %f0"), Exact(&["F2I.FLOOR.NTZ R#, R#"])),
        ("f2i_rps", r("cvt.rpi.s32.f32 %r3, %f0"), Exact(&["F2I.CEIL.NTZ R#, R#"])),
        ("f2i_rns", r("cvt.rni.s32.f32 %r3, %f0"), Exact(&["F2I.NTZ R#, R#"])),
        ("f2i_rnu", r("cvt.rni.u32.f32 %r3, %f0"), Exact(&["F2I.U32.NTZ R#, R#"])),
        ("f2i_ftz", r("cvt.rzi.ftz.s32.f32 %r3, %f0"), Exact(&["F2I.FTZ.TRUNC.NTZ R#, R#"])),
        ("f2i_s64", "cvt.rzi.s64.f32 %rd3, %f0;;st.global.u64 [%rd1+32], %rd3;".to_string(), Exact(&["F2I.S64.TRUNC"])),
        ("frnd_trunc", f("cvt.rzi.f32.f32 %f3, %f0"), Exact(&["FRND.TRUNC R#, R#"])),
        ("frnd_rn", f("cvt.rni.f32.f32 %f3, %f0"), Exact(&["FRND R#, R#"])),
        ("frnd_floor", f("cvt.rmi.f32.f32 %f3, %f0"), Exact(&["FRND.FLOOR R#, R#"])),
        ("frnd_ceil_ftz", f("cvt.rpi.ftz.f32.f32 %f3, %f0"), Exact(&["FRND.FTZ.CEIL R#, R#"])),
        ("f2fp_bf16", r("cvt.rn.bf16x2.f32 %r3, %f0, %f1"), Exact(&["F2FP.BF16.F32.PACK_AB R#, R#, R#"])),
        // An integer atom.add that returns its value is warp-aggregated by ptxas
        // (VOTEU, FLO, SHFL.IDX), which the lifter rejects; exchange is not.
        ("atom_exch", r("mul.wide.u32 %rd4, %r0, 4;;add.s64 %rd5, %rd1, %rd4;;atom.global.exch.b32 %r3, [%rd5], %r1"), Exact(&["ATOMG.E.EXCH.STRONG.GPU"])),
        ("atom_add_aggregated", r("atom.global.add.u32 %r3, [%rd1+40], %r1"), Rejected("VOTEU.ANY UR#, UPT, PT", NoLowering)),
        ("atom_add_f32", f("mul.wide.u32 %rd4, %r0, 4;;add.s64 %rd5, %rd1, %rd4;;atom.global.add.f32 %f3, [%rd5], %f0"), Exact(&["ATOMG.E.ADD.F32.FTZ.RN.STRONG.GPU"])),
        ("atom_cas", r("mul.wide.u32 %rd4, %r0, 4;;add.s64 %rd5, %rd1, %rd4;;atom.global.cas.b32 %r3, [%rd5], %r0, %r1"), Rejected("ATOMG.E.CAS", PtxasFails)),
        // Integer to float conversions.
        ("i2f_s32", f("cvt.rn.f32.s32 %f3, %r0"), Exact(&["I2FP.F32.S32 R#, R#"])),
        ("i2f_u32", f("cvt.rn.f32.u32 %f3, %r0"), Exact(&["I2FP.F32.U32 R#, R#"])),
        ("i2f_rz", f("cvt.rz.f32.s32 %f3, %r0"), Exact(&["I2FP.F32.S32.RZ R#, R#"])),
        ("i2f_rm", f("cvt.rm.f32.u32 %f3, %r0"), Exact(&["I2F.U32.RM R#, R#"])),
        // Funnel shifts and plain shifts.
        ("shl_imm", r("shl.b32 %r3, %r0, 5"), Exact(&["SHF.L.U32 R#, R#, 0x5, RZ"])),
        ("shl_reg", r("shl.b32 %r3, %r0, %r1"), Exact(&["SHF.L.U32 R#, R#, R#, RZ"])),
        ("shr_u_imm", r("shr.u32 %r3, %r0, 5"), Exact(&["SHF.R.U32.HI R#, RZ, 0x5, R#"])),
        ("shr_u_reg", r("shr.u32 %r3, %r0, %r1"), Exact(&["SHF.R.U32.HI R#, RZ, R#, R#"])),
        ("shr_s_imm", r("shr.s32 %r3, %r0, 5"), Exact(&["SHF.R.S32.HI R#, RZ, 0x5, R#"])),
        ("shr_s_reg", r("shr.s32 %r3, %r0, %r1"), Exact(&["SHF.R.S32.HI R#, RZ, R#, R#"])),
        ("shf_lc_imm", r("shf.l.clamp.b32 %r3, %r0, %r1, 5"), Exact(&["SHF.L.U32.HI R#, R#, 0x5, R#"])),
        ("shf_lc_reg", r("shf.l.clamp.b32 %r3, %r0, %r1, %r2"), Exact(&["SHF.L.U32.HI R#, R#, R#, R#"])),
        ("shf_lw_reg", r("shf.l.wrap.b32 %r3, %r0, %r1, %r2"), Exact(&["SHF.L.W.U32.HI R#, R#, R#, R#"])),
        ("shf_rc_imm", r("shf.r.clamp.b32 %r3, %r0, %r1, 5"), Exact(&["SHF.R.U32 R#, R#, 0x5, R#"])),
        ("shf_rc_reg", r("shf.r.clamp.b32 %r3, %r0, %r1, %r2"), Exact(&["SHF.R.U32 R#, R#, R#, R#"])),
        ("shf_rw_reg", r("shf.r.wrap.b32 %r3, %r0, %r1, %r2"), Exact(&["SHF.R.W.U32 R#, R#, R#, R#"])),
        ("funnel", r("shr.u32 %r4, %r0, 5;;shl.b32 %r5, %r1, 27;;or.b32 %r3, %r4, %r5"), Exact(&["SHF.L.U32.HI R#, R#, 0x1b, R#"])),
        ("rotate", r("shf.l.wrap.b32 %r3, %r0, %r0, 7"), Exact(&["SHF.L.W.U32.HI R#, R#, 0x7, R#"])),
        ("shl64_hi", "mov.b64 %rd2, {%r0, %r1};;shl.b64 %rd3, %rd2, 2;;mov.b64 {%r3, %r4}, %rd3;;st.global.u32 [%rd1+32], %r4;".to_string(),
            Exact(&["SHF.L.U64.HI R#, R#, 0x2, R#"])),
        ("shl64", "mov.b64 %rd2, {%r0, %r1};;shl.b64 %rd3, %rd2, 2;;st.global.u64 [%rd1+32], %rd3;".to_string(),
            Exact(&["IMAD.SHL.U32 R#, R#.reuse, 0x4, RZ", "SHF.L.U64.HI R#, R#, 0x2, R#"])),
        ("shr64_u", "mov.b64 %rd2, {%r0, %r1};;shr.u64 %rd3, %rd2, 3;;st.global.u64 [%rd1+32], %rd3;".to_string(),
            Exact(&["SHF.R.U64 R#, R#, 0x3, R#", "SHF.R.U32.HI R#, RZ, 0x3, R#"])),
        ("shr64_s", "mov.b64 %rd2, {%r0, %r1};;shr.s64 %rd3, %rd2, 3;;st.global.u64 [%rd1+32], %rd3;".to_string(),
            Exact(&["SHF.R.S64 R#, R#, 0x3, R#", "SHF.R.S32.HI R#, RZ, 0x3, R#"])),
        ("shr64_reg", "mov.b64 %rd2, {%r0, %r1};;shr.u64 %rd3, %rd2, %r2;;st.global.u64 [%rd1+32], %rd3;".to_string(),
            Exact(&["SHF.R.U64 R#, R#, R#, R#", "SHF.R.U32.HI R#, RZ, R#, R#"])),
        // Integer add, multiply-add and their negated operands.
        ("iadd", r("add.s32 %r3, %r0, %r1"), Exact(&["IADD3 R#, PT, PT, R#, R#, RZ"])),
        ("iadd_imm", r("add.s32 %r3, %r0, -7"), Exact(&["IADD3 R#, PT, PT, R#, -0x7, RZ"])),
        ("isub", r("sub.s32 %r3, %r0, %r1"), Exact(&["IADD3 R#, PT, PT, R#, -R#, RZ"])),
        ("isub_imm", r("sub.s32 %r3, 7, %r0"), Exact(&["IADD3 R#, PT, PT, -R#, 0x7, RZ"])),
        ("ineg", r("neg.s32 %r3, %r0"), Exact(&["IADD3 R#, PT, PT, -R#, RZ, RZ"])),
        ("iadd3", r("add.s32 %r4, %r0, %r1;;add.s32 %r3, %r4, %r2"), Exact(&["IADD3 R#, PT, PT, R#, R#, R#"])),
        ("iadd3_neg", r("sub.s32 %r4, %r0, %r1;;add.s32 %r3, %r4, %r2"), Exact(&["IADD3 R#, PT, PT, R#, R#, -R#"])),
        ("inot_add", r("not.b32 %r4, %r0;;add.s32 %r3, %r4, %r1"),
            Equivalent(&["LOP3.LUT R#, RZ, R#, RZ, 0x33, !PT"], "ptxas moves the operand of a one-input LUT to the first slot (0x33 on b becomes 0x0f on a)")),
        ("iaddc", "add.cc.u32 %r3, %r0, %r1;;addc.u32 %r4, %r2, %r1;;st.global.u32 [%rd1+32], %r3;;st.global.u32 [%rd1+36], %r4;".to_string(),
            Exact(&["IADD3 R#, P#, PT, R#, R#, RZ", "IADD3.X"])),
        ("imad", r("mad.lo.s32 %r3, %r0, %r1, %r2"), Exact(&["IMAD R#, R#, R#, R#"])),
        ("imad_sub", r("mul.lo.s32 %r4, %r0, 24;;sub.s32 %r3, %r4, %r1"), Exact(&["IMAD R#, R#, 0x18, -R#"])),
        ("imad_negc", r("neg.s32 %r4, %r2;;mad.lo.s32 %r3, %r0, %r1, %r4"), Exact(&["IMAD R#, R#, R#, -R#"])),
        ("imul_neg", r("neg.s32 %r4, %r1;;mul.lo.s32 %r3, %r0, %r4"), Exact(&["IMAD R#, R#, R#, RZ"])),
        ("imul_imm", r("mul.lo.s32 %r3, %r0, 5"), Exact(&["IMAD R#, R#, 0x5, RZ"])),
        ("imad_hi", r("mad.hi.u32 %r3, %r0, %r1, %r2"), Exact(&["IMAD.HI.U32 R#, R#, R#, R#"])),
        ("iabs", r("abs.s32 %r3, %r0"), Exact(&["IABS R#, R#"])),
        ("popc", r("popc.b32 %r3, %r0"), Exact(&["POPC R#, R#"])),
        ("and", r("and.b32 %r3, %r0, %r1"), Exact(&["LOP3.LUT R#, R#, R#, RZ, 0xc0, !PT"])),
        ("lop3", r("lop3.b32 %r3, %r0, %r1, %r2, 0x96"), Exact(&["LOP3.LUT R#, R#, R#, R#, 0x96, !PT"])),
        ("umin", r("min.u32 %r3, %r0, %r1"), Exact(&["VIMNMX.U32 R#, R#, R#, PT"])),
        ("smax", r("max.s32 %r3, %r0, %r1"), Exact(&["VIMNMX.S32 R#, R#, R#, !PT"])),
        // Special function unit.
        ("ex2", f("ex2.approx.f32 %f3, %f0"), Exact(&["MUFU.EX2 R#, R#"])),
        ("ex2ftz", f("ex2.approx.ftz.f32 %f3, %f0"), Exact(&["MUFU.EX2 R#, R#"])),
        ("lg2ftz", f("lg2.approx.ftz.f32 %f3, %f0"), Exact(&["MUFU.LG2 R#, R#"])),
        ("rsqrtftz", f("rsqrt.approx.ftz.f32 %f3, %f0"), Exact(&["MUFU.RSQ R#, R#"])),
        ("rcpftz", f("rcp.approx.ftz.f32 %f3, %f0"), Exact(&["MUFU.RCP R#, R#"])),
        ("sin", f("sin.approx.f32 %f3, %f0"), Rejected("MUFU.SIN R#, R#", NUM)),
        ("cos", f("cos.approx.f32 %f3, %f0"), Rejected("MUFU.COS R#, R#", NUM)),
        // Global-load qualifiers.
        ("ldg_qualifiers", r("ld.global.L1::evict_first.u16 %rs0, [%rd1+24];;ld.relaxed.cta.global.u16 %rs1, [%rd1+26];;ld.relaxed.gpu.global.u32 %r4, [%rd1+28];;ld.global.nc.u32 %r5, [%rd1+12];;cvt.u32.u16 %r6, %rs0;;cvt.u32.u16 %r7, %rs1;;add.s32 %r6, %r6, %r7;;add.s32 %r6, %r6, %r4;;add.s32 %r3, %r6, %r5"),
            Exact(&["LDG.E.EF.U16", "LDG.E.U16.STRONG.SM", "LDG.E.STRONG.GPU", "LDG.E.CONSTANT"])),
        ("branch_loop", "L: ld.volatile.global.u32 %r0, [%rd1+12];;setp.lt.u32 %p0, %r0, %r1;;@%p0 bra L;;st.global.u32 [%rd1+32], %r0;".into(),
            Exact(&["@!P# BRA 0x40", "ISETP.GE.U32.AND"])),
        ("hmma_bf16", "ld.global.v4.u32 {%r4,%r5,%r6,%r7}, [%rd1+32];;ld.global.v4.f32 {%f4,%f5,%f6,%f7}, [%rd1+48];;mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f8,%f9,%f10,%f11}, {%r4,%r5,%r6,%r7}, {%r0,%r1}, {%f4,%f5,%f6,%f7};;st.global.v4.f32 [%rd1+64], {%f8,%f9,%f10,%f11};".into(),
            Exact(&["HMMA.16816.F32.BF16"])),
        // Shared memory in a kernel without a recovered shared layout.
        ("shared", "mov.u32 %r4, smem;;st.shared.u32 [%r4], %r0;;bar.sync 0;;ld.shared.u32 %r3, [%r4+4];;st.global.u32 [%rd1+32], %r3;".to_string(),
            Rejected("STS [UR#], R#", STR)),
    ]
}

fn tools() -> (PathBuf, PathBuf) {
    let ptxas = PathBuf::from(std::env::var("HBFSIM_PTXAS")
        .expect("set HBFSIM_PTXAS to a ptxas that targets sm_120 (cuobjdump must sit next to it)"));
    let cuobjdump = ptxas.with_file_name("cuobjdump");
    assert!(ptxas.is_file(), "HBFSIM_PTXAS {} is not a file", ptxas.display());
    assert!(cuobjdump.is_file(), "cuobjdump not found next to ptxas: {}", cuobjdump.display());
    (ptxas, cuobjdump)
}

fn listing(ptxas: &Path, cuobjdump: &Path, ptx: &Path, cubin: &Path) -> Result<String, String> {
    let out = Command::new(ptxas).arg("-arch=sm_120").arg(ptx).arg("-o").arg(cubin).output()
        .map_err(|e| format!("run ptxas: {e}"))?;
    if !out.status.success() {
        return Err(format!("ptxas failed on {}: {}", ptx.display(), String::from_utf8_lossy(&out.stderr)));
    }
    let out = Command::new(cuobjdump).arg("--dump-sass").arg(cubin).output()
        .map_err(|e| format!("run cuobjdump: {e}"))?;
    if !out.status.success() {
        return Err(format!("cuobjdump failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Instruction rows of a listing without address, encoding and NOP padding.
fn rows(listing: &str) -> Vec<String> {
    listing.lines().filter_map(|line| {
        let line = line.trim();
        let rest = line.strip_prefix("/*")?;
        let (address, rest) = rest.split_once("*/")?;
        if address.is_empty() || !address.chars().all(|c| c.is_ascii_hexdigit()) { return None; }
        let text = rest.split("/*").next()?.trim().trim_end_matches(';').trim().to_string();
        if text == "NOP" { None } else { Some(text) }
    }).collect()
}

fn register_class(token: &str) -> Option<(&'static str, &str)> {
    for class in ["UR", "UP", "R", "P"] {
        if let Some(number) = token.strip_prefix(class) {
            if !number.is_empty() && number.chars().all(|c| c.is_ascii_digit()) {
                return Some((match class { "UR" => "UR", "UP" => "UP", "R" => "R", _ => "P" }, number));
            }
        }
    }
    None
}

/// Rewrite every register token with `rename`.
fn map_registers(text: &str, mut rename: impl FnMut(&'static str, &str) -> String) -> String {
    let mut out = String::new();
    let mut token = String::new();
    let flush = |token: &mut String, out: &mut String, rename: &mut dyn FnMut(&'static str, &str) -> String| {
        if let Some((class, number)) = register_class(token) {
            out.push_str(&rename(class, number));
        } else {
            out.push_str(token);
        }
        token.clear();
    };
    for c in text.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            token.push(c);
        } else {
            flush(&mut token, &mut out, &mut rename);
            out.push(c);
        }
    }
    flush(&mut token, &mut out, &mut rename);
    out
}

fn shape(row: &str) -> String {
    map_registers(row, |class, _| format!("{class}#"))
}

/// Registers renamed per class in order of first appearance in the listing
/// (used to print differences).
fn canonical(rows: &[String]) -> Vec<String> {
    let mut names: std::collections::HashMap<(&'static str, String), usize> = Default::default();
    let mut next: std::collections::HashMap<&'static str, usize> = Default::default();
    rows.iter().map(|row| map_registers(row, |class, number| {
        let key = (class, number.to_string());
        let id = *names.entry(key).or_insert_with(|| {
            let n = next.entry(class).or_insert(0);
            *n += 1;
            *n - 1
        });
        format!("{class}{id}")
    })).collect()
}

/// Registers replaced by value numbers: every definition creates a new value
/// and every use names the value it reads, so two listings that differ only
/// in register allocation compare equal. Sources of commutative operations are
/// sorted.
fn value_numbered(rows: &[String]) -> Vec<String> {
    const NO_DEFINITION: &[&str] = &["STG", "ST", "STS", "STL", "RED", "BRA", "BRX", "JMP", "EXIT", "RET",
        "BAR", "MEMBAR", "NOP", "BSSY", "BSYNC", "WARPSYNC", "CALL", "DEPBAR"];
    let mut current: std::collections::HashMap<(&'static str, u32), usize> = Default::default();
    let mut next = 0usize;
    let mut out = Vec::new();
    for row in rows {
        let (guard, rest) = match row.strip_prefix('@') {
            Some(r) => { let (g, rest) = r.split_once(' ').unwrap_or((r, "")); (format!("@{g}"), rest.trim()) }
            None => (String::new(), row.as_str()),
        };
        let (opcode, operands) = rest.split_once(' ').unwrap_or((rest, ""));
        let mut fields = Vec::new();
        let (mut depth, mut start) = (0i32, 0usize);
        for (i, c) in operands.char_indices() {
            match c {
                '[' => depth += 1,
                ']' => depth -= 1,
                ',' if depth == 0 => { fields.push(operands[start..i].trim().to_string()); start = i + 1; }
                _ => {}
            }
        }
        if !operands.trim().is_empty() { fields.push(operands[start..].trim().to_string()); }
        let mut read = |text: &str| map_registers(text, |class, number| {
            let key = (class, number.parse::<u32>().unwrap());
            let id = *current.entry(key).or_insert_with(|| { next += 1; next - 1 });
            format!("v{id}")
        });
        let guard = read(&guard);
        let base = opcode.split('.').next().unwrap_or("");
        let defines = !NO_DEFINITION.contains(&base) && !fields.is_empty();
        let mut renamed: Vec<String> = fields.iter().enumerate()
            .map(|(i, f)| if defines && i == 0 { f.clone() } else { read(f) }).collect();
        if defines {
            let width = if opcode.split('.').any(|m| m == "128") { 4 } else if opcode.split('.').any(|m| m == "64") { 2 } else { 1 };
            renamed[0] = map_registers(&fields[0], |class, number| {
                let number = number.parse::<u32>().unwrap();
                let first = next;
                for k in 0..width { current.insert((class, number + k), next); next += 1; }
                format!("v{first}")
            });
        }
        let commutative = match base { "FADD" | "FMUL" | "IMAD" | "FFMA" => Some((1, 3)), "IADD3" if renamed.len() == 6 => Some((3, 6)), "IADD3" => Some((1, 4)), _ => None };
        if let Some((a, b)) = commutative {
            if renamed.len() >= b { renamed[a..b].sort(); }
        }
        out.push(format!("{guard}{}{opcode} {}", if guard.is_empty() { "" } else { " " }, renamed.join(", ")).trim().to_string());
    }
    out
}

fn run_case(dir: &Path, ptxas: &Path, cuobjdump: &Path, name: &str, body: &str, expect: &Expect) -> Result<(), String> {
    let lifter = env!("CARGO_BIN_EXE_hbfsim_sass_recovery_diagnostic");
    let source = dir.join(format!("{name}.ptx"));
    let body = body.split(";;").map(|s| format!("    {}", s.trim().trim_end_matches(';'))).collect::<Vec<_>>().join(";\n") + ";";
    std::fs::write(&source, TEMPLATE.replace("BODY", &body)).map_err(|e| e.to_string())?;
    let original = listing(ptxas, cuobjdump, &source, &dir.join(format!("{name}.cubin")))?;
    let original_rows = rows(&original);
    let shapes: Vec<String> = original_rows.iter().map(|row| shape(row)).collect();
    let required: &[&str] = match expect { Exact(required) | Equivalent(required, _) => required, Rejected(row, _) => std::slice::from_ref(row) };
    for wanted in required {
        if !shapes.iter().any(|s| s.contains(wanted)) {
            return Err(format!("ptxas did not emit {wanted:?}; the case does not test that form:\n{}", shapes.join("\n")));
        }
    }
    let sass = dir.join(format!("{name}.sass"));
    std::fs::write(&sass, &original).map_err(|e| e.to_string())?;
    let lift = |mode: &str, strict: bool| -> Result<(Value, PathBuf), String> {
        let recovered = dir.join(format!("{name}.{mode}.recovered.ptx"));
        let report = dir.join(format!("{name}.{mode}.json"));
        let mut command = Command::new(lifter);
        command.env_remove("HBFSIM_SASS_LIFTER_STRICT")
            .args(["--kernel", "k", "--sm", "sm_120", "--input"]).arg(&sass)
            .arg("--ptxas").arg(ptxas)
            .arg("--ptx-out").arg(&recovered).arg("--diagnostics-out").arg(&report);
        if strict { command.arg("--strict"); }
        command.output().map_err(|e| format!("run lifter: {e}"))?;
        let report: Value = serde_json::from_str(&std::fs::read_to_string(&report).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        Ok((report, recovered))
    };
    let diagnostics = |report: &Value| -> Vec<String> {
        report["upstream_diagnostics"].as_array().into_iter().flatten()
            .map(|d| format!("{} ({})", d["instruction_text"].as_str().unwrap_or(""), d["message"].as_str().unwrap_or("")))
            .collect()
    };
    if let Rejected(row, best_effort) = expect {
        let (report, _) = lift("strict", true)?;
        let status = report["status"].as_str().unwrap_or("");
        if status != "REJECTED" {
            return Err(format!("--strict: expected rejection of {row:?}, lifter status {status}"));
        }
        if !diagnostics(&report).iter().any(|d| shape(d).contains(row)) {
            return Err(format!("--strict: rejected, but no diagnostic names {row:?}: {:?} {}", diagnostics(&report), report["reasons"]));
        }
        let (report, _) = lift("best", false)?;
        let status = report["status"].as_str().unwrap_or("");
        let approximation = report["approximations"].as_array().into_iter().flatten()
            .find(|a| a["instruction_text"].as_str().is_some_and(|t| shape(t).contains(row)));
        let reasons = report["reasons"].to_string();
        return match best_effort {
            Approx(kind) => match approximation {
                _ if status != "RECOVERED_APPROXIMATE" || report["ptxas"]["status"] != "PASSED" =>
                    Err(format!("best effort: expected RECOVERED_APPROXIMATE with ptxas PASSED, got {status} {} {reasons}", report["ptxas"])),
                None => Err(format!("best effort: no approximation names {row:?}: {}", report["approximations"])),
                Some(a) if a["kind"] != *kind => Err(format!("best effort: {row:?} kind {} (what: {}), expected {kind}", a["kind"], a["what"])),
                Some(_) => Ok(()),
            },
            PtxasFails => if status == "REJECTED" && report["ptxas"]["status"] == "FAILED" && approximation.is_some() { Ok(()) } else {
                Err(format!("best effort: expected an approximation that ptxas rejects, got {status} {} {reasons}", report["ptxas"]))
            },
            NoLowering => if status == "REJECTED" && diagnostics(&report).iter().any(|d| shape(d).contains(row)) { Ok(()) } else {
                Err(format!("best effort: expected no lowering for {row:?}, got {status}: {:?} {reasons}", diagnostics(&report)))
            },
        };
    }
    let (report, recovered) = lift("best", false)?;
    let status = report["status"].as_str().unwrap_or("");
    let diagnostics = diagnostics(&report);
    let approximations = report["approximations"].as_array().map_or(0, Vec::len);
    match expect {
        Rejected(..) => unreachable!(),
        Exact(_) => {
            if status != "RECOVERED_EXACT" || approximations != 0 || report["ptxas"]["status"] != "PASSED" {
                return Err(format!("not recovered exactly: {status} {} {diagnostics:?} {} {}", report["reasons"], report["approximations"], report["ptxas"]));
            }
            let again = listing(ptxas, cuobjdump, &recovered, &dir.join(format!("{name}.recovered.cubin")))?;
            let (a, b) = (value_numbered(&original_rows), value_numbered(&rows(&again)));
            if a != b {
                return Err(format!("re-assembled SASS differs:\n  original:  {}\n  recovered: {}", a.join(" | "), b.join(" | ")));
            }
            Ok(())
        }
        Equivalent(_, _) => {
            if status != "RECOVERED_EXACT" || approximations != 0 {
                return Err(format!("not recovered exactly: {status} {} {diagnostics:?} {}", report["reasons"], report["approximations"]));
            }
            let again = listing(ptxas, cuobjdump, &recovered, &dir.join(format!("{name}.recovered.cubin")))?;
            let opcodes = |rows: &[String]| rows.iter().map(|r| r.split_whitespace().find(|t| !t.starts_with('@')).unwrap_or("").to_string()).collect::<Vec<_>>();
            let (a, b) = (rows(&original), rows(&again));
            if opcodes(&a) != opcodes(&b) {
                return Err(format!("re-assembled opcodes differ:
  original:  {}
  recovered: {}", canonical(&a).join(" | "), canonical(&b).join(" | ")));
            }
            Ok(())
        }
    }
}

#[test]
fn lifted_ptx_reassembles_to_the_same_sass_or_is_rejected() {
    let (ptxas, cuobjdump) = tools();
    let dir = tempfile::tempdir().expect("temporary directory");
    let all = cases();
    // ptxas and cuobjdump dominate the run time; spread the cases over threads.
    let workers = std::thread::available_parallelism().map(|n| n.get().min(16)).unwrap_or(4);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failures = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((name, body, expect)) = all.get(i) else { break };
                if let Err(e) = run_case(dir.path(), &ptxas, &cuobjdump, name, body, expect) {
                    failures.lock().unwrap().push(format!("{name}: {e}"));
                }
            });
        }
    });
    let mut failures = failures.into_inner().unwrap();
    failures.sort();
    assert!(failures.is_empty(), "{} of {} cases failed:\n{}", failures.len(), all.len(), failures.join("\n"));
}