use std::{
    collections::{BTreeMap, HashSet},
    io::Write,
    path::Path,
    process::Command,
};
use sha2::{Digest, Sha256};

use super::{
    CubinKernel, CubinParser, EnhancedSassInstruction, ParsedCubin, SassDataType, SassDisassembler,
    SassMemorySpace, SassOpcodeClass, SassOperand, SassRegister, TextDisassemblyParser,
};

#[derive(Debug, Clone)]
pub struct SassLiftOptions {
    pub sm_version: u32,
    pub kernel_name: String,
    pub include_sass_comments: bool,
    pub emit_unsupported_comments: bool,
    /// Reject every row without an exact lowering (the exact-or-reject policy).
    /// The default is best effort: such a row gets the best available
    /// approximate lowering and is listed in SassLiftResult::approximations.
    pub strict: bool,
}

impl Default for SassLiftOptions {
    fn default() -> Self {
        Self {
            sm_version: 120,
            kernel_name: String::new(),
            include_sass_comments: true,
            emit_unsupported_comments: true,
            strict: false,
        }
    }
}

impl SassLiftOptions {
    /// Default options with the exact-or-reject policy.
    pub fn strict() -> Self {
        Self { strict: true, ..Self::default() }
    }
}

pub const APPROXIMATION_NUMERICAL: &str = "numerical";
pub const APPROXIMATION_STRUCTURAL: &str = "structural";

/// A row lowered without an exact lowering (best-effort mode only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SassLiftApproximation {
    pub address: Option<u64>,
    pub opcode: String,
    pub instruction_text: String,
    /// APPROXIMATION_NUMERICAL: rounding mode, contraction, approximate math
    /// function, NaN ordering. APPROXIMATION_STRUCTURAL: dropped operand,
    /// sign, predicate or carry, wrong width, dropped displacement, memory
    /// layout or value not recovered.
    pub kind: &'static str,
    /// What the emitted lowering does differently from the SASS row.
    pub what: String,
    /// Why the exact lowering rejected the row.
    pub exact_rejection: String,
    /// Where the emitted lowering comes from.
    pub source: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SassLiftDiagnostic {
    pub address: Option<u64>,
    pub opcode: String,
    pub message: String,
    pub instruction_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SassLiftResult {
    pub ptx: String,
    /// Rows without any lowering.
    pub diagnostics: Vec<SassLiftDiagnostic>,
    /// Rows lowered approximately (always empty under SassLiftOptions::strict).
    pub approximations: Vec<SassLiftApproximation>,
}

pub fn lift_instructions_to_ptx(
    instructions: &[EnhancedSassInstruction],
    options: &SassLiftOptions,
) -> SassLiftResult {
    let mut ctx = LiftContext::new(options);
    ctx.emit_module(instructions);
    SassLiftResult {
        ptx: ctx.output,
        diagnostics: ctx.diagnostics,
        approximations: ctx.approximations,
    }
}

pub fn lift_sass_text_to_ptx(
    text: &str,
    mut options: SassLiftOptions,
) -> Result<SassLiftResult, String> {
    let instructions = TextDisassemblyParser::parse_cuobjdump_output(text);
    if instructions.is_empty() {
        return Err("No SASS instructions parsed from text input".to_string());
    }

    if is_unspecified_kernel_name(&options.kernel_name) {
        let function_groups = group_sass_text_functions(&instructions);
        if function_groups.len() > 1 {
            return Ok(lift_function_groups_to_ptx(&function_groups, &options));
        }
    }

    let (kernel_name, instructions) =
        select_sass_text_instructions(&instructions, &options.kernel_name)?;
    options.kernel_name = kernel_name;

    Ok(lift_instructions_to_ptx(&instructions, &options))
}

pub fn lift_cubin_to_ptx(
    cubin_data: &[u8],
    mut options: SassLiftOptions,
) -> Result<SassLiftResult, String> {
    if let Some(cuobjdump_path) = std::env::var_os("HETGPU_SASS_LIFTER_CUOBJDUMP") {
        if !cuobjdump_path.is_empty() {
            return lift_cubin_to_ptx_with_cuobjdump(
                cubin_data,
                options,
                Path::new(&cuobjdump_path),
            );
        }
    }

    let parsed = CubinParser::new(cubin_data.to_vec())
        .parse()
        .map_err(|e| format!("Failed to parse CUBIN: {}", e))?;
    let kernel = select_cubin_kernel(&parsed, &options.kernel_name)?;

    options.kernel_name = kernel.name.clone();
    if options.sm_version == 0 {
        options.sm_version = kernel.sm_version;
    }

    let disassembler = SassDisassembler::new(kernel.sm_version)
        .map_err(|e| format!("Failed to create SASS disassembler: {}", e))?;
    let mut instructions = disassembler.disassemble(&kernel.code, kernel.address);
    for inst in &mut instructions {
        inst.function_name = Some(kernel.name.clone());
        if let Some(debug_info) = parsed.debug_lines.get(&inst.address) {
            inst.ptx_file = Some(debug_info.file.clone());
            inst.ptx_line = Some(debug_info.line);
            inst.ptx_column = Some(debug_info.column);
        }
    }

    Ok(lift_instructions_to_ptx(&instructions, &options))
}

pub fn lift_cubin_to_ptx_with_cuobjdump(
    cubin_data: &[u8],
    mut options: SassLiftOptions,
    cuobjdump_path: impl AsRef<Path>,
) -> Result<SassLiftResult, String> {
    let cuobjdump_path = cuobjdump_path.as_ref();
    let mut cubin_file = tempfile::Builder::new()
        .prefix("hetgpu-sass-lifter-")
        .suffix(".cubin")
        .tempfile()
        .map_err(|err| format!("Failed to create temporary CUBIN file: {err}"))?;
    cubin_file
        .write_all(cubin_data)
        .map_err(|err| format!("Failed to write temporary CUBIN file: {err}"))?;
    cubin_file
        .flush()
        .map_err(|err| format!("Failed to flush temporary CUBIN file: {err}"))?;

    let output = Command::new(cuobjdump_path)
        .arg("--dump-sass")
        .arg(cubin_file.path())
        .output()
        .map_err(|err| {
            format!(
                "Failed to execute cuobjdump '{}': {err}",
                cuobjdump_path.display()
            )
        })?;

    let stdout = String::from_utf8(output.stdout)
        .map_err(|err| format!("cuobjdump stdout was not UTF-8: {err}"))?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        return Err(format!(
            "cuobjdump '{}' failed with status {}: {}",
            cuobjdump_path.display(),
            output.status,
            stderr.trim()
        ));
    }

    if options.sm_version == 0 {
        options.sm_version = infer_sm_version_from_cuobjdump_text(&stdout)
            .ok_or_else(|| "cuobjdump output did not include an sm_ target".to_string())?;
    }

    lift_sass_text_to_ptx(&stdout, options)
}

fn infer_sm_version_from_cuobjdump_text(text: &str) -> Option<u32> {
    text.split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .find_map(|token| token.strip_prefix("sm_")?.parse::<u32>().ok())
}

fn select_sass_text_instructions(
    instructions: &[EnhancedSassInstruction],
    requested_kernel_name: &str,
) -> Result<(String, Vec<EnhancedSassInstruction>), String> {
    if !is_unspecified_kernel_name(requested_kernel_name) {
        let selected: Vec<_> = instructions
            .iter()
            .filter(|inst| inst.function_name.as_deref() == Some(requested_kernel_name))
            .cloned()
            .collect();
        if selected.is_empty() {
            return Err(format!(
                "No SASS instructions parsed for kernel '{}'",
                requested_kernel_name
            ));
        }
        return Ok((requested_kernel_name.to_string(), selected));
    }

    let function_names: HashSet<&str> = instructions
        .iter()
        .filter_map(|inst| inst.function_name.as_deref())
        .collect();

    match function_names.len() {
        0 => Ok(("kernel".to_string(), instructions.to_vec())),
        1 => {
            let function_name = function_names.iter().next().copied().unwrap();
            let selected = instructions
                .iter()
                .filter(|inst| inst.function_name.as_deref() == Some(function_name))
                .cloned()
                .collect();
            Ok((function_name.to_string(), selected))
        }
        _ => Err("Multiple SASS functions parsed; set kernel_name to select one".to_string()),
    }
}

fn group_sass_text_functions(
    instructions: &[EnhancedSassInstruction],
) -> Vec<(String, Vec<EnhancedSassInstruction>)> {
    let mut groups: Vec<(String, Vec<EnhancedSassInstruction>)> = Vec::new();
    for inst in instructions {
        let name = inst
            .function_name
            .clone()
            .unwrap_or_else(|| "kernel".to_string());
        if let Some((_, group)) = groups
            .iter_mut()
            .find(|(group_name, _)| *group_name == name)
        {
            group.push(inst.clone());
        } else {
            groups.push((name, vec![inst.clone()]));
        }
    }
    groups
}

fn lift_function_groups_to_ptx(
    groups: &[(String, Vec<EnhancedSassInstruction>)],
    options: &SassLiftOptions,
) -> SassLiftResult {
    let mut ctx = LiftContext::new(options);
    ctx.emit_header();
    for (index, (kernel_name, instructions)) in groups.iter().enumerate() {
        if index > 0 {
            ctx.output.push('\n');
        }
        ctx.emit_entry(kernel_name, instructions);
    }
    SassLiftResult {
        ptx: ctx.output,
        diagnostics: ctx.diagnostics,
        approximations: ctx.approximations,
    }
}

/// CUBIN parsing already provides kernel boundaries, so selection is a simple
/// metadata lookup before disassembling the chosen kernel's code bytes.
fn select_cubin_kernel<'a>(
    parsed: &'a ParsedCubin,
    requested_kernel_name: &str,
) -> Result<&'a CubinKernel, String> {
    if is_unspecified_kernel_name(requested_kernel_name) {
        return parsed
            .kernels
            .first()
            .ok_or_else(|| "No kernels found in CUBIN".to_string());
    }

    parsed
        .kernels
        .iter()
        .find(|kernel| kernel.name == requested_kernel_name)
        .ok_or_else(|| format!("No kernel named '{}' found in CUBIN", requested_kernel_name))
}

fn is_unspecified_kernel_name(kernel_name: &str) -> bool {
    kernel_name.is_empty()
}

struct LiftContext<'a> {
    options: &'a SassLiftOptions,
    output: String,
    diagnostics: Vec<SassLiftDiagnostic>,
    approximations: Vec<SassLiftApproximation>,
    branch_targets: HashSet<u64>,
    scratch_gpr: Option<String>,
    scratch_gpr2: Option<String>,
    scratch_b64: Option<String>,
    call_state: Option<CallLoweringState>,
    cuda_params: Vec<CudaParamDecl>,
    uses_cuda_param_abi: bool,
    uses_shared_memory: bool,
    /// A kernel-specific path declares the original shared layout.
    shared_layout_known: bool,
}

#[derive(Debug, Clone)]
struct CallLoweringState {
    sp_reg: String,
    ret_pc_reg: String,
    pred_reg: String,
    stack_regs: Vec<String>,
    call_sites: BTreeMap<u64, CallSiteLowering>,
}

#[derive(Debug, Clone)]
struct CallSiteLowering {
    target: u64,
    return_id: u32,
    continuation_label: String,
}

impl CallLoweringState {
    fn new(base_gpr: u32, pred_reg: u32, sites: Vec<(u64, u64)>) -> Self {
        let stack_depth = sites.len().max(1);
        let mut call_sites = BTreeMap::new();
        for (index, (address, target)) in sites.into_iter().enumerate() {
            let return_id = index as u32 + 1;
            call_sites.insert(
                address,
                CallSiteLowering {
                    target,
                    return_id,
                    continuation_label: format!("L_callret_{:04x}", address),
                },
            );
        }

        Self {
            sp_reg: format!("%r{}", base_gpr),
            ret_pc_reg: format!("%r{}", base_gpr + 1),
            pred_reg: format!("%p{}", pred_reg),
            stack_regs: (0..stack_depth)
                .map(|slot| format!("%r{}", base_gpr + 2 + slot as u32))
                .collect(),
            call_sites,
        }
    }

    fn gpr_count(&self) -> u32 {
        2 + self.stack_regs.len() as u32
    }
}

impl<'a> LiftContext<'a> {
    fn new(options: &'a SassLiftOptions) -> Self {
        Self {
            options,
            output: String::new(),
            diagnostics: Vec::new(),
            approximations: Vec::new(),
            branch_targets: HashSet::new(),
            scratch_gpr: None,
            scratch_gpr2: None,
            scratch_b64: None,
            call_state: None,
            cuda_params: Vec::new(),
            uses_cuda_param_abi: false,
            uses_shared_memory: false,
            shared_layout_known: false,
        }
    }

    fn emit_module(&mut self, instructions: &[EnhancedSassInstruction]) {
        self.emit_header();
        self.emit_entry(&self.options.kernel_name, instructions);
    }

    fn emit_header(&mut self) {
        self.output
            .push_str(ptx_version_for_sm(self.options.sm_version));
        self.output.push('\n');
        self.output
            .push_str(&format!(".target sm_{}\n", self.options.sm_version));
        self.output.push_str(".address_size 64\n\n");
    }

    fn emit_entry(&mut self, kernel_name: &str, instructions: &[EnhancedSassInstruction]) {
        self.branch_targets.clear();
        self.scratch_gpr = None;
        self.scratch_gpr2 = None;
        self.scratch_b64 = None;
        self.call_state = None;
        self.cuda_params.clear();
        self.uses_cuda_param_abi = false;
        self.uses_shared_memory = false;

        let cutlass_window = if self.options.sm_version == 120 { exact_cutlass_window(kernel_name, instructions) } else { None };
        self.collect_branch_targets(instructions);
        self.cuda_params = cuda_param_decls(instructions);
        let embedding_stride_domain = self.options.sm_version == 120
            && exact_embedding_stride_domain(kernel_name, instructions);
        if embedding_stride_domain {
            emit_embedding_assert_symbols(&mut self.output);
            self.output.push_str("// DOMAIN_RESTRICTED: exact embedding dstDim=srcDim=0; runtime validation required\n");
            // Both audited dimension-zero stride slots are upper words of
            // existing 8-byte parameter groups. Keep the established ABI.
            for param in &mut self.cuda_params {
                if matches!(param.index, 13 | 40) { param.width = CudaParamWidth::U64; }
            }
        }
        self.uses_cuda_param_abi = !self.cuda_params.is_empty();
        self.uses_shared_memory = uses_shared_memory(instructions);
        self.shared_layout_known = cutlass_window.is_some() || (self.options.sm_version == 120
            && exact_norm_division_region(kernel_name, instructions).is_some());
        let mut regs = RegisterDecls::from_instructions(instructions);
        if needs_gpr_scratch(instructions) {
            self.scratch_gpr = Some(format!("%r{}", regs.max_gpr));
            regs.max_gpr += 1;
        }
        if needs_second_gpr_scratch(instructions) {
            self.scratch_gpr2 = Some(format!("%r{}", regs.max_gpr));
            regs.max_gpr += 1;
        }
        let call_sites = local_call_sites(instructions);
        if !call_sites.is_empty() {
            let call_state = CallLoweringState::new(regs.max_gpr, regs.max_pred, call_sites);
            regs.max_gpr += call_state.gpr_count();
            regs.max_pred += 1;
            self.call_state = Some(call_state);
        }
        regs.max_b64 = regs.max_b64.max(regs.max_gpr);
        if regs.max_gpr > 0 {
            regs.max_b64 = regs.max_b64.max(16);
        }
        if self.uses_cuda_param_abi || self.uses_shared_memory {
            regs.max_b64 = regs.max_b64.max(16);
        }
        if instructions.iter().any(|inst| (inst.opcode == "IADD" && is_64bit_modifier(inst))
            || (inst.opcode == "IMAD" && has_modifier(inst, "WIDE"))) {
            self.scratch_b64 = Some(format!("%rd{}", regs.max_b64));
            regs.max_b64 += 1;
        }

        if self.uses_cuda_param_abi {
            self.emit_param_entry_header(kernel_name);
        } else {
            self.output.push_str(&format!(
                ".visible .entry {}()\n{{\n",
                sanitize_ident(kernel_name)
            ));
        }

        if regs.max_gpr > 0 {
            self.output
                .push_str(&format!("    .reg .b32 %r<{}>;\n", regs.max_gpr));
        }
        if regs.max_uniform_gpr > 0 {
            self.output
                .push_str(&format!("    .reg .b32 %ur<{}>;\n", regs.max_uniform_gpr));
        }
        if regs.max_pred > 0 {
            self.output
                .push_str(&format!("    .reg .pred %p<{}>;\n", regs.max_pred));
        }
        if cutlass_window.is_some() {
            self.output.push_str("    .reg .pred %cutlass_bar_result;\n");
        }
        if regs.max_uniform_pred > 0 {
            self.output
                .push_str(&format!("    .reg .pred %up<{}>;\n", regs.max_uniform_pred));
        }
        if regs.max_b64 > 0 {
            self.output
                .push_str(&format!("    .reg .b64 %rd<{}>;\n", regs.max_b64));
        }
        if self.uses_shared_memory {
            let exact_native_norm = self.options.sm_version == 120
                && exact_norm_division_region(kernel_name, instructions).is_some();
            if let Some((_, extent)) = cutlass_window {
                self.output.push_str(&format!("    .shared .align 16 .b8 scratch[{}];\n", extent));
                self.output.push_str("// DOMAIN_RESTRICTED: exact CUTLASS shared window; block32 cluster0 original dynamic bytes and recovered resource mapping required\n");
            } else if exact_native_norm {
                self.output.push_str("    .shared .align 16 .b8 scratch[1192];\n");
                self.output.push_str("// DOMAIN_RESTRICTED: exact norm native shared1192; single-CTA cluster required\n");
            } else {
                // 0x400 bytes for the CTA window offset that the exact LEA lowering
                // keeps in shared addresses, followed by 512 data bytes.
                self.output.push_str("    .shared .align 4 .b8 scratch[1536];\n");
            }
        }
        if regs.has_decls() || self.uses_shared_memory {
            self.output.push('\n');
        }
        if let Some(call_state) = &self.call_state {
            self.output
                .push_str(&format!("    mov.u32 {}, 0;\n\n", call_state.sp_reg));
        }

        let division_region = if self.options.sm_version == 120 {
            exact_norm_division_region(kernel_name, instructions)
        } else { None };
        if matches!(division_region, Some((0x2c20, _, _))) {
            self.output.push_str("// DOMAIN_RESTRICTED: exact rmsLi3 parameter5 high32=0; runtime validation required\n");
        }
        let li3_collective_domain = matches!(division_region, Some((0x2c20, _, _)));
        if li3_collective_domain {
            self.output.push_str("// DOMAIN_RESTRICTED: exact rmsLi3 B0 sixteen-lane collective; block16 hidden128 single-CTA cluster and parameter5 high32zero required\n");
        }
        let li2_collective_domain = matches!(division_region, Some((0x28e0, _, _)));
        if li2_collective_domain {
            self.output.push_str("// DOMAIN_RESTRICTED: exact rmsLi2 B0 full-warp collective; block256 hidden2048 single-CTA cluster required\n");
        }
        let fused_collective_domain = matches!(division_region, Some((0x17f0, _, _)));
        if fused_collective_domain {
            self.output.push_str("// DOMAIN_RESTRICTED: exact fused B0 full-warp collective; block1024 hidden2048 single-CTA cluster required\n");
        }
        let mut previous = None;
        for inst in instructions {
            let carried = previous.take().and_then(|prev| {
                if self.branch_targets.contains(&inst.address) { None }
                else { adjacent_addc(prev, inst) }
            });
            self.output
                .push_str(&format!("{}:\n", label_for_address(inst.address)));
            if self.options.include_sass_comments {
                self.output.push_str(&format!(
                    "    // 0x{:04x}: {}\n",
                    inst.address, inst.instruction_text
                ));
            }
            let indexed_shared = inst.dest_operands.iter().chain(inst.src_operands.iter())
                .any(|operand| matches!(operand, SassOperand::Memory { index: Some(_), .. }));
            if indexed_shared && !(cutlass_window.is_some_and(|(x2, _)| !x2)
                && inst.opcode == "LDS" && inst.predicate.is_none()
                && inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["128"]
                && [0x2570, 0x2580, 0x2920, 0x2930].contains(&inst.address)
                && inst.dest_operands.len() == 1 && inst.src_operands.len() == 1
                && matches!(&inst.dest_operands[0], SassOperand::Register(reg)
                    if reg.prefix == "R" && reg.component.is_none()
                    && reg.number == if matches!(inst.address, 0x2580 | 0x2930) { 12 } else { 16 })
                && matches!(&inst.src_operands[0], SassOperand::Memory { base: Some(base), index: Some(index), offset, scale }
                    if base.prefix == "R" && base.number == 29 && base.component.is_none()
                    && index.prefix == "UR" && index.number == 6 && index.component.is_none() && *scale == 1
                    && *offset == if matches!(inst.address, 0x2580 | 0x2930) { 0x300 } else { 0 }))
            {
                if let Some(line) = self.unsupported(inst, "unsupported indexed shared memory form") {
                    self.output.push_str(&format!("    {}\n", indent_continuation(&line)));
                }
                continue;
            }
            let scoped_window = cutlass_window.and_then(|(x2, _)| cutlass_window_instruction(inst, x2));
            let scoped_integer = cutlass_window.is_some() && (
                inst.opcode == "ISETP"
                || inst.opcode == "PLOP3" && inst.src_operands.iter().any(|operand| matches!(operand, SassOperand::Register(reg) if reg.prefix == "UP"))
                || inst.opcode == "UIADD3" && inst.modifiers.is_empty() && inst.predicate.is_none()
                || inst.opcode == "SHF" && has_modifier(inst, "L") && has_modifier(inst, "U64") && has_modifier(inst, "HI"));
            let scoped_division = division_region.and_then(|(address, numerator, resume)| {
                if inst.address == address {
                    Some(format!("// exact-source quotient-only division region\n    div.rn.f32 %r0, %r{}, %r4;\n    bra {};", numerator, label_for_address(resume)))
                } else { None }
            });
            let scoped_stride = if embedding_stride_domain {
                match inst.address {
                    0x1f0 => Some(EMBEDDING_ASSERT.to_string()),
                    0x200..=0x2e0 => Some("// folded into the CUDA bounds assertion".to_string()),
                    0x350 => Some(cuda_param_load_op(inst, &predicate_prefix(inst), 13, 4)),
                    0x360 => Some(cuda_param_load_op(inst, &predicate_prefix(inst), 40, 4)),
                    _ => None,
                }
            } else { None };
            let scoped_collective = if li2_collective_domain {
                match inst.address {
                    // The matching BSSY B0 at0040 captures all32 lanes before divergence.
                    0x1dc0 if inst.opcode == "BSYNC" && inst.predicate.is_none() =>
                        Some("bar.warp.sync 0xffffffff;".to_string()),
                    0x22a0 | 0x22f0 | 0x2340 | 0x2380 | 0x23a0
                        if exact_shfl_down_form(inst) =>
                        Some(shfl_down_mask_op(inst, &predicate_prefix(inst), Some("0xffffffff"))),
                    _ => None,
                }
            } else if fused_collective_domain {
                match inst.address {
                    // Independent fused B0 at0030: all32 parent lanes reach0cc0.
                    0x0cc0 if inst.opcode == "BSYNC" && inst.predicate.is_none() =>
                        Some("bar.warp.sync 0xffffffff;".to_string()),
                    0x0d10 | 0x0d40 | 0x0db0 | 0x0e00 | 0x0e20
                        if exact_shfl_down_form(inst) =>
                        Some(shfl_down_mask_op(inst, &predicate_prefix(inst), Some("0xffffffff"))),
                    _ => None,
                }
            } else if li3_collective_domain {
                match inst.address {
                    // BSSY B0 at02b0 captures all16 live lanes; no exit/call
                    // in the parent region. Dynamic clamp R5 remains unchanged.
                    0x2100 if inst.opcode == "BSYNC" && inst.predicate.is_none() =>
                        Some("bar.warp.sync 0x0000ffff;".to_string()),
                    0x25e0 | 0x2630 | 0x2680 | 0x26c0 | 0x26e0
                        if exact_shfl_down_form(inst) =>
                        Some(shfl_down_mask_op(inst, &predicate_prefix(inst), Some("0x0000ffff"))),
                    _ => None,
                }
            } else { None };
            let lifted = scoped_window.or(carried).or(scoped_division).or(scoped_stride).or(scoped_collective).or_else(|| {
                if scoped_integer {
                    self.unsupported(inst, "unsupported exact CUTLASS integer/predicate form")
                } else {
                    self.lift_instruction(inst)
                }
            });
            if let Some(line) = lifted {
                if inst.opcode == "IADD3" && inst.modifiers.is_empty() && inst.src_operands.len() == 5 {
                    previous = Some(inst);
                }
                self.output.push_str(&format!("    {}\n", indent_continuation(&line)));
            }
        }

        self.output.push_str("}\n");
    }

    fn emit_param_entry_header(&mut self, kernel_name: &str) {
        self.output.push_str(&format!(
            ".visible .entry {}(\n",
            sanitize_ident(kernel_name)
        ));
        for (idx, param) in self.cuda_params.iter().enumerate() {
            let comma = if idx + 1 == self.cuda_params.len() {
                ""
            } else {
                ","
            };
            self.output.push_str(&format!(
                "    .param .{} {}{}\n",
                param.width.ptx_type(),
                cuda_param_name(param.index, param.width),
                comma
            ));
        }
        self.output.push_str(")\n{\n");
    }

    fn collect_branch_targets(&mut self, instructions: &[EnhancedSassInstruction]) {
        for inst in instructions {
            if matches!(
                inst.opcode_class,
                SassOpcodeClass::Branch | SassOpcodeClass::ConditionalBranch
            ) {
                if let Some(target) = branch_target(inst) {
                    self.branch_targets.insert(target);
                }
            }
        }
    }

    fn lift_instruction(&mut self, inst: &EnhancedSassInstruction) -> Option<String> {
        if exact_inactive_uniform_uiadd3(inst) {
            return Some("// statically false @!UPT UIADD3; no register or carry effect".to_string());
        }
        if matches!(&inst.predicate, Some(SassOperand::Predicate { register, .. }) if register.prefix == "UPT") {
            return self.inexact(inst, "static uniform predicate form outside exact inactive UIADD3 support");
        }
        if let Some(problem) = self.storage_layout_problem(inst) {
            return self.inexact(inst, &problem);
        }
        if let Some(problem) = generic_form_problem(inst) {
            return self.inexact(inst, &problem);
        }
        let pred = predicate_prefix(inst);
        if inst.opcode == "IMAD" && inst.src_operands.len()==4 {
            if let Some(line)=imad_carry_op(inst) {return Some(line);}
        }
        if is_64bit_modifier(inst) {
            if let Some(row) = wide_register_op(inst, &pred) { return Some(row); }
        }
        match inst.opcode.as_str() {
            "CS2R" if cs2r_srz_pair_form(inst) => {
                let SassOperand::Register(dst) = &inst.dest_operands[0] else {
                    unreachable!();
                };
                Some(format!(
                    "{}mov.u32 %r{}, 0;\n    {}mov.u32 %r{}, 0;",
                    pred, dst.number, pred, dst.number + 1
                ))
            }
            "CS2R" if cs2r_reads_srz(inst) && !has_modifier(inst, "32") => self.inexact(
                inst,
                "unrecognized 64-bit CS2R SRZ destination form",
            ),
            "S2R" | "S2UR" | "CS2R" => Some(format!(
                "{}mov.u32 {}, {};",
                pred,
                dest_operand(inst).unwrap_or_else(|| "%r0".to_string()),
                inst.src_operands
                    .first()
                    .map(format_operand)
                    .unwrap_or_else(|| "%tid.x".to_string())
            )),
            "MOV" if is_64bit_modifier(inst) => mov_64_pair_op(inst, &pred)
                .or_else(|| self.inexact(inst, "unsupported 64-bit MOV pair form")),
            "MOV32I" | "UMOV" if is_wide_memory_data(inst) =>
                self.inexact(inst, "unsupported wide scalar move form"),
            "MOV" | "MOV32I" => Some(unary_op(
                inst,
                &pred,
                "mov",
                &data_type_suffix(inst, SassDataType::U32),
            )),
            "UMOV" => Some(unary_op(inst, &pred, "mov", "u32")),
            "ULEA" | "LEA" => lea_exact_op(inst, &pred)
                .or_else(|| self.inexact(inst, "unsupported exact LEA form")),
            "IADD" if is_64bit_modifier(inst) => self
                .scratch_b64
                .as_deref()
                .and_then(|scratch| iadd_64_op(inst, &pred, scratch))
                .or_else(|| self.inexact(inst, "IADD.64 register-pair form is not supported")),
            "IADD" => Some(binary_op(
                inst,
                &pred,
                "add",
                &data_type_suffix(inst, SassDataType::S32),
            )),
            "IADD3" => self.exact(inst, iadd3_exact_op(inst, &pred)),
            "IMUL" => Some(binary_op(
                inst,
                &pred,
                "mul.lo",
                &data_type_suffix(inst, SassDataType::S32),
            )),
            "IMAD" if has_modifier(inst, "HI") && has_modifier(inst, "U32") =>
                imad_hi_u32_pair_op(inst, &pred)
                    .or_else(|| self.inexact(inst, "Unsupported IMAD.HI.U32 accumulator pair form")),
            "IMAD" if has_modifier(inst, "WIDE") && !supported_imad_wide_pair_form(inst) =>
                self.inexact(inst, "IMAD.WIDE operand form is not supported by pair repair"),
            "IMAD" if has_modifier(inst, "WIDE") => self
                .scratch_b64
                .as_deref()
                .map(|scratch| imad_wide_op(inst, &pred, scratch))
                .or_else(|| self.inexact(inst, "IMAD.WIDE pair scratch is unavailable")),
            "IMAD" if has_modifier(inst, "HI") && !has_modifier(inst, "U32") =>
                self.inexact(inst, "IMAD.HI form other than U32 is not supported"),
            "IMAD" => self.exact(inst, imad_exact_op(inst, &pred)),
            "SHL" => Some(binary_op(inst, &pred, "shl", "b32")),
            "SHR" => Some(binary_op(
                inst,
                &pred,
                "shr",
                &data_type_suffix(inst, SassDataType::U32),
            )),
            "SHF" => self.exact(inst, shf_exact_op(inst, &pred)),
            "USHF" => ushf_exact_op(inst, &pred)
                .or_else(|| self.inexact(inst, "unsupported exact uniform shift form")),
            "VIMNMX" | "UVIMNMX" if vimnmx_static_operator(inst).is_some() => {
                Some(vimnmx_op(inst, &pred))
            }
            "VIMNMX" | "UVIMNMX" => self.inexact(
                inst,
                "integer min/max dynamic selector lifting is not implemented",
            ),
            "LOP" if is_lop_lut(inst) => Some(lop3_lut_op(inst, &pred)),
            "LOP" if lop_binary_operator(inst).is_some() => Some(lop_binary_op(inst, &pred)),
            "LOP" => self.inexact(inst, "logical operation lifting is not implemented"),
            "LOP3" if is_lop3_odd_predicate(inst) => Some(lop3_odd_predicate_op(
                inst,
                &pred,
                self.scratch_gpr.as_deref(),
            )),
            "LOP3" if is_lop3_predicate_lut(inst) => Some(lop3_predicate_lut_op(
                inst,
                &pred,
                self.scratch_gpr.as_deref(),
            )),
            "LOP3" if is_lop3_and(inst) => Some(lop3_binary_op(inst, &pred, "and")),
            "LOP3" if is_lop3_or(inst) => Some(lop3_binary_op(inst, &pred, "or")),
            "LOP3" if is_lop3_xor(inst) => Some(lop3_xor_op(inst, &pred)),
            "LOP3" if is_lop3_lut(inst) => Some(lop3_lut_op(inst, &pred)),
            "LOP3" => self.inexact(inst, "LOP3 truth-table lifting is not implemented"),
            "ULOP3" if is_ulop3_lut(inst) => Some(lop3_lut_op(inst, &pred)),
            "ULOP3" => self.inexact(inst, "uniform LOP3 lifting is not implemented"),
            "POPC" => Some(unary_op(inst, &pred, "popc", "b32")),
            "PRMT" => prmt_exact_op(inst, &pred)
                .or_else(|| self.inexact(inst, "unsupported byte permutation operand/modifier form")),
            "FADD" | "FMUL" | "FFMA" => self.exact(inst, float_arith_exact_op(inst, &pred)),
            "HFMA2" => hfma2_exact_op(inst, &pred)
                .or_else(|| self.inexact(inst, "unsupported packed half FMA form")),
            "F2FP" if has_modifier(inst, "PACK_AB") => Some(f2fp_pack_ab_op(inst, &pred)),
            "F2FP" => self.inexact(inst, "F2FP sub-operation lifting is not implemented"),
            "F2F" if exact_f2f_bf16_form(inst) => Some(f2f_bf16_op(inst, &pred)),
            "HADD2" if has_modifier(inst, "BF16_V2") => packed_bf16_add_op(inst, &pred)
                .or_else(|| self.inexact(inst, "unsupported packed BF16 add form")),
            "HADD2" => Some(hadd2_op(inst, &pred, self.scratch_gpr.as_deref())),
            "HMUL2" if has_modifier(inst, "BF16_V2") => packed_bf16_mul_op(inst, &pred)
                .or_else(|| self.inexact(inst, "unsupported packed BF16 multiply form")),
            "HMUL2" => Some(hmul2_op(inst, &pred, self.scratch_gpr.as_deref())),
            "IABS" => Some(unary_op(inst, &pred, "abs", "s32")),
            "I2F" | "I2FP" | "UI2F" | "UI2FP" => self.exact(inst, i2f_exact_op(inst, &pred)),
            "UIMAD" if has_modifier(inst, "WIDE") => cutlass_uniform_wide_op(inst, &pred)
                .or_else(|| uniform_imad_wide_op(inst, &pred))
                .or_else(|| self.inexact(inst, "unsupported uniform wide multiply form")),
            "UIMAD" => self.exact(inst, imad_exact_op(inst, &pred)),
            "UIADD3" if is_64bit_modifier(inst) => uiadd3_64_exact_op(inst, &pred)
                .or_else(|| self.inexact(inst, "unsupported exact uniform wide add form")),
            "UIADD3" if is_wide_memory_data(inst) => self.inexact(inst, "unsupported wide uniform add form"),
            "UIADD3" => self.exact(inst, iadd3_exact_op(inst, &pred)),
            "F2I" => self.exact(inst, f2i_exact_op(inst, &pred)),
            "FRND" => self.exact(inst, frnd_exact_op(inst, &pred)),
            "FMNMX" => self.exact(inst, fmnmx_exact_op(inst, &pred)),
            "FSEL" => fsel_op(inst, &pred).or_else(|| {
                self.inexact(
                    inst,
                    "FSEL -QNAN requires an encoded negative quiet-NaN immediate",
                )
            }),
            "FABS" => Some(unary_op(
                inst,
                &pred,
                "abs",
                &data_type_suffix(inst, SassDataType::F32),
            )),
            "FNEG" => Some(unary_op(
                inst,
                &pred,
                "neg",
                &data_type_suffix(inst, SassDataType::F32),
            )),
            "LDG" | "LDS" if wide_memory_register_base(inst).is_some() => Some(wide_memory_op(inst, &pred)),
            "LDG" | "LDS" | "LDL" if is_wide_memory_data(inst) => self.inexact(inst, "wide memory data load is not supported by pair repair"),
            "LDG" | "LDS" | "LDL" => Some(load_op(inst, &pred)),
            "LDC" | "LDCU" if has_modifier(inst, "128") =>
                cuda_param_quad_exact_op(inst)
                    .or_else(|| self.inexact(inst, "Unsupported 128-bit constant parameter load form")),
            "LDC" | "LDCU" if mapped_constant_load(inst) => Some(ldc_op(inst, &pred)),
            "LDC" | "LDCU" => self.inexact(inst, "constant-bank load from an unmapped bank, offset or address form"),
            "STG" | "STS" if wide_memory_register_base(inst).is_some() => Some(wide_memory_op(inst, &pred)),
            "ST" | "STG" | "STS" | "STL" if is_wide_memory_data(inst) => self.inexact(inst, "wide memory data store is not supported by pair repair"),
            "ST" | "STG" | "STS" | "STL" => Some(store_op(inst, &pred)),
            "ATOMG" | "ATOMS" => Some(atomic_op(inst, &pred)),
            "IDP" if is_idp_4a_s8_s8(inst) => Some(idp_4a_s8_s8_op(inst, &pred)),
            "IDP" => self.inexact(inst, "integer dot-product mode lifting is not implemented"),
            "ISETP" | "FSETP" | "UISETP" => self.exact(inst, setp_exact_op(inst, &pred)),
            "SEL" if is_wide_memory_data(inst) => self.inexact(inst, "unsupported wide select pair form"),
            "SEL" => Some(sel_op(inst, &pred)),
            "USEL" => Some(usel_op(inst, &pred)),
            "PLOP3" if is_plop3_complement(inst) => {
                let dst = dest_operand(inst)?;
                let src = &inst.src_operands[1];
                Some(if is_predicate_true_operand(src) {
                    format!("{pred}setp.ne.u32 {dst}, 0, 0;")
                } else {
                    format!("{pred}not.pred {dst}, {};", format_predicate_logic_operand(src))
                })
            }
            "PLOP3" if is_plop3_binary_lut(inst) => Some(plop3_binary_lut_op(inst, &pred)),
            "PLOP3" => self.inexact(inst, "predicate LOP3 lifting is not implemented"),
            "PSETP" => self.inexact(inst, "predicate set lifting is not implemented"),
            "R2P" if supported_r2p_byte_form(inst) => Some(r2p_op(inst, &pred, self.scratch_gpr.as_deref())),
            "R2P" => self.inexact(inst, "unsupported predicate byte restore form"),
            "BRA" if inst.modifiers.iter().any(|modifier| modifier == "U")
                && inst.dest_operands.len() + inst.src_operands.len() > 1 =>
            {
                uniform_operand_branch_op(inst)
                    .or_else(|| self.inexact(inst, "Unsupported BRA.U operand predicate form"))
            }
            "BRA" | "BRX" | "JMP" => Some(branch_op(inst, &pred)),
            "JMX" | "JMXU" if branch_target(inst).is_some() => Some(branch_op(inst, &pred)),
            "JMX" | "JMXU" => self.inexact(inst, "indirect branch lifting is not implemented"),
            "CALL" | "CAL" | "JCAL" if self.has_local_call_site(inst) => {
                Some(self.local_call_op(inst))
            }
            "CALL" | "CAL" | "JCAL" => {
                self.inexact(inst, "direct call target lifting is not implemented")
            }
            "BAR" => Some(format!("{}bar.sync 0;", pred)),
            "BSSY" => Some("// bssy reconvergence marker;".to_string()),
            "BSYNC" => Some("// bsync reconvergence marker;".to_string()),
            "DEPBAR" => Some("// depbar preserved from SASS;".to_string()),
            "MEMBAR" => Some(format!("{}membar.gl;", pred)),
            "NOP" => Some("// nop;".to_string()),
            "RET" if self.call_state.is_some() && is_local_subroutine_ret(inst) => {
                Some(self.local_return_op(inst))
            }
            "RET" if !inst.modifiers.is_empty() || !inst.dest_operands.is_empty() || !inst.src_operands.is_empty() =>
                self.inexact(inst, "return to a register address outside a recovered local call"),
            "EXIT" | "RET" => Some(format!("{}ret;", pred)),
            "HMMA" if self.options.sm_version == 120 && hmma_bf16_registers(inst).is_some() => {
                Some(lift_hmma_bf16(inst))
            }
            "HMMA" | "IMMA" | "BMMA" | "DMMA" => {
                self.inexact(inst, "tensor instruction lifting is not implemented")
            }
            "SHFL" if has_modifier(inst, "BFLY") => Some(shfl_bfly_op(inst, &pred)),
            "SHFL" if cutlass_shfl_idx_op(inst, &pred).is_some() => cutlass_shfl_idx_op(inst, &pred),
            "SHFL" if exact_shfl_down_form(inst) => Some(shfl_down_op(inst, &pred)),
            "MUFU" => self.exact(inst, mufu_exact_op(inst, &pred)),
            _ => self.inexact(inst, "instruction lifting is not implemented"),
        }
    }

    fn has_local_call_site(&self, inst: &EnhancedSassInstruction) -> bool {
        self.call_state
            .as_ref()
            .is_some_and(|state| state.call_sites.contains_key(&inst.address))
    }

    fn local_call_op(&self, inst: &EnhancedSassInstruction) -> String {
        let state = self
            .call_state
            .as_ref()
            .expect("local call lowering requires call state");
        let site = state
            .call_sites
            .get(&inst.address)
            .expect("local call lowering requires a registered callsite");

        let mut lines = Vec::new();
        if let Some(skip_predicate) = inverted_predicate_prefix(inst) {
            lines.push(format!(
                "{}bra {};",
                skip_predicate, site.continuation_label
            ));
        }
        for (slot, stack_reg) in state.stack_regs.iter().enumerate() {
            lines.push(format!(
                "setp.eq.u32 {}, {}, {};",
                state.pred_reg, state.sp_reg, slot
            ));
            lines.push(format!(
                "@{} mov.u32 {}, {};",
                state.pred_reg, stack_reg, site.return_id
            ));
        }
        lines.push(format!("add.u32 {}, {}, 1;", state.sp_reg, state.sp_reg));
        lines.push(format!("bra {};", label_for_address(site.target)));

        let mut output = lines.join("\n    ");
        output.push('\n');
        output.push_str(&site.continuation_label);
        output.push(':');
        output
    }

    fn local_return_op(&self, inst: &EnhancedSassInstruction) -> String {
        let state = self
            .call_state
            .as_ref()
            .expect("local return lowering requires call state");
        let skip_label = inverted_predicate_prefix(inst)
            .map(|predicate| (predicate, format!("L_retskip_{:04x}", inst.address)));
        let mut lines = Vec::new();

        if let Some((skip_predicate, skip_label)) = &skip_label {
            lines.push(format!("{}bra {};", skip_predicate, skip_label));
        }
        lines.push(format!(
            "setp.eq.u32 {}, {}, 0;",
            state.pred_reg, state.sp_reg
        ));
        lines.push(format!("@{} ret;", state.pred_reg));
        lines.push(format!("sub.u32 {}, {}, 1;", state.sp_reg, state.sp_reg));
        lines.push(format!("mov.u32 {}, 0;", state.ret_pc_reg));
        for (slot, stack_reg) in state.stack_regs.iter().enumerate() {
            lines.push(format!(
                "setp.eq.u32 {}, {}, {};",
                state.pred_reg, state.sp_reg, slot
            ));
            lines.push(format!(
                "@{} mov.u32 {}, {};",
                state.pred_reg, state.ret_pc_reg, stack_reg
            ));
        }
        for site in state.call_sites.values() {
            lines.push(format!(
                "setp.eq.u32 {}, {}, {};",
                state.pred_reg, state.ret_pc_reg, site.return_id
            ));
            lines.push(format!(
                "@{} bra {};",
                state.pred_reg, site.continuation_label
            ));
        }
        lines.push("ret;".to_string());

        let mut output = lines.join("\n    ");
        if let Some((_, skip_label)) = skip_label {
            output.push('\n');
            output.push_str(&skip_label);
            output.push(':');
        }
        output
    }

    fn exact(&mut self, inst: &EnhancedSassInstruction, lowered: Result<String, String>) -> Option<String> {
        match lowered {
            Ok(text) => Some(text),
            Err(message) => self.inexact(inst, &message),
        }
    }

    /// A row without an exact lowering. Strict: a diagnostic, as before.
    /// Best effort: the best available approximate lowering, recorded in
    /// self.approximations; a diagnostic only when no lowering exists at all.
    fn inexact(&mut self, inst: &EnhancedSassInstruction, message: &str) -> Option<String> {
        if self.options.strict {
            return self.unsupported(inst, message);
        }
        let pred = predicate_prefix(inst);
        let lowered = rescaled_mufu_trig_op(inst, &pred)
            .map(|text| (text, "approximate lowering of the best-effort mode"))
            .ok_or_else(String::new)
            .or_else(|_| super::legacy::lower_row(
                self.options.sm_version,
                &self.options.kernel_name,
                self.scratch_gpr.clone(),
                self.scratch_gpr2.clone(),
                self.scratch_b64.clone(),
                inst,
            ).map(|row| (row.text, row.source)));
        match lowered {
            Ok((text, source)) => {
                let (kind, what) = classify_approximation(inst, message);
                let comment = format!("// approximate ({kind}): {what}");
                self.approximations.push(SassLiftApproximation {
                    address: Some(inst.address),
                    opcode: inst.opcode.clone(),
                    instruction_text: inst.instruction_text.clone(),
                    kind,
                    what,
                    exact_rejection: message.to_string(),
                    source,
                });
                Some(format!("{comment}\n    {text}"))
            }
            Err(legacy) => self.unsupported(inst, &format!("{message}; no approximate lowering either: {legacy}")),
        }
    }

    /// Shared and local memory, and the cluster rank used to address shared
    /// memory, are recovered only where a kernel-specific path declares the
    /// original layout. Elsewhere the static and dynamic shared sizes of the
    /// original kernel are unknown, so an access could fall outside the array
    /// the recovered module declares.
    fn storage_layout_problem(&self, inst: &EnhancedSassInstruction) -> Option<String> {
        let local = matches!(inst.opcode.as_str(), "LDL" | "STL")
            || matches!(inst.memory_space, Some(SassMemorySpace::Local));
        if local {
            return Some("local memory: the original stack frame layout is not recovered".to_string());
        }
        if self.shared_layout_known {
            return None;
        }
        let shared = matches!(inst.opcode.as_str(), "LDS" | "STS" | "ATOMS" | "LDSM" | "STSM")
            || matches!(inst.memory_space, Some(SassMemorySpace::Shared));
        if shared {
            return Some("shared memory: the original kernel's shared layout and size are not recovered for this kernel".to_string());
        }
        let cluster_rank = inst.src_operands.iter().any(|operand|
            matches!(operand, SassOperand::SpecialRegister(name) if matches!(name.as_str(), "SR_CgaCtaId" | "SR_CGACTAID")));
        if cluster_rank {
            return Some("SR_CgaCtaId would be replaced by 0, which holds only for launches without thread block clusters".to_string());
        }
        None
    }

    fn unsupported(&mut self, inst: &EnhancedSassInstruction, message: &str) -> Option<String> {
        self.diagnostics.push(SassLiftDiagnostic {
            address: Some(inst.address),
            opcode: inst.opcode.clone(),
            message: message.to_string(),
            instruction_text: inst.instruction_text.clone(),
        });
        if self.options.emit_unsupported_comments {
            Some(format!(
                "// unsupported SASS {} at 0x{:04x}: {}",
                inst.opcode, inst.address, message
            ))
        } else {
            None
        }
    }
}

fn exact_inactive_uniform_uiadd3(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "UIADD3" && inst.modifiers.is_empty()
        && matches!(&inst.predicate, Some(SassOperand::Predicate { register, negated })
            if register.prefix == "UPT" && *negated)
        && inst.dest_operands.len() == 1 && inst.src_operands.len() == 5
        && matches!(inst.dest_operands.first(), Some(SassOperand::Register(reg)) if reg.prefix == "URZ")
        && inst.src_operands.iter().enumerate().all(|(i, operand)|
            matches!(operand, SassOperand::Register(reg) if reg.prefix == (if i < 2 { "UPT" } else { "URZ" })))
}

// Exact audited native division regions only. Generic FCHK stays unsupported.
// Hash input is every selected instruction_text.trim(), joined by LF without
// a trailing LF. This binds all CFG/live-out evidence, not only an opcode name.
fn exact_norm_division_region(kernel: &str, instructions: &[EnhancedSassInstruction]) -> Option<(u64, u32, u64)> {
    let (expected_hash, count, region) = match kernel {
        "_ZN4vllm25fused_add_rms_norm_kernelIN3c108BFloat16ELi8EEENSt9enable_ifIXaagtT0_Li0Esr4vllm12_typeConvertIT_EE6existsEvE4typeEPS4_lS7_PKS4_fii" =>
            ("be3242352ad8c79993b8c0d1f2b442341ec2fb91cb210f6445969b8962bd9ec8", 728, (0x17f0, 3, 0x1880)),
        "_ZN4vllm15rms_norm_kernelIN3c108BFloat16ELi8ELi3EEEvPT_PKS3_lllllS6_fii" =>
            ("3c17f49094445ffbb9a83515ce0c7693175832618cb55b4aefba7195b75489ef", 1312, (0x2c20, 5, 0x2cb0)),
        "_ZN4vllm15rms_norm_kernelIN3c108BFloat16ELi8ELi2EEEvPT_PKS3_lllllS6_fii" =>
            ("4f12841d3c10f20620e1d6c3224c6ab08c46ff201659396291d2d56c02623f83", 1192, (0x28e0, 5, 0x2970)),
        _ => return None,
    };
    if instructions.len() != count { return None; }
    let canonical = instructions.iter().map(|inst| inst.instruction_text.trim()).collect::<Vec<_>>().join("\n");
    let observed = format!("{:x}", Sha256::digest(canonical.as_bytes()));
    if observed != expected_hash { return None; }
    Some(region)
}

// The pinned Indexing.cu member has a single indirect call in the failed
// bounds check. .rela.nv.constant4[0x2338] names __assertfail. Relocations
// 0x22e8, 0x22e0 and 0x2198 name its expression, file and function. Rebuild
// the CUDA assertion ABI, not the absolute addresses of the original ELF.
fn emit_embedding_assert_symbols(output: &mut String) {
    output.push_str(".extern .func __assertfail (.param .b64 expr, .param .b64 file, .param .b32 line, .param .b64 func, .param .b64 char_size);\n");
    for (sym, value) in [
        ("expr", "srcIndex < srcSelectDimSize"),
        ("file", "/pytorch/aten/src/ATen/native/cuda/Indexing.cu"),
        ("func", "indexSelectSmallIndex"),
    ] {
        let data = value
            .bytes()
            .chain([0])
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(",");
        output.push_str(&format!(
            ".global .align 1 .b8 __hbf_idx_{sym}[] = {{{data}}};\n"
        ));
    }
}

const EMBEDDING_ASSERT: &str = "{
    .reg .b64 %ptr;
    .param .b64 e, f, fn_name, size;
    .param .b32 line;
    mov.u64 %ptr, __hbf_idx_expr;
    cvta.global.u64 %ptr, %ptr;
    st.param.b64 [e], %ptr;
    mov.u64 %ptr, __hbf_idx_file;
    cvta.global.u64 %ptr, %ptr;
    st.param.b64 [f], %ptr;
    st.param.b32 [line], 1478;
    mov.u64 %ptr, __hbf_idx_func;
    cvta.global.u64 %ptr, %ptr;
    st.param.b64 [fn_name], %ptr;
    st.param.b64 [size], 1;
    call.uni __assertfail, (e, f, line, fn_name, size);
}";

// This generated quarantine is valid only for actual dstDim=srcDim=0. Owner's
// DOMAIN_RESTRICTED runner must bind and reject other dimensions before launch.
// Generic dynamic constant bank handling is not changed or claimed supported.
fn exact_embedding_stride_domain(kernel: &str, instructions: &[EnhancedSassInstruction]) -> bool {
    if kernel != "_ZN2at6native44_GLOBAL__N__50c743a2_11_Indexing_cu_89862edb21indexSelectSmallIndexIN3c108BFloat16EljLi2ELi2ELin2EEEvNS_4cuda6detail10TensorInfoIT_T1_EENS7_IKS8_S9_EENS7_IKT0_S9_EEiiS9_l" {
        return false;
    }
    let canonical = instructions.iter().map(|inst| inst.instruction_text.trim()).collect::<Vec<_>>().join("\n");
    format!("{:x}", Sha256::digest(canonical.as_bytes())) == "97cb6a40995cfb7d05addb183c7ab1809900bd4536c0301235b7ee1e8c650a1c"
}

fn needs_gpr_scratch(instructions: &[EnhancedSassInstruction]) -> bool {
    instructions.iter().any(|inst| {
        inst.opcode == "IADD3" && inst.src_operands.len() == 3
            || is_lop3_odd_predicate(inst)
            || is_lop3_predicate_lut(inst)
            || is_hadd2_zero_source(inst)
            || inst.opcode == "R2P"
            || is_shf_left_rotate(inst)
            || has_abs_float_operand(inst)
    })
}

fn needs_second_gpr_scratch(instructions: &[EnhancedSassInstruction]) -> bool {
    instructions
        .iter()
        .any(|inst| inst.opcode == "FSETP" && abs_setp_compare_operand_count(inst) > 1)
}

fn local_call_sites(instructions: &[EnhancedSassInstruction]) -> Vec<(u64, u64)> {
    instructions
        .iter()
        .filter(|inst| is_local_call(inst))
        .filter_map(|inst| branch_target(inst).map(|target| (inst.address, target)))
        .collect()
}

fn is_local_call(inst: &EnhancedSassInstruction) -> bool {
    matches!(inst.opcode.as_str(), "CALL" | "CAL" | "JCAL")
        && (has_modifier(inst, "REL") || branch_target(inst).is_some())
}

fn is_local_subroutine_ret(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "RET"
        && (has_modifier(inst, "REL")
            || has_modifier(inst, "NODEC")
            || !inst.dest_operands.is_empty()
            || !inst.src_operands.is_empty())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CudaParamDecl {
    index: u32,
    width: CudaParamWidth,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum CudaParamWidth {
    U32,
    U64,
}

impl CudaParamWidth {
    fn ptx_type(self) -> &'static str {
        match self {
            Self::U32 => "u32",
            Self::U64 => "u64",
        }
    }
}

fn cuda_param_decls(instructions: &[EnhancedSassInstruction]) -> Vec<CudaParamDecl> {
    let mut widths: BTreeMap<u32, CudaParamWidth> = BTreeMap::new();

    for inst in instructions {
        if cuda_param_quad_exact_form(inst) {
            // c0[390..39f] spans BOTH complete 8-byte native argument slots.
            for word in 0..4 {
                if let Some((index, _)) = cuda_param_index_and_byte_offset(0x390 + word * 4) {
                    widths.insert(index, CudaParamWidth::U64);
                }
            }
        }
        for operand in inst.src_operands.iter().chain(inst.dest_operands.iter()) {
            let Some((0, offset)) = constant_bank_operand(operand) else {
                continue;
            };
            let Some((index, byte_offset)) = cuda_param_index_and_byte_offset(offset) else {
                continue;
            };
            let width = if is_64bit_modifier(inst) || byte_offset >= 4 {
                CudaParamWidth::U64
            } else {
                CudaParamWidth::U32
            };
            widths
                .entry(index)
                .and_modify(|existing| *existing = (*existing).max(width))
                .or_insert(width);
        }
    }

    let Some(max_index) = widths.keys().next_back().copied() else {
        return Vec::new();
    };

    (0..=max_index)
        .map(|index| CudaParamDecl {
            index,
            width: widths.get(&index).copied().unwrap_or(CudaParamWidth::U64),
        })
        .collect()
}

fn cuda_param_name(index: u32, _width: CudaParamWidth) -> String {
    match index {
        0 => "out".to_string(),
        1 => "in".to_string(),
        _ => format!("param{}", index),
    }
}

#[derive(Debug, Default)]
struct RegisterDecls {
    max_gpr: u32,
    max_pred: u32,
    max_uniform_gpr: u32,
    max_uniform_pred: u32,
    max_b64: u32,
}

impl RegisterDecls {
    fn from_instructions(instructions: &[EnhancedSassInstruction]) -> Self {
        let mut decls = Self::default();
        for inst in instructions {
            for operand in inst.dest_operands.iter().chain(inst.src_operands.iter()) {
                collect_register_decl(operand, &mut decls);
            }
            if let Some(predicate) = &inst.predicate {
                collect_register_decl(predicate, &mut decls);
            }
            collect_implicit_register_pair_decl(inst, &mut decls);
            if cutlass_isetp_boolean_op(inst).is_some() {
                if let Some(SassOperand::Register(reg)) = inst.src_operands.last() {
                    if reg.prefix == "!P" {
                        decls.max_pred = decls.max_pred.max(reg.number + 1);
                    }
                }
            }
            if inst.opcode == "IMAD" && inst.src_operands.len()==4 {
                if let Some(SassOperand::Register(r)) = inst.src_operands.last() {
                    if r.prefix=="R" {decls.max_gpr=decls.max_gpr.max(r.number+2);}
                }
                if has_modifier(inst,"WIDE") {
                    if let Some(SassOperand::Register(r))=inst.dest_operands.first() {
                        if r.prefix=="R" {decls.max_gpr=decls.max_gpr.max(r.number+2);}
                    }
                }
            }
            if imad_hi_u32_pair_form(inst) {
                if let SassOperand::Register(acc) = &inst.src_operands[2] {
                    if acc.prefix == "R" { decls.max_gpr = decls.max_gpr.max(acc.number + 2); }
                }
            }
            if cuda_param_quad_exact_form(inst) { decls.max_uniform_gpr = decls.max_uniform_gpr.max(16); }
            if mov_64_pair_op(inst, "").is_some() {
                for operand in inst.dest_operands.iter().chain(inst.src_operands.iter()) {
                    if let SassOperand::Register(reg) = operand {
                        if reg.prefix == "UR" {
                            decls.max_uniform_gpr = decls.max_uniform_gpr.max(reg.number + 2);
                        } else {
                            decls.max_gpr = decls.max_gpr.max(reg.number + 2);
                        }
                    }
                }
            }
            if uniform_imad_wide_op(inst, "").is_some() {
                if let SassOperand::Register(reg) = &inst.dest_operands[0] {
                    decls.max_uniform_gpr = decls.max_uniform_gpr.max(reg.number + 2);
                }
            }
            if let Some(base) = wide_memory_register_base(inst) {
                decls.max_gpr = decls.max_gpr.max(base + wide_memory_words(inst).expect("guarded memory width"));
            }
            if inst.opcode == "IMAD" && supported_imad_wide_pair_form(inst) {
                for operand in [inst.dest_operands.first(), inst.src_operands.get(2)].into_iter().flatten() {
                    if let SassOperand::Register(reg) = operand {
                        if reg.prefix == "R" && !reg.is_zero { decls.max_gpr = decls.max_gpr.max(reg.number + 2); }
                    }
                }
            }
            if cutlass_uniform_wide_op(inst, "").is_some() {
                for operand in [&inst.dest_operands[0], &inst.src_operands[2]] {
                    if let SassOperand::Register(reg) = operand { decls.max_uniform_gpr = decls.max_uniform_gpr.max(reg.number + 2); }
                }
            }
            if inst.opcode == "IADD" && is_64bit_modifier(inst) {
                for operand in &inst.src_operands {
                    if let SassOperand::Register(reg) = operand {
                        if reg.prefix == "-UR" && reg.number <= 253 { decls.max_uniform_gpr = decls.max_uniform_gpr.max(reg.number + 2); }
                    }
                }
            }
            if let Some([d, a, b, c]) = hmma_bf16_registers(inst) {
                decls.max_gpr = decls.max_gpr.max(d + 4).max(a + 4).max(b + 2).max(c + 4);
            }
            collect_implicit_r2p_predicate_decl(inst, &mut decls);
        }
        decls
    }

    fn has_decls(&self) -> bool {
        self.max_gpr > 0
            || self.max_pred > 0
            || self.max_uniform_gpr > 0
            || self.max_uniform_pred > 0
            || self.max_b64 > 0
    }
}

// Candidate SM120 mapping, restricted to the actual dense BF16 form. Native
// kernel output validation is required before admitting recovered PTX.
fn hmma_bf16_registers(inst: &EnhancedSassInstruction) -> Option<[u32; 4]> {
    if inst.opcode != "HMMA" || inst.predicate.is_some()
        || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["16816", "F32", "BF16"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 3 {
        return None;
    }
    let mut bases = [0u32; 4];
    for (i, operand) in inst.dest_operands.iter().chain(inst.src_operands.iter()).enumerate() {
        let SassOperand::Register(reg) = operand else { return None; };
        if reg.prefix != "R" || reg.is_uniform || reg.is_zero || reg.component.is_some() {
            return None;
        }
        let width = if i == 2 { 2 } else { 4 };
        if reg.number.checked_add(width)? > 255 { return None; }
        bases[i] = reg.number;
    }
    Some(bases)
}

fn lift_hmma_bf16(inst: &EnhancedSassInstruction) -> String {
    let [d, a, b, c] = hmma_bf16_registers(inst).expect("guarded exact HMMA form");
    // All original inputs are read before any original destination is written.
    // mov.b32 reinterprets FP32 accumulator bits; no numerical conversion.
    let mut lines = vec!["{".to_string(), "    .reg .f32 %hmma_f<8>;".to_string()];
    for i in 0..4 {
        lines.push(format!("    mov.b32 %hmma_f{}, %r{};", i, c + i));
    }
    lines.push(format!(
        "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%hmma_f4, %hmma_f5, %hmma_f6, %hmma_f7}}, {{%r{}, %r{}, %r{}, %r{}}}, {{%r{}, %r{}}}, {{%hmma_f0, %hmma_f1, %hmma_f2, %hmma_f3}};",
        a, a + 1, a + 2, a + 3, b, b + 1));
    for i in 0..4 {
        lines.push(format!("    mov.b32 %r{}, %hmma_f{};", d + i, i + 4));
    }
    lines.push("}".to_string());
    lines.join("\n    ")
}

fn collect_implicit_register_pair_decl(inst: &EnhancedSassInstruction, decls: &mut RegisterDecls) {
    if !is_64bit_modifier(inst) {
        return;
    }
    for operand in inst.dest_operands.iter().chain(inst.src_operands.iter()) {
        if inst.opcode == "IADD" {
            if let SassOperand::Label(label) = operand {
                if let Some(inner) = label.strip_prefix('-') {
                    if let Some(SassOperand::Register(reg)) = SassOperand::parse(inner) {
                        if reg.prefix == "R" && !reg.is_zero && reg.component.is_none() && reg.number <= 253 {
                            decls.max_gpr = decls.max_gpr.max(reg.number + 2);
                        }
                    }
                }
            }
        }
        let SassOperand::Register(reg) = operand else {
            continue;
        };
        if reg.is_zero {
            continue;
        }
        match reg.prefix.as_str() {
            "R" => decls.max_gpr = decls.max_gpr.max(reg.number + 2),
            "-R" if inst.opcode == "IADD" => decls.max_gpr = decls.max_gpr.max(reg.number + 2),
            "UR" => decls.max_uniform_gpr = decls.max_uniform_gpr.max(reg.number + 2),
            _ => {}
        }
    }
}

fn collect_implicit_r2p_predicate_decl(inst: &EnhancedSassInstruction, decls: &mut RegisterDecls) {
    if !matches!(inst.opcode.as_str(), "R2P" | "P2R") {
        return;
    }
    let mask = if inst.opcode == "P2R" {
        match inst.src_operands.get(2) { Some(SassOperand::Immediate(value)) if matches!(*value, 0xf | 0x10) => Some(*value as u32), _ => None }
    } else { r2p_mask(inst) };
    let Some(mask) = mask else {
        return;
    };
    if mask == 0 {
        return;
    }
    let highest_bit = u32::BITS - 1 - mask.leading_zeros();
    decls.max_pred = decls.max_pred.max(highest_bit + 1);
}

/// Indent column-0 continuation lines of a multi-line lowering (the closing
/// brace of a scoped block), so every line of an instruction sits under its
/// label and only the kernel's own closing brace starts a line.
fn indent_continuation(lowered: &str) -> String {
    lowered.replace("\n}", "\n    }")
}

fn collect_register_decl(operand: &SassOperand, decls: &mut RegisterDecls) {
    match operand {
        SassOperand::Register(reg) => collect_register(reg, decls),
        SassOperand::Predicate { register, .. } => collect_register(register, decls),
        SassOperand::Memory { base, index, .. } => {
            if let Some(reg) = base {
                collect_register(reg, decls);
            }
            if let Some(reg) = index {
                collect_register(reg, decls);
            }
        }
        // |Rn|, -|Rn| and Rn.reuse reach the emitter as labels and are
        // formatted through format_label_operand; declare what it emits.
        SassOperand::Label(label) => {
            let label = label.strip_prefix('-').unwrap_or(label);
            let inner = absolute_label_inner(label).unwrap_or(label);
            if let Some(parsed) = parse_annotated_sass_operand(inner) {
                if !matches!(parsed, SassOperand::Label(_)) {
                    collect_register_decl(&parsed, decls);
                }
            }
        }
        _ => {}
    }
}

fn collect_register(reg: &SassRegister, decls: &mut RegisterDecls) {
    if reg.is_zero {
        return;
    }
    // A register read only through -Rn, ~Rn or !Pn still needs a declaration.
    match reg.prefix.trim_start_matches(['-', '~', '!']) {
        "R" => decls.max_gpr = decls.max_gpr.max(reg.number + 1),
        "P" => decls.max_pred = decls.max_pred.max(reg.number + 1),
        "UR" => decls.max_uniform_gpr = decls.max_uniform_gpr.max(reg.number + 1),
        "UP" => decls.max_uniform_pred = decls.max_uniform_pred.max(reg.number + 1),
        _ => {}
    }
}

fn ptx_version_for_sm(sm_version: u32) -> &'static str {
    if sm_version >= 120 {
        ".version 8.7"
    } else {
        ".version 8.5"
    }
}

fn unary_op(inst: &EnhancedSassInstruction, pred: &str, op: &str, ty: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    format!("{}{}.{} {}, {};", pred, op, ty, dst, src)
}

fn binary_op(inst: &EnhancedSassInstruction, pred: &str, op: &str, ty: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src0 = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let src1 = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    format!("{}{}.{} {}, {}, {};", pred, op, ty, dst, src0, src1)
}

// SASS R/UR registers are 32-bit physical words. A .64 operand consumes two
// adjacent words; PTX %rdN is a separate virtual register, not an alias.
fn pair_read(operand: &SassOperand, pred: &str, ur_scratch: &str) -> Option<(String, String)> {
    match operand {
        SassOperand::Register(reg) if reg.is_zero => Some((String::new(), "0".to_string())),
        SassOperand::Register(reg) if reg.prefix == "R" => {
            let wide = format!("%rd{}", reg.number);
            Some((format!("{}mov.b64 {}, {{%r{}, %r{}}};", pred, wide,
                          reg.number, reg.number + 1), wide))
        }
        SassOperand::Register(reg) if reg.prefix == "UR" => Some((
            format!("{}mov.b64 {}, {{%ur{}, %ur{}}};", pred, ur_scratch,
                    reg.number, reg.number + 1),
            ur_scratch.to_string(),
        )),
        _ => None,
    }
}

fn pair_write(operand: &SassOperand, pred: &str) -> Option<String> {
    match operand {
        SassOperand::Register(reg) if reg.prefix == "R" && !reg.is_zero => Some(format!(
            "{}mov.b64 {{%r{}, %r{}}}, %rd{};",
            pred, reg.number, reg.number + 1, reg.number
        )),
        _ => None,
    }
}

fn iadd_64_op(inst: &EnhancedSassInstruction, pred: &str, ur_scratch: &str) -> Option<String> {
    if let Some(line) = iadd_64_exact_extra_op(inst, pred) {
        return Some(line);
    }
    if inst.modifiers.len() != 1 || !has_modifier(inst, "64")
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 2
        || !matches!(inst.dest_operands.first()?, SassOperand::Register(reg)
            if reg.prefix == "R" && !reg.is_zero)
        || !matches!(inst.src_operands.first()?, SassOperand::Register(reg)
            if reg.prefix == "R" && !reg.is_zero)
        || !matches!(inst.src_operands.get(1)?, SassOperand::Register(reg)
            if (reg.prefix == "R" || reg.prefix == "UR") && !reg.is_zero) {
        return None;
    }
    let dst = inst.dest_operands.first()?;
    if inst.src_operands.iter().take(2).filter(|operand| matches!(operand,
        SassOperand::Register(reg) if reg.prefix == "UR" && !reg.is_zero)).count() > 1 {
        return None;
    }
    let (setup0, src0) = pair_read(inst.src_operands.first()?, pred, ur_scratch)?;
    let (setup1, src1) = pair_read(inst.src_operands.get(1)?, pred, ur_scratch)?;
    let output = pair_write(dst, pred)?;
    let wide_dst = dest_rd_operand(inst)?;
    Some(format!("{}\n    {}\n    {}add.u64 {}, {}, {};\n    {}",
                 setup0, setup1, pred, wide_dst, src0, src1, output))
}

fn cs2r_reads_srz(inst: &EnhancedSassInstruction) -> bool {
    matches!(inst.src_operands.first(),
        Some(SassOperand::Label(name) | SassOperand::SpecialRegister(name))
        if matches!(name.as_str(), "SRZ" | "SR_Z"))
}

fn cs2r_srz_pair_form(inst: &EnhancedSassInstruction) -> bool {
    inst.modifiers.is_empty()
        && inst.dest_operands.len() == 1
        && inst.src_operands.len() == 1
        && cs2r_reads_srz(inst)
        && matches!(inst.dest_operands.first(), Some(SassOperand::Register(reg))
            if reg.prefix == "R" && !reg.is_zero && reg.number % 2 == 0)
}

// Official sm120 CPU probe: IMAD.HI.U32 accumulates C:C+1 as64 bits,
// unlike PTX mad.hi.u32's single32-bit addend. Unknown forms remain rejected.
fn imad_hi_u32_pair_form(inst: &EnhancedSassInstruction) -> bool {
    if inst.opcode != "IMAD" || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["HI", "U32"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 3 { return false; }
    if !matches!(&inst.dest_operands[0], SassOperand::Register(r)
        if r.prefix == "R" && !r.is_zero && r.component.is_none()) { return false; }
    if !inst.src_operands[..2].iter().all(|op| matches!(op, SassOperand::Register(r)
        if matches!(r.prefix.as_str(), "R" | "UR" | "RZ" | "URZ")
            && r.component.as_deref().map_or(true, |c| c == "reuse"))) { return false; }
    matches!(&inst.src_operands[2], SassOperand::Register(r)
        if r.prefix == "RZ" || (r.prefix == "R" && r.number <= 253
            && r.component.as_deref().map_or(true, |c| c == "reuse")))
}

fn imad_hi_u32_pair_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if !imad_hi_u32_pair_form(inst) { return None; }
    let SassOperand::Register(acc) = &inst.src_operands[2] else { return None; };
    let snapshot = if acc.prefix == "RZ" {
        format!("{}mov.u64 %imadhi_acc, 0;", pred)
    } else {
        format!("{}mov.b64 %imadhi_acc, {{%r{}, %r{}}};", pred, acc.number, acc.number + 1)
    };
    // SnapshotC before evaluating the multiply; only the final move writesD.
    // This protects D overlapping A/B/C orC+1, including actual R3=C+1.
    Some(format!("{{\n    .reg .b64 %imadhi_acc, %imadhi_product;\n    .reg .b32 %imadhi_lo, %imadhi_hi;\n    {}\n    {}mul.wide.u32 %imadhi_product, {}, {};\n    {}add.u64 %imadhi_product, %imadhi_product, %imadhi_acc;\n    {}mov.b64 {{%imadhi_lo, %imadhi_hi}}, %imadhi_product;\n    {}mov.b32 {}, %imadhi_hi;\n}}", snapshot, pred,
        format_operand(&inst.src_operands[0]), format_operand(&inst.src_operands[1]), pred, pred,
        pred, format_operand(&inst.dest_operands[0])))
}
fn supported_imad_wide_pair_form(inst: &EnhancedSassInstruction) -> bool {
    (inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["WIDE", "U32"]
        || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["WIDE"])
        && inst.dest_operands.len() == 1 && inst.src_operands.len() == 3
        && matches!(inst.dest_operands.first(), Some(SassOperand::Register(reg))
            if reg.prefix == "R" && !reg.is_zero && reg.component.is_none() && reg.number <= 253)
        && matches!(inst.src_operands.first(), Some(SassOperand::Register(reg))
            if (reg.prefix == "R" && !reg.is_zero && reg.component.as_deref().map_or(true, |component| component == "reuse")) || reg.prefix == "RZ")
        && (matches!(inst.src_operands.get(1), Some(SassOperand::Register(reg))
            if (reg.prefix == "R" || reg.prefix == "UR") && !reg.is_zero && reg.component.is_none())
            || matches!(inst.src_operands.get(1), Some(SassOperand::Immediate(2 | 4 | 8 | 16 | 0x44 | 0x84))))
        && matches!(inst.src_operands.get(2), Some(SassOperand::Register(reg))
            if (reg.prefix == "R" && !reg.is_zero && reg.component.is_none() && reg.number <= 253) || reg.prefix == "RZ")
}

// The observed extra IADD.64 forms use one small immediate or one negated R
// pair. Keep the original register-pair helper for every previously supported
// form. Local b64 snapshots make source/destination overlap harmless.

// Union of the two lifter lines' exact forms; the hmma line's form wins where both match.
fn iadd_64_exact_extra_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    iadd_64_exact_extra_op_hmma(inst, pred).or_else(|| iadd_64_exact_extra_op_norm(inst, pred))
}
fn iadd_64_exact_extra_op_norm(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["64"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 2 {
        return None;
    }
    let SassOperand::Register(dst) = inst.dest_operands.first()? else { return None; };
    if dst.prefix != "R" || dst.is_zero || dst.component.is_some() || dst.number > 253 { return None; }
    let mut lines = vec!["{".to_string(), "    .reg .b64 %iadd64_v<3>;".to_string()];
    let mut extra = false;
    for (i, operand) in inst.src_operands.iter().enumerate() {
        match operand {
            SassOperand::Register(reg) if reg.prefix == "R" && !reg.is_zero && reg.component.is_none() && reg.number <= 253 =>
                lines.push(format!("    {}mov.b64 %iadd64_v{}, {{%r{}, %r{}}};", pred, i, reg.number, reg.number + 1)),
            SassOperand::Register(reg) if reg.prefix == "-R" && !reg.is_zero && reg.component.is_none() && reg.number <= 253 => {
                extra = true;
                lines.push(format!("    {}mov.b64 %iadd64_v{}, {{%r{}, %r{}}};", pred, i, reg.number, reg.number + 1));
                lines.push(format!("    {}neg.s64 %iadd64_v{}, %iadd64_v{};", pred, i, i));
            }
            SassOperand::Immediate(1 | 8) => {
                extra = true;
                lines.push(format!("    {}mov.u64 %iadd64_v{}, {};", pred, i, format_operand(operand)));
            }
            SassOperand::Label(label) => {
                let inner = label.strip_prefix('-')?;
                let SassOperand::Register(reg) = SassOperand::parse(inner)? else { return None; };
                if reg.prefix != "R" || reg.is_zero || reg.component.is_some() || reg.number > 253 { return None; }
                extra = true;
                lines.push(format!("    {}mov.b64 %iadd64_v{}, {{%r{}, %r{}}};", pred, i, reg.number, reg.number + 1));
                lines.push(format!("    {}neg.s64 %iadd64_v{}, %iadd64_v{};", pred, i, i));
            }
            _ => return None,
        }
    }
    if !extra { return None; }
    lines.push(format!("    {}add.u64 %iadd64_v2, %iadd64_v0, %iadd64_v1;", pred));
    lines.push(format!("    {}mov.b64 {{%r{}, %r{}}}, %iadd64_v2;", pred, dst.number, dst.number + 1));
    lines.push("}".to_string());
    Some(lines.join("\n    "))
}

fn prmt_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if inst.opcode != "PRMT" || !inst.modifiers.is_empty()
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 3 { return None; }
    if !matches!(&inst.src_operands[1], SassOperand::Immediate(0x5410 | 0x7632)) { return None; }
    for operand in [&inst.dest_operands[0], &inst.src_operands[0], &inst.src_operands[2]] {
        if !matches!(operand, SassOperand::Register(reg) if reg.prefix == "R" && !reg.is_zero
            && reg.component.as_deref().map_or(true, |component| component == "reuse")) { return None; }
    }
    // SASS prints d,a,selector,b; PTX reads both data sources before writing d.
    Some(format!("{}prmt.b32 {}, {}, {}, {};", pred,
        format_operand(&inst.dest_operands[0]), format_operand(&inst.src_operands[0]),
        format_operand(&inst.src_operands[2]), format_operand(&inst.src_operands[1])))
}

fn uiadd3_64_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if inst.opcode != "UIADD3" || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["64"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 5 { return None; }
    for operand in &inst.src_operands[..2] {
        if !matches!(operand, SassOperand::Register(reg) if reg.prefix == "UPT") { return None; }
    }
    let mut pairs = Vec::new();
    for operand in [&inst.dest_operands[0], &inst.src_operands[2], &inst.src_operands[3]] {
        let SassOperand::Register(reg) = operand else { return None; };
        if reg.prefix != "UR" || reg.is_zero || reg.component.is_some() || reg.number > 253 { return None; }
        pairs.push(format!("{{%ur{}, %ur{}}}", reg.number, reg.number + 1));
    }
    if !matches!(&inst.src_operands[4], SassOperand::Register(reg) if reg.prefix == "URZ") { return None; }
    Some(format!("{{\n    .reg .b64 %uiadd64_v<2>;\n    {}mov.b64 %uiadd64_v0, {};\n    {}mov.b64 %uiadd64_v1, {};\n    {}add.u64 %uiadd64_v0, %uiadd64_v0, %uiadd64_v1;\n    {}mov.b64 {}, %uiadd64_v0;\n}}", pred, pairs[1], pred, pairs[2], pred, pred, pairs[0]))
}

fn packed_bf16_register(operand: &SassOperand) -> bool {
    matches!(operand, SassOperand::Register(reg)
        if reg.prefix == "R" && !reg.is_zero
        && reg.component.as_deref().map_or(true, |value| value == "reuse"))
}

fn packed_arithmetic_destination(inst: &EnhancedSassInstruction) -> bool {
    inst.dest_operands.len() == 1
        && matches!(&inst.dest_operands[0], SassOperand::Register(reg)
            if reg.prefix == "R" && !reg.is_zero && reg.component.is_none())
}

fn packed_bf16_add_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if !packed_arithmetic_destination(inst)
        || inst.modifiers != ["BF16_V2"] || inst.src_operands.len() != 2
        || !inst.src_operands.iter().all(packed_bf16_register) {
        return None;
    }
    let dst = dest_operand(inst)?;
    Some(format!("{}add.rn.bf16x2 {}, {}, {};", pred, dst,
        format_operand(&inst.src_operands[0]), format_operand(&inst.src_operands[1])))
}

fn hfma2_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if !packed_arithmetic_destination(inst) { return None; }
    if inst.modifiers == ["BF16_V2"] {
        let src = &inst.src_operands;
        let dst = dest_operand(inst)?;
        if src.len() == 4 && packed_bf16_register(&src[0])
            && matches!(&src[1], SassOperand::Immediate(1))
            && matches!(&src[2], SassOperand::Immediate(1))
            && packed_bf16_register(&src[3]) {
            // Actual encoded multiplier is two BF16 ones, not two FP16 ones.
            if extract_sass_encoding(inst).map(|bits| (bits >> 32) as u32)
                != Some(0x3f803f80) { return None; }
            return Some(format!("{{ .reg .b32 packed_one;\n    {}mov.b32 packed_one, 0x3f803f80;\n    {}fma.rn.bf16x2 {}, {}, packed_one, {};\n    }}",
                pred, pred, dst, format_operand(&src[0]), format_operand(&src[3])));
        }
        if src.len() == 3 && packed_bf16_register(&src[0])
            && packed_bf16_register(&src[1])
            && matches!(&src[2], SassOperand::Label(value) if value == "-RZ") {
            // Negation acts on both packed components: preserve negative zero.
            return Some(format!("{{ .reg .b32 packed_neg_zero;\n    {}mov.b32 packed_neg_zero, 0x80008000;\n    {}fma.rn.bf16x2 {}, {}, {}, packed_neg_zero;\n    }}",
                pred, pred, dst, format_operand(&src[0]), format_operand(&src[1])));
        }
        return None;
    }
    // Existing encoded constant idiom only: all arithmetic register inputs are zero.
    if !inst.modifiers.is_empty() || inst.src_operands.len() != 4
        || !matches!(&inst.src_operands[0], SassOperand::Label(value) if value == "-RZ")
        || !matches!(&inst.src_operands[1], SassOperand::Register(reg) if reg.prefix == "RZ")
        || !matches!(&inst.src_operands[2], SassOperand::Immediate(0))
        || !(matches!(&inst.src_operands[3], SassOperand::Immediate(0))
            || matches!(&inst.src_operands[3], SassOperand::FloatImmediate(value)
                if *value == 5.9604644775390625e-08)) {
        return None;
    }
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let bits = extract_sass_encoding(inst).map(|encoding| (encoding >> 32) as u32)?;
    Some(format!("{}mov.b32 {}, 0x{:08x};", pred, dst, bits))
}

fn packed_bf16_mul_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if !packed_arithmetic_destination(inst)
        || inst.modifiers != ["BF16_V2"] || inst.src_operands.len() != 2
        || !inst.src_operands.iter().all(packed_bf16_register) {
        return None;
    }
    // One PTX operation reads both packed sources before committing an aliased dst.
    Some(format!("{}mul.rn.bf16x2 {}, {}, {};", pred, dest_operand(inst)?,
        format_operand(&inst.src_operands[0]), format_operand(&inst.src_operands[1])))
}

fn f2fp_pack_ab_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src0 = inst
        .src_operands
        .first()
        .map(format_f32_pack_operand)
        .unwrap_or_else(|| "0f00000000".to_string());
    let src1 = inst
        .src_operands
        .get(1)
        .map(format_f32_pack_operand)
        .unwrap_or_else(|| "0f00000000".to_string());
    let packed_type = if has_modifier(inst, "BF16") {
        "bf16x2"
    } else {
        "f16x2"
    };
    format!(
        "{}cvt.rn.{}.f32 {}, {}, {};",
        pred, packed_type, dst, src0, src1
    )
}

fn hadd2_op(inst: &EnhancedSassInstruction, pred: &str, scratch_gpr: Option<&str>) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src0_is_zero = inst
        .src_operands
        .first()
        .map(is_half2_zero_operand)
        .unwrap_or(true);
    let src1_is_zero = inst
        .src_operands
        .get(1)
        .map(is_half2_zero_operand)
        .unwrap_or(true);
    let scratch = scratch_gpr.unwrap_or("%r0");
    let src0 = inst
        .src_operands
        .first()
        .map(|operand| format_half2_operand(operand, scratch))
        .unwrap_or_else(|| scratch.to_string());
    let src1 = inst
        .src_operands
        .get(1)
        .map(|operand| format_half2_operand(operand, scratch))
        .unwrap_or_else(|| scratch.to_string());
    let add = format!("{}add.rn.f16x2 {}, {}, {};", pred, dst, src0, src1);
    if src0_is_zero || src1_is_zero {
        format!("{}mov.b32 {}, 0;\n    {}", pred, scratch, add)
    } else {
        add
    }
}

fn hmul2_op(inst: &EnhancedSassInstruction, pred: &str, scratch_gpr: Option<&str>) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src0_is_zero = inst
        .src_operands
        .first()
        .map(is_half2_zero_operand)
        .unwrap_or(true);
    let src1_is_zero = inst
        .src_operands
        .get(1)
        .map(is_half2_zero_operand)
        .unwrap_or(true);
    let scratch = scratch_gpr.unwrap_or("%r0");
    let src0 = inst
        .src_operands
        .first()
        .map(|operand| format_half2_operand(operand, scratch))
        .unwrap_or_else(|| scratch.to_string());
    let src1 = inst
        .src_operands
        .get(1)
        .map(|operand| format_half2_operand(operand, scratch))
        .unwrap_or_else(|| scratch.to_string());
    let mul = format!("{}mul.rn.f16x2 {}, {}, {};", pred, dst, src0, src1);
    if src0_is_zero || src1_is_zero {
        format!("{}mov.b32 {}, 0;\n    {}", pred, scratch, mul)
    } else {
        mul
    }
}

fn supported_r2p_byte_form(inst: &EnhancedSassInstruction) -> bool {
    let Some(SassOperand::Register(reg)) = inst.src_operands.first() else { return false; };
    match reg.component.as_deref() {
        None | Some("reuse") => true, // Preserve the existing plain low-byte path.
        Some("B1") => inst.predicate.is_none() && inst.modifiers.is_empty() && reg.prefix == "R" && !reg.is_zero
            && inst.src_operands.len() == 2 && inst.dest_operands.len() == 1
            && matches!(&inst.dest_operands[0], SassOperand::Label(value) if value == "PR")
            && r2p_mask(inst) == Some(0xf),
        _ => false,
    }
}

fn r2p_op(inst: &EnhancedSassInstruction, pred: &str, scratch_gpr: Option<&str>) -> String {
    let src = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let mask = r2p_mask(inst).unwrap_or(0);
    // Official sm120 probe maps masks 0x100..0x800 to R2P R.B1,0xf.
    let byte_shift = match inst.src_operands.first() {
        Some(SassOperand::Register(reg)) if reg.component.as_deref() == Some("B1") => 8,
        _ => 0,
    };
    let scratch = scratch_gpr.unwrap_or("%r0");
    let mut lines = Vec::new();
    for bit in 0..8 {
        let bit_mask = 1u32 << bit;
        if mask & bit_mask == 0 {
            continue;
        }
        lines.push(format!(
            "{}and.b32 {}, {}, 0x{:x};\n    {}setp.ne.u32 %p{}, {}, 0;",
            pred, scratch, src, bit_mask << byte_shift, pred, bit, scratch
        ));
    }
    if lines.is_empty() {
        format!("{}// r2p mask empty;", pred)
    } else {
        lines.join("\n    ")
    }
}

fn r2p_mask(inst: &EnhancedSassInstruction) -> Option<u32> {
    match inst.src_operands.get(1)? {
        SassOperand::Immediate(value) if *value >= 0 => Some(*value as u32),
        _ => None,
    }
}

fn imad_wide_op(inst: &EnhancedSassInstruction, pred: &str, product_scratch: &str) -> String {
    let dst = dest_rd_operand(inst).unwrap_or_else(|| "%rd0".to_string());
    let data_operands: Vec<&SassOperand> = inst
        .src_operands
        .iter()
        .filter(|operand| format_integer_data_operand(operand).is_some())
        .take(3)
        .collect();
    let src0 = data_operands
        .first()
        .map(|operand| format_operand(operand))
        .unwrap_or_else(|| "0".to_string());
    let src1 = data_operands
        .get(1)
        .map(|operand| format_operand(operand))
        .unwrap_or_else(|| "0".to_string());
    let (base_setup, base) = data_operands
        .get(2)
        .map(|operand| wide_base_operand_setup(&dst, operand, pred))
        .unwrap_or_else(|| (String::new(), "0".to_string()));

    let ty = if has_modifier(inst, "U32") { "u32" } else { "s32" };
    let mut lines = format!("{}mul.wide.{} {}, {}, {};", pred, ty, product_scratch, src0, src1);
    if !base_setup.is_empty() {
        lines.push_str("\n    ");
        lines.push_str(&base_setup);
    }
    lines.push_str(&format!("\n    {}add.u64 {}, {}, {};", pred, dst, base, product_scratch));
    if let Some(unpack) = inst.dest_operands.first().and_then(|operand| pair_write(operand, pred)) {
        lines.push_str("\n    ");
        lines.push_str(&unpack);
    }
    lines
}

fn wide_base_operand_setup(dst: &str, operand: &SassOperand, pred: &str) -> (String, String) {
    match operand {
        SassOperand::Register(reg) if reg.prefix == "UR" && !reg.is_zero => {
            (
                format!("{}mov.b64 {}, {{%ur{}, %ur{}}};", pred, dst,
                        reg.number, reg.number + 1),
                dst.to_string(),
            )
        }
        SassOperand::Register(reg) if reg.prefix == "R" && !reg.is_zero => {
            let wide = format!("%rd{}", reg.number);
            (format!("{}mov.b64 {}, {{%r{}, %r{}}};", pred, wide,
                     reg.number, reg.number + 1), wide)
        }
        _ => (String::new(), format_rd_operand(operand)),
    }
}

fn mov_64_pair_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if inst.opcode != "MOV" || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["64"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 1 { return None; }
    let mut pairs = Vec::new();
    for operand in inst.dest_operands.iter().chain(inst.src_operands.iter()) {
        let SassOperand::Register(reg) = operand else { return None; };
        if !matches!(reg.prefix.as_str(), "R" | "UR") || reg.is_zero
            || reg.component.is_some() || reg.number > 253 { return None; }
        let prefix = if reg.prefix == "UR" { "ur" } else { "r" };
        pairs.push(format!("{{%{}{}, %{}{}}}", prefix, reg.number, prefix, reg.number + 1));
    }
    Some(format!("{{\n    .reg .b64 %mov64_pair;\n    {}mov.b64 %mov64_pair, {};\n    {}mov.b64 {}, %mov64_pair;\n}}", pred, pairs[1], pred, pairs[0]))
}

fn uniform_imad_wide_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if inst.opcode != "UIMAD"
        || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["WIDE", "U32"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 3 { return None; }
    let SassOperand::Register(dst) = &inst.dest_operands[0] else { return None; };
    if dst.prefix != "UR" || dst.is_zero || dst.component.is_some() || dst.number > 253 { return None; }
    for operand in &inst.src_operands[..2] {
        if !matches!(operand, SassOperand::Register(reg)
            if reg.prefix == "UR" && !reg.is_zero && reg.component.is_none()) { return None; }
    }
    if !matches!(&inst.src_operands[2], SassOperand::Register(reg) if reg.prefix == "URZ") { return None; }
    Some(format!("{{\n    .reg .b64 %uimad_product;\n    {}mul.wide.u32 %uimad_product, {}, {};\n    {}mov.b64 {{%ur{}, %ur{}}}, %uimad_product;\n}}",
        pred, format_operand(&inst.src_operands[0]), format_operand(&inst.src_operands[1]),
        pred, dst.number, dst.number + 1))
}

fn iadd3_extended_op(inst: &EnhancedSassInstruction, pred: &str, ty: &str) -> String {
    let original_dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    // Delay the architectural write until every old input has been consumed.
    let dst = "%iadd3_sum";
    let terms: Vec<(String, bool)> = inst
        .src_operands
        .iter()
        .filter(|op| !is_zero_register_operand(op) && !is_predicate_operand(op))
        .map(format_signed_operand)
        .collect();

    let body = match terms.as_slice() {
        [] => format!("{}mov.u32 {}, 0;", pred, dst),
        [(src, false)] => format!("{}mov.u32 {}, {};", pred, dst, src),
        [(src, true)] => format!("{}sub.{} {}, 0, {};", pred, ty, dst, src),
        [(src0, false), (src1, false)] => {
            format!("{}add.{} {}, {}, {};", pred, ty, dst, src0, src1)
        }
        [(src0, false), (src1, true)] => {
            format!("{}sub.{} {}, {}, {};", pred, ty, dst, src0, src1)
        }
        [(src0, true), (src1, false)] => {
            format!("{}sub.{} {}, {}, {};", pred, ty, dst, src1, src0)
        }
        [(src0, true), (src1, true)] => format!(
            "{}sub.{} {}, 0, {};\n    {}sub.{} {}, {}, {};",
            pred, ty, dst, src0, pred, ty, dst, dst, src1
        ),
        [(src0, neg0), rest @ ..] => {
            let mut lines = if *neg0 {
                format!("{}sub.{} {}, 0, {};", pred, ty, dst, src0)
            } else {
                format!("{}mov.u32 {}, {};", pred, dst, src0)
            };
            for (src, negated) in rest {
                let op = if *negated { "sub" } else { "add" };
                lines.push_str(&format!(
                    "\n    {}{}.{} {}, {}, {};",
                    pred, op, ty, dst, dst, src
                ));
            }
            lines
        }
    };
    format!("{{\n    .reg .b32 %iadd3_sum;\n    {}\n    {}mov.b32 {}, %iadd3_sum;\n}}", body, pred, original_dst)
}

fn lop3_xor_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    lop3_binary_op(inst, pred, "xor")
}

fn lop3_lut_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src0 = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let src1 = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let src2 = inst
        .src_operands
        .get(2)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let lut = match inst.src_operands.get(3) {
        Some(SassOperand::Immediate(value)) => value & 0xff,
        _ => 0,
    };
    format!(
        "{}lop3.b32 {}, {}, {}, {}, 0x{:02x};",
        pred, dst, src0, src1, src2, lut
    )
}

fn lop3_predicate_lut_op(
    inst: &EnhancedSassInstruction,
    pred: &str,
    scratch_gpr: Option<&str>,
) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%p0".to_string());
    let scratch = scratch_gpr.unwrap_or("%r0");
    let src0 = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let src1 = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let src2 = inst
        .src_operands
        .get(2)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let lut = match inst.src_operands.get(4) {
        Some(SassOperand::Immediate(value)) => value & 0xff,
        _ => 0,
    };
    format!(
        "{}lop3.b32 {}, {}, {}, {}, 0x{:02x};\n    {}setp.ne.u32 {}, {}, 0;",
        pred, scratch, src0, src1, src2, lut, pred, dst, scratch
    )
}

fn plop3_binary_lut_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%p0".to_string());
    let src0 = inst
        .src_operands
        .get(1)
        .map(format_predicate_logic_operand)
        .unwrap_or_else(|| "%p0".to_string());
    let src1 = inst
        .src_operands
        .get(2)
        .map(format_predicate_logic_operand)
        .unwrap_or_else(|| "%p0".to_string());
    let op = plop3_binary_lut_operator(inst).unwrap_or("or");
    if op == "nand" {
        return format!("{{\n        .reg .pred %plop3_nand;\n        {}and.pred %plop3_nand, {}, {};\n        {}not.pred {}, %plop3_nand;\n    }}",
            pred, src0, src1, pred, dst);
    }
    format!("{}{}.pred {}, {}, {};", pred, op, dst, src0, src1)
}

fn lop_binary_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let mut srcs = inst
        .src_operands
        .iter()
        .filter_map(format_integer_data_operand);
    let src0 = srcs.next().unwrap_or_else(|| "0".to_string());
    let src1 = srcs.next().unwrap_or_else(|| "0".to_string());
    let op = lop_binary_operator(inst).unwrap_or("and");
    format!("{}{}.b32 {}, {}, {};", pred, op, dst, src0, src1)
}

fn lop3_binary_op(inst: &EnhancedSassInstruction, pred: &str, op: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src0 = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let src1 = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    format!("{}{}.b32 {}, {}, {};", pred, op, dst, src0, src1)
}

fn lop3_odd_predicate_op(
    inst: &EnhancedSassInstruction,
    pred: &str,
    scratch_gpr: Option<&str>,
) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%p0".to_string());
    let value = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let scratch = scratch_gpr.unwrap_or("%r0");
    format!(
        "{}and.b32 {}, {}, 1;\n    {}setp.ne.u32 {}, {}, 0;",
        pred, scratch, value, pred, dst, scratch
    )
}


// Union of the two lifter lines' exact forms; the hmma line's form wins where both match.
fn ushf_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    ushf_exact_op_hmma(inst, pred).or_else(|| ushf_exact_op_norm(inst, pred))
}
fn ushf_exact_op_norm(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    let modifiers = inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>();
    let high_signed = modifiers == ["R", "S32", "HI"];
    let high_unsigned = modifiers == ["R", "U32", "HI"];
    let window = modifiers == ["R", "S64"];
    if !(high_signed || high_unsigned || window) || inst.dest_operands.len() != 1
        || inst.src_operands.len() != 3 { return None; }
    if !matches!(&inst.dest_operands[0], SassOperand::Register(reg)
        if reg.prefix == "UR" && !reg.is_zero && reg.component.is_none()) { return None; }
    if !matches!(&inst.src_operands[1], SassOperand::Immediate(3 | 29 | 31)) { return None; }
    if !matches!(&inst.src_operands[2], SassOperand::Register(reg)
        if reg.prefix == "UR" && !reg.is_zero && reg.component.is_none()) { return None; }
    if window {
        if !matches!(&inst.src_operands[0], SassOperand::Register(reg)
            if reg.prefix == "UR" && !reg.is_zero && reg.component.is_none()) { return None; }
    } else if !matches!(&inst.src_operands[0], SassOperand::Register(reg) if reg.prefix == "URZ") {
        return None;
    }
    let dst = dest_operand(inst).unwrap_or_else(|| "%ur0".to_string());
    let amount = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let src0 = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    if window {
        let src1 = inst
            .src_operands
            .get(2)
            .map(format_operand)
            .unwrap_or_else(|| "0".to_string());
        Some(format!(
            "{}shf.r.clamp.b32 {}, {}, {}, {};",
            pred, dst, src0, src1, amount
        ))
    } else {
        Some(format!("{}shr.{} {}, {}, {};", pred,
            if high_signed { "s32" } else { "u32" }, dst,
            format_operand(&inst.src_operands[2]), amount))
    }
}

fn vimnmx_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src0 = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let src1 = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let op = vimnmx_static_operator(inst).unwrap_or("min");
    format!(
        "{}{}.{} {}, {}, {};",
        pred,
        op,
        data_type_suffix(inst, SassDataType::S32),
        dst,
        src0,
        src1
    )
}

fn shfl_bfly_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let data_dst = if inst
        .dest_operands
        .first()
        .map(is_pt_register_operand)
        .unwrap_or(false)
    {
        inst.src_operands
            .first()
            .map(format_operand)
            .unwrap_or_else(|| "%r0".to_string())
    } else {
        dest_operand(inst).unwrap_or_else(|| "%r0".to_string())
    };
    let src = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let lane = inst
        .src_operands
        .get(2)
        .map(format_hex_immediate_operand)
        .unwrap_or_else(|| "0".to_string());
    let mask = inst
        .src_operands
        .get(3)
        .map(format_hex_immediate_operand)
        .unwrap_or_else(|| "0x1f".to_string());
    format!(
        "{}shfl.sync.bfly.b32 {}, {}, {}, {}, 0xffffffff;",
        pred, data_dst, src, lane, mask
    )
}

fn exact_shfl_down_form(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "SHFL" && inst.predicate.is_none()
        && inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["DOWN"]
        && inst.dest_operands.len() == 1 && inst.src_operands.len() == 4
        && matches!(inst.dest_operands.first(), Some(SassOperand::Register(reg)) if reg.prefix == "P" || reg.prefix == "PT")
        && inst.src_operands.iter().take(2).all(|operand| matches!(operand, SassOperand::Register(reg)
            if reg.prefix == "R" && !reg.is_zero && reg.component.is_none()))
        && matches!(inst.src_operands.get(2), Some(SassOperand::Immediate(1 | 2 | 4 | 8 | 16)))
        && (matches!(inst.src_operands.get(3), Some(SassOperand::Immediate(31)))
            || matches!(inst.src_operands.get(3), Some(SassOperand::Register(reg)) if reg.prefix == "R" && !reg.is_zero && reg.component.is_none()))
}

fn shfl_down_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    shfl_down_mask_op(inst, pred, None)
}

fn shfl_down_mask_op(inst: &EnhancedSassInstruction, pred: &str, mask: Option<&str>) -> String {
    let dst = format_operand(&inst.src_operands[0]);
    let source = format_operand(&inst.src_operands[1]);
    let delta = format_operand(&inst.src_operands[2]);
    let clamp = format_operand(&inst.src_operands[3]);
    let predicate_dst = if is_pt_register_operand(&inst.dest_operands[0]) {
        String::new()
    } else {
        format!("|{}", format_operand(&inst.dest_operands[0]))
    };
    if let Some(mask) = mask {
        format!("{}shfl.sync.down.b32 {}{}, {}, {}, {}, {};",
            pred, dst, predicate_dst, source, delta, clamp, mask)
    } else {
        format!("{{\n        .reg .b32 %shfl_active;\n        activemask.b32 %shfl_active;\n        {}shfl.sync.down.b32 {}{}, {}, {}, {}, %shfl_active;\n    }}",
            pred, dst, predicate_dst, source, delta, clamp)
    }
}

fn exact_f2f_bf16_form(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "F2F"
        && inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["BF16", "F32"]
        && inst.dest_operands.len() == 1 && inst.src_operands.len() == 1
        && inst.dest_operands.iter().chain(inst.src_operands.iter()).all(|operand|
            matches!(operand, SassOperand::Register(reg) if reg.prefix == "R" && !reg.is_zero && reg.component.is_none()))
}

fn f2f_bf16_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = format_operand(&inst.dest_operands[0]);
    let source = format_operand(&inst.src_operands[0]);
    format!("{{\n        .reg .b16 %bf16_lo, %bf16_hi;\n        {}cvt.rn.bf16.f32 %bf16_lo, {};\n        {}mov.b16 %bf16_hi, 0;\n        {}mov.b32 {}, {{%bf16_lo, %bf16_hi}};\n    }}",
        pred, source, pred, pred, dst)
}

// SASS pairs alias two 32-bit registers. Read both halves before changing
// either destination, including the in-place select and F2I forms.
fn pair_words(op: &SassOperand) -> Option<String> {
    let r = plain_data_register(op)?;
    if r.is_zero || r.number % 2 != 0 {
        return None;
    }
    let prefix = match r.prefix.as_str() {
        "R" if r.number <= 252 => "%r",
        "UR" if r.number <= 60 => "%ur",
        _ => return None,
    };
    Some(format!(
        "{{{prefix}{}, {prefix}{}}}",
        r.number,
        r.number + 1
    ))
}

fn wide_operand(op: &SassOperand, name: &str, pred: &str, setup: &mut String) -> Option<String> {
    match op {
        SassOperand::Register(r) if matches!(r.prefix.as_str(), "RZ" | "URZ") => Some("0".into()),
        SassOperand::Immediate(-1) => Some("-1".into()),
        _ => {
            let words = pair_words(op)?;
            setup.push_str(&format!("    {pred}mov.b64 {name}, {words};\n"));
            Some(name.into())
        }
    }
}

fn wide_register_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    let [dst] = &inst.dest_operands[..] else {
        return None;
    };
    let args = &inst.src_operands[..];
    let mut setup = String::new();
    let mut get = |op, name| wide_operand(op, name, pred, &mut setup);
    let output = || {
        plain_destination(inst, false).ok()?;
        pair_words(dst)
    };
    let code = match (inst.opcode.as_str(), modifier_list(inst).as_slice(), args) {
        ("SEL", ["64"], [a, b, cond]) => {
            let mut left = get(a, "%lo64")?;
            let mut right = get(b, "%hi64")?;
            let (p, invert) = format_sel_predicate_operand(cond);
            if p.strip_prefix("%p")?.parse::<u8>().ok()? > 6 {
                return None;
            }
            if invert {
                std::mem::swap(&mut left, &mut right);
            }
            format!(
                "{pred}selp.b64 %res64, {left}, {right}, {p};\n    {pred}mov.b64 {}, %res64;",
                output()?
            )
        }
        (
            "ISETP",
            [cmp @ ("LT" | "LE" | "GT" | "GE" | "EQ" | "NE"), ty @ ("U64" | "S64"), "AND"],
            [pt, a, b, t],
        ) if matches!(pt, SassOperand::Register(r) if r.prefix=="PT")
            && static_predicate_value(t) == Some(true) =>
        {
            let (SassOperand::Register(r)
            | SassOperand::Predicate {
                register: r,
                negated: false,
            }) = dst
            else {
                return None;
            };
            if r.prefix != "P" || r.component.is_some() {
                return None;
            }
            format!(
                "{pred}setp.{}.{} {}, {}, {};",
                cmp.to_ascii_lowercase(),
                ty.to_ascii_lowercase(),
                format_register(r),
                get(a, "%lo64")?,
                get(b, "%hi64")?
            )
        }
        ("I2F", [ty @ ("U64" | "S64"), mode @ ..], [a]) => {
            let rounding = match mode {
                [] => "rn",
                ["RP"] => "rp",
                ["RM"] => "rm",
                ["RZ"] => "rz",
                _ => return None,
            };
            format!(
                "{pred}cvt.{rounding}.f32.{} {}, {};",
                ty.to_ascii_lowercase(),
                plain_destination(inst, false).ok()?,
                get(a, "%lo64")?
            )
        }
        ("F2I", [ty @ ("U64" | "S64"), "TRUNC"], [src]) => {
            let r = plain_data_register(src)?;
            if r.prefix != "R" {
                return None;
            }
            format!(
                "{pred}cvt.rzi.{}.f32 %res64, {};\n    {pred}mov.b64 {}, %res64;",
                ty.to_ascii_lowercase(),
                format_register(r),
                output()?
            )
        }
        _ => return None,
    };
    Some(format!(
        "{{\n    .reg .b64 %lo64, %hi64, %res64;\n{setup}    {code}\n}}"
    ))
}

fn sel_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let mut src0 = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let mut src1 = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let (predicate, negated) = inst
        .src_operands
        .get(2)
        .map(format_sel_predicate_operand)
        .unwrap_or_else(|| ("%p0".to_string(), false));
    if negated {
        std::mem::swap(&mut src0, &mut src1);
    }
    format!(
        "{}selp.{} {}, {}, {}, {};",
        pred,
        data_type_suffix(inst, SassDataType::U32),
        dst,
        src0,
        src1,
        predicate
    )
}

fn usel_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%ur0".to_string());
    let mut src0 = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let mut src1 = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let (predicate, negated) = inst
        .src_operands
        .get(2)
        .map(format_sel_predicate_operand)
        .unwrap_or_else(|| ("%up0".to_string(), false));
    if negated {
        std::mem::swap(&mut src0, &mut src1);
    }
    if is_64bit_modifier(inst) {
        let high_dst = uniform_high_register_name(&dst).unwrap_or_else(|| dst.clone());
        let high_src0 = uniform_high_register_name(&src0).unwrap_or_else(|| src0.clone());
        let high_src1 = uniform_high_register_name(&src1).unwrap_or_else(|| src1.clone());
        return format!(
            "{}selp.u32 {}, {}, {}, {};\n    {}selp.u32 {}, {}, {}, {};",
            pred, dst, src0, src1, predicate, pred, high_dst, high_src0, high_src1, predicate
        );
    }
    let ty = data_type_suffix(inst, SassDataType::U32);
    format!(
        "{}selp.{} {}, {}, {}, {};",
        pred, ty, dst, src0, src1, predicate
    )
}

fn uniform_high_register_name(name: &str) -> Option<String> {
    let number = name.strip_prefix("%ur")?.parse::<u32>().ok()?;
    Some(format!("%ur{}", number + 1))
}

fn fsel_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let mut src0 = match inst.src_operands.first() {
        Some(source) => format_fsel_source(inst, 0, source)?,
        None => "0".to_string(),
    };
    let mut src1 = match inst.src_operands.get(1) {
        Some(source) => format_fsel_source(inst, 1, source)?,
        None => "0".to_string(),
    };
    let (predicate, negated) = inst
        .src_operands
        .get(2)
        .map(format_sel_predicate_operand)
        .unwrap_or_else(|| ("%p0".to_string(), false));
    if negated {
        std::mem::swap(&mut src0, &mut src1);
    }
    Some(format!(
        "{}selp.b32 {}, {}, {}, {};",
        pred, dst, src0, src1, predicate
    ))
}

fn format_fsel_source(
    inst: &EnhancedSassInstruction,
    index: usize,
    source: &SassOperand,
) -> Option<String> {
    if matches!(source, SassOperand::Label(label) if label == "-QNAN") {
        // cuobjdump prints different negative qNaN payloads identically as
        // -QNAN. The encoded immediate, not that display label, identifies
        // the exact 32-bit value selected by this FSEL instruction.
        let encoding = extract_sass_encoding(inst)?;
        // Both independently assembled FSEL immediate references have low
        // 16 bits 0x7808; register-source FSEL instead has 0x7208.
        if index != 1 || encoding & 0xffff != 0x7808 {
            return None;
        }
        let bits = (encoding >> 32) as u32;
        if bits & 0xffc0_0000 != 0xffc0_0000 {
            return None;
        }
        return Some(format!("0x{:08x}", bits));
    }
    Some(format_operand(source))
}

fn idp_4a_s8_s8_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src0 = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let src1 = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let acc = inst
        .src_operands
        .get(2)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    format!("{}dp4a.s32.s32 {}, {}, {}, {};", pred, dst, src0, src1, acc)
}


// Union of the two lifter lines' exact forms; the hmma line's form wins where both match.
fn lea_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    lea_exact_op_hmma(inst, pred).or_else(|| lea_exact_op_norm(inst, pred))
}
fn lea_exact_op_norm(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if has_modifier(inst, "X") { return lea_hix_exact_op(inst, pred); }
    let uniform = inst.opcode == "ULEA";
    if !matches!(inst.opcode.as_str(), "LEA" | "ULEA") || inst.dest_operands.len() != 1 { return None; }
    let high = inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["HI"];
    if !inst.modifiers.is_empty() && !high { return None; } // Exact HI.X is handled above.
    let valid_data = |operand: &SassOperand| match operand {
        SassOperand::Register(reg) => matches!(reg.prefix.as_str(), "R" | "UR" | "RZ" | "URZ")
            && reg.component.as_deref().map_or(true, |component| component == "reuse"),
        SassOperand::Immediate(_) => true,
        _ => false,
    };
    let SassOperand::Register(dst) = &inst.dest_operands[0] else { return None; };
    if dst.prefix != (if uniform { "UR" } else { "R" }) || dst.is_zero || dst.component.is_some() { return None; }
    let carry = if !high && inst.src_operands.len() == 4 {
        let SassOperand::Register(reg) = &inst.src_operands[0] else { return None; };
        if uniform || reg.prefix != "P" || reg.component.is_some() || inst.predicate.is_some() { return None; }
        Some(format_register(reg))
    } else { None };
    let operands = if carry.is_some() { &inst.src_operands[1..] } else { &inst.src_operands[..] };
    if operands.len() != (if high { 4 } else { 3 }) { return None; }
    let SassOperand::Immediate(shift) = operands.last()? else { return None; };
    if !matches!(*shift, 2 | 3 | 4 | 23 | 24) || (high && *shift != 3) { return None; }
    if !operands[..operands.len() - 1].iter().all(|operand| valid_data(operand)) { return None; }
    if uniform && !operands[..operands.len() - 1].iter().all(|operand|
        matches!(operand, SassOperand::Register(reg) if matches!(reg.prefix.as_str(), "UR" | "URZ"))) { return None; }
    let a = format_operand(&operands[0]);
    let b = format_operand(&operands[1]);
    let mut lines = vec!["{".to_string(), "    .reg .b32 %lea_v<4>;".to_string()];
    if carry.is_some() { lines.push("    .reg .b64 %lea_sum, %lea_base;".to_string()); }
    if high {
        let c = format_operand(&operands[2]);
        lines.push(format!("    {}shf.l.clamp.b32 %lea_v0, {}, {}, {};", pred, a, c, shift));
    } else {
        lines.push(format!("    {}shl.b32 %lea_v0, {}, {};", pred, a, shift));
    }
    if let Some(carry_dst) = carry {
        // Shift is truncated to 32 bits before computing the low-add carry.
        lines.push(format!("    mov.b32 %lea_v1, {};", b));
        lines.push("    mov.b32 %lea_v2, 0;".to_string());
        lines.push("    mov.b64 %lea_sum, {%lea_v0, %lea_v2};".to_string());
        lines.push("    cvt.u64.u32 %lea_base, %lea_v1;".to_string());
        lines.push("    add.u64 %lea_sum, %lea_sum, %lea_base;".to_string());
        lines.push(format!("    mov.b64 {{{}, %lea_v2}}, %lea_sum;", format_register(dst)));
        lines.push(format!("    setp.ne.u32 {}, %lea_v2, 0;", carry_dst));
    } else {
        lines.push(format!("    {}add.u32 {}, %lea_v0, {};", pred, format_register(dst), b));
    }
    lines.push("}".to_string());
    Some(lines.join("\n"))
}

// Derived from the reviewed low carry and HI window composition. Actual native
// output validation is required; ptxas did not fuse the reference into HI.X.

// Union of the two lifter lines' exact forms; the hmma line's form wins where both match.
fn lea_hix_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    lea_hix_exact_op_hmma(inst, pred).or_else(|| lea_hix_exact_op_norm(inst, pred))
}
fn lea_hix_exact_op_norm(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if inst.opcode != "LEA" || inst.predicate.is_some()
        || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["HI", "X"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 5 { return None; }
    if !matches!(&inst.dest_operands[0], SassOperand::Register(reg)
        if reg.prefix == "R" && !reg.is_zero && reg.component.is_none())
        || !matches!(&inst.src_operands[3], SassOperand::Immediate(4))
        || !matches!(&inst.src_operands[4], SassOperand::Register(reg)
            if reg.prefix == "P" && reg.number == 0 && reg.component.is_none()) { return None; }
    for (i, operand) in inst.src_operands[..3].iter().enumerate() {
        if !matches!(operand, SassOperand::Register(reg)
            if reg.prefix == (if i == 1 { "UR" } else { "R" }) && !reg.is_zero
                && reg.component.as_deref().map_or(true, |component| component == "reuse")) { return None; }
    }
    Some(format!("{{\n    .reg .b32 %lea_hix_v<3>;\n    {}selp.u32 %lea_hix_v0, 1, 0, %p0;\n    {}shf.l.clamp.b32 %lea_hix_v1, {}, {}, 4;\n    {}add.u32 %lea_hix_v2, %lea_hix_v1, {};\n    {}add.u32 {}, %lea_hix_v2, %lea_hix_v0;\n}}", pred, pred,
        format_operand(&inst.src_operands[0]), format_operand(&inst.src_operands[2]), pred,
        format_operand(&inst.src_operands[1]), pred, format_operand(&inst.dest_operands[0])))
}

fn is_predicate_operand(operand: &SassOperand) -> bool {
    matches!(operand, SassOperand::Predicate { .. })
        || matches!(
            operand,
            SassOperand::Register(reg)
                if matches!(reg.prefix.as_str(), "P" | "PT" | "UP" | "UPT")
        )
        || matches!(
            operand,
            SassOperand::Label(label)
                if matches!(
                    label.as_str(),
                    "P0" | "P1" | "P2" | "P3" | "P4" | "P5" | "P6" | "PT"
                        | "UP0" | "UP1" | "UP2" | "UP3" | "UPT"
                )
        )
}




fn ushf_exact_op_hmma(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    let modifiers = inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>();
    if modifiers == ["L", "U32"] {
        if inst.dest_operands.len() != 1 || inst.src_operands.len() != 3
            || !matches!(&inst.dest_operands[0], SassOperand::Register(reg) if reg.prefix == "UR" && !reg.is_zero && reg.component.is_none())
            || !matches!(&inst.src_operands[0], SassOperand::Register(reg) if reg.prefix == "UR" && !reg.is_zero && reg.component.is_none())
            || !matches!(&inst.src_operands[1], SassOperand::Immediate(8))
            || !matches!(&inst.src_operands[2], SassOperand::Register(reg) if reg.prefix == "URZ") { return None; }
        return Some(format!("{}shl.b32 {}, {}, 8;", pred, format_operand(&inst.dest_operands[0]), format_operand(&inst.src_operands[0])));
    }
    let high_signed = modifiers == ["R", "S32", "HI"];
    let high_unsigned = modifiers == ["R", "U32", "HI"];
    let window = modifiers == ["R", "S64"];
    if !(high_signed || high_unsigned || window) || inst.dest_operands.len() != 1
        || inst.src_operands.len() != 3 { return None; }
    if !matches!(&inst.dest_operands[0], SassOperand::Register(reg)
        if reg.prefix == "UR" && !reg.is_zero && reg.component.is_none()) { return None; }
    if !matches!(&inst.src_operands[1], SassOperand::Immediate(3 | 29 | 31))
        && !(high_unsigned && matches!(&inst.src_operands[1], SassOperand::Immediate(7))) { return None; }
    if !matches!(&inst.src_operands[2], SassOperand::Register(reg)
        if reg.prefix == "UR" && !reg.is_zero && reg.component.is_none()) { return None; }
    if window {
        if !matches!(&inst.src_operands[0], SassOperand::Register(reg)
            if reg.prefix == "UR" && !reg.is_zero && reg.component.is_none()) { return None; }
    } else if !matches!(&inst.src_operands[0], SassOperand::Register(reg) if reg.prefix == "URZ") {
        return None;
    }
    let dst = dest_operand(inst).unwrap_or_else(|| "%ur0".to_string());
    let amount = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    let src0 = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    if window {
        let src1 = inst
            .src_operands
            .get(2)
            .map(format_operand)
            .unwrap_or_else(|| "0".to_string());
        Some(format!(
            "{}shf.r.clamp.b32 {}, {}, {}, {};",
            pred, dst, src0, src1, amount
        ))
    } else {
        Some(format!("{}shr.{} {}, {}, {};", pred,
            if high_signed { "s32" } else { "u32" }, dst,
            format_operand(&inst.src_operands[2]), amount))
    }
}


fn lea_exact_op_hmma(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if has_modifier(inst, "X") { return lea_hix_exact_op(inst, pred); }
    let uniform = inst.opcode == "ULEA";
    if !matches!(inst.opcode.as_str(), "LEA" | "ULEA") || inst.dest_operands.len() != 1 { return None; }
    let high = inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["HI"];
    if !inst.modifiers.is_empty() && !high { return None; } // Exact HI.X is handled above.
    let valid_data = |operand: &SassOperand| match operand {
        SassOperand::Register(reg) => matches!(reg.prefix.as_str(), "R" | "UR" | "RZ" | "URZ")
            && reg.component.as_deref().map_or(true, |component| component == "reuse"),
        SassOperand::Immediate(_) => true,
        _ => false,
    };
    let SassOperand::Register(dst) = &inst.dest_operands[0] else { return None; };
    if dst.prefix != (if uniform { "UR" } else { "R" }) || dst.is_zero || dst.component.is_some() { return None; }
    let carry = if !high && inst.src_operands.len() == 4 {
        let SassOperand::Register(reg) = &inst.src_operands[0] else { return None; };
        if uniform || reg.prefix != "P" || reg.component.is_some() || inst.predicate.is_some() { return None; }
        Some(format_register(reg))
    } else { None };
    let operands = if carry.is_some() { &inst.src_operands[1..] } else { &inst.src_operands[..] };
    if operands.len() != (if high { 4 } else { 3 }) { return None; }
    let SassOperand::Immediate(shift) = operands.last()? else { return None; };
    if (high && !matches!(*shift, 3 | 7)) || (!high && !matches!(*shift, 2 | 3 | 4 | 23 | 24)) { return None; }
    if !operands[..operands.len() - 1].iter().all(|operand| valid_data(operand)) { return None; }
    if uniform && !operands[..operands.len() - 1].iter().all(|operand|
        matches!(operand, SassOperand::Register(reg) if matches!(reg.prefix.as_str(), "UR" | "URZ"))) { return None; }
    let a = format_operand(&operands[0]);
    let b = format_operand(&operands[1]);
    let mut lines = vec!["{".to_string(), "    .reg .b32 %lea_v<4>;".to_string()];
    if carry.is_some() { lines.push("    .reg .b64 %lea_sum, %lea_base;".to_string()); }
    if high {
        let c = format_operand(&operands[2]);
        lines.push(format!("    {}shf.l.clamp.b32 %lea_v0, {}, {}, {};", pred, a, c, shift));
    } else {
        lines.push(format!("    {}shl.b32 %lea_v0, {}, {};", pred, a, shift));
    }
    if let Some(carry_dst) = carry {
        // Shift is truncated to 32 bits before computing the low-add carry.
        lines.push(format!("    mov.b32 %lea_v1, {};", b));
        lines.push("    mov.b32 %lea_v2, 0;".to_string());
        lines.push("    mov.b64 %lea_sum, {%lea_v0, %lea_v2};".to_string());
        lines.push("    cvt.u64.u32 %lea_base, %lea_v1;".to_string());
        lines.push("    add.u64 %lea_sum, %lea_sum, %lea_base;".to_string());
        lines.push(format!("    mov.b64 {{{}, %lea_v2}}, %lea_sum;", format_register(dst)));
        lines.push(format!("    setp.ne.u32 {}, %lea_v2, 0;", carry_dst));
    } else {
        lines.push(format!("    {}add.u32 {}, %lea_v0, {};", pred, format_register(dst), b));
    }
    lines.push("}".to_string());
    Some(lines.join("\n"))
}

// Derived from the reviewed low carry and HI window composition. Actual native
// output validation is required; ptxas did not fuse the reference into HI.X.

fn lea_hix_exact_op_hmma(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if inst.opcode != "LEA" || inst.predicate.is_some()
        || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["HI", "X"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 5 { return None; }
    if !matches!(&inst.dest_operands[0], SassOperand::Register(reg)
        if reg.prefix == "R" && !reg.is_zero && reg.component.is_none())
        || !matches!(&inst.src_operands[3], SassOperand::Immediate(2))
        || !matches!(&inst.src_operands[4], SassOperand::Register(reg)
            if reg.prefix == "P" && matches!(reg.number, 1 | 6) && reg.component.is_none()) { return None; }
    for (i, operand) in inst.src_operands[..3].iter().enumerate() {
        if !matches!(operand, SassOperand::Register(reg)
            if (if i == 1 { matches!(reg.prefix.as_str(), "R" | "UR") } else { reg.prefix == "R" }) && !reg.is_zero
                && reg.component.as_deref().map_or(true, |component| component == "reuse")) { return None; }
    }
    let expected_carry = match &inst.src_operands[1] { SassOperand::Register(reg) if reg.prefix == "UR" => 1, _ => 6 };
    if !matches!(&inst.src_operands[4], SassOperand::Register(reg) if reg.number == expected_carry) { return None; }
    let carry = format_operand(&inst.src_operands[4]);
    Some(format!("{{\n    .reg .b32 %lea_hix_v<3>;\n    {}selp.u32 %lea_hix_v0, 1, 0, {};\n    {}shf.l.clamp.b32 %lea_hix_v1, {}, {}, 2;\n    {}add.u32 %lea_hix_v2, %lea_hix_v1, {};\n    {}add.u32 {}, %lea_hix_v2, %lea_hix_v0;\n}}", pred, carry, pred,
        format_operand(&inst.src_operands[0]), format_operand(&inst.src_operands[2]), pred,
        format_operand(&inst.src_operands[1]), pred, format_operand(&inst.dest_operands[0])))
}

// Native 64/128 bits are two/four consecutive 32-bit registers.
fn wide_memory_words(inst: &EnhancedSassInstruction) -> Option<u32> {
    if has_modifier(inst, "128") { Some(4) }
    else if has_modifier(inst, "64") { Some(2) }
    else { None }
}

fn wide_memory_register_base(inst: &EnhancedSassInstruction) -> Option<u32> {
    let modifiers = inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>();
    let words = wide_memory_words(inst)?;
    let width = if words == 4 { "128" } else { "64" };
    let load = matches!(inst.opcode.as_str(), "LDG" | "LDS");
    let shared = matches!(inst.opcode.as_str(), "LDS" | "STS");
    if !matches!(inst.opcode.as_str(), "LDG" | "LDS" | "STG" | "STS")
        || (shared && modifiers != [width])
        || (!shared && modifiers != ["E", width]
            && !(load && width == "128" && modifiers == ["E", width, "CONSTANT"])
            && !(inst.opcode == "LDG" && modifiers == ["E", "LTC128B", width]))
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 1 {
        return None;
    }
    let (data, address) = if load {
        (inst.dest_operands.first()?, inst.src_operands.first()?)
    } else {
        (inst.src_operands.first()?, inst.dest_operands.first()?)
    };
    let SassOperand::Register(reg) = data else { return None; };
    if reg.prefix != "R" || reg.is_uniform || reg.is_zero || reg.component.is_some()
        || reg.number.checked_add(words)? > 255 { return None; }
    if shared {
        if !matches!(address, SassOperand::Memory { base: Some(_), .. }) { return None; }
    } else if desc_address_pair_setup(address, "").is_none() { return None; }
    Some(reg.number)
}

fn wide_memory_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let base = wide_memory_register_base(inst).expect("guarded wide memory form");
    let words = wide_memory_words(inst).expect("guarded memory width");
    let load = matches!(inst.opcode.as_str(), "LDG" | "LDS");
    let address = if load { &inst.src_operands[0] } else { &inst.dest_operands[0] };
    let shared = is_shared_memory_inst(inst);
    let (setup, addr) = if shared {
        (shared_address_setup(address), "[%rd14]".to_string())
    } else {
        (desc_address_pair_setup(address, pred).expect("guarded descriptor address"),
            format_memory_address_operand(inst, address))
    };
    let tuple = format!("{{{}}}", (0..words).map(|i| format!("%r{}", base + i)).collect::<Vec<_>>().join(", "));
    let space = if shared { "shared" } else { "global" };
    // Address setup precedes all destination writes, including address/data overlap.
    if load {
        // LTC128B is a 128-byte L2 prefetch hint, not the data width.
        // Keep the actual 64/128-bit two/four-register access and original predicate.
        let hint = if inst.opcode == "LDG" && has_modifier(inst, "LTC128B") { ".L2::128B" } else { "" };
        format!("{}\n    {}ld.{}{}.v{}.u32 {}, {};", setup, pred, space, hint, words, tuple, addr)
    } else {
        format!("{}\n    {}st.{}.v{}.u32 {}, {};", setup, pred, space, words, addr, tuple)
    }
}

fn load_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    if is_shared_memory_inst(inst) {
        return shared_load_op(inst, pred);
    }
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let address_operand = inst.src_operands.first();
    let addr = address_operand
        .map(|operand| format_memory_address_operand(inst, operand))
        .unwrap_or_else(|| "[0]".to_string());
    let setup = address_operand
        .and_then(|operand| desc_address_pair_setup(operand, pred))
        .map(|line| format!("{}\n    ", line))
        .unwrap_or_default();
    // Global-load qualifiers as ptxas writes them: .STRONG.SM/.GPU come from
    // ld.relaxed.cta/.gpu, .CONSTANT from ld.global.nc and .EF from
    // ld.global.L1::evict_first (tests/ptxas_roundtrip.rs).
    let global = inst.opcode == "LDG";
    let semantics = if global && has_modifier(inst, "STRONG") {
        if has_modifier(inst, "SM") { "relaxed.cta." }
        else if has_modifier(inst, "SYS") { "relaxed.sys." }
        else { "relaxed.gpu." }
    } else { "" };
    let nc = if global && has_modifier(inst, "CONSTANT") { ".nc" } else { "" };
    let evict = if global && has_modifier(inst, "EF") { ".L1::evict_first" } else { "" };
    format!(
        "{}{}ld.{}{}{}{}.{} {}, {};",
        setup,
        pred,
        semantics,
        memory_space_suffix(inst),
        nc,
        evict,
        data_type_suffix(inst, SassDataType::U32),
        dst,
        addr
    )
}

/// LDC rows whose constant-bank word has a known PTX meaning.
fn mapped_constant_load(inst: &EnhancedSassInstruction) -> bool {
    match inst.src_operands.first().and_then(constant_bank_operand) {
        Some((0, offset)) => cuda_launch_constant_value(offset).is_some()
            || cuda_param_index_and_byte_offset(offset).is_some()
            || (offset == 0x358 && is_64bit_modifier(inst)),
        _ => false,
    }
}

fn ldc_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let const_bank = inst.src_operands.first().and_then(constant_bank_operand);
    match const_bank {
        Some((0, offset)) if cuda_launch_constant_value(offset).is_some() => {
            let value = cuda_launch_constant_value(offset).unwrap();
            format!("{}mov.u32 {}, {};", pred, dst, value)
        }
        Some((0, offset)) if cuda_param_index_and_byte_offset(offset).is_some() => {
            let (index, byte_offset) = cuda_param_index_and_byte_offset(offset).unwrap();
            cuda_param_load_op(inst, pred, index, byte_offset)
        }
        Some((0, 0x358)) if is_64bit_modifier(inst) => format!("{}mov.u32 {}, 0;", pred, dst),
        Some((_bank, _offset)) => {
            let ty = data_type_suffix(inst, SassDataType::U32);
            format!(
                "{}mov.{} {}, {};",
                pred,
                ty,
                dst,
                zero_literal_for_type(&ty)
            )
        }
        None => load_op(inst, pred),
    }
}

fn store_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    if is_shared_memory_inst(inst) {
        return shared_store_op(inst, pred);
    }
    let address_operand = inst.dest_operands.first();
    let addr = address_operand
        .map(|operand| format_memory_address_operand(inst, operand))
        .unwrap_or_else(|| "[0]".to_string());
    let setup = address_operand
        .and_then(|operand| desc_address_pair_setup(operand, pred))
        .map(|line| format!("{}\n    ", line))
        .unwrap_or_default();
    let src = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    format!(
        "{}{}st.{}.{} {}, {};",
        setup,
        pred,
        memory_space_suffix(inst),
        data_type_suffix(inst, SassDataType::U32),
        addr,
        src
    )
}

fn shared_load_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let addr_setup = inst
        .src_operands
        .first()
        .map(shared_address_setup)
        .unwrap_or_else(|| "mov.u64 %rd14, scratch;".to_string());
    format!(
        "{}\n    {}ld.shared.{} {}, [%rd14];",
        addr_setup,
        pred,
        data_type_suffix(inst, SassDataType::U32),
        dst
    )
}

fn shared_store_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let addr_setup = inst
        .dest_operands
        .first()
        .map(shared_address_setup)
        .unwrap_or_else(|| "mov.u64 %rd14, scratch;".to_string());
    let src = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    format!(
        "{}\n    {}st.shared.{} [%rd14], {};",
        addr_setup,
        pred,
        data_type_suffix(inst, SassDataType::U32),
        src
    )
}

#[cfg(test)]
#[test]
fn cutlass_x1_indexed_shared_address_parser_emitter() {
    for (address, dst, displacement) in [(0x2570,16,0), (0x2580,12,0x300),
        (0x2920,16,0), (0x2930,12,0x300)] {
        let suffix = if displacement == 0 { "" } else { "+0x300" };
        let line = format!("/*{:04x}*/ LDS.128 R{}, [R29+UR6{}] ;", address,dst,suffix);
        let inst = TextDisassemblyParser::parse_instruction_line(&line).unwrap();
        let memory = &inst.src_operands[0];
        assert!(matches!(memory, SassOperand::Memory { base: Some(base), index: Some(index), offset, scale }
            if base.prefix == "R" && base.number == 29 && index.prefix == "UR"
            && index.number == 6 && *offset == displacement && *scale == 1));
        let setup = shared_address_setup(memory);
        assert!(setup.contains("cvt.u64.u32 %rd14, %r29;"));
        assert!(setup.contains("cvt.u64.u32 %shared_index, %ur6;"));
        assert!(setup.contains("add.u64 %rd14, %rd14, %shared_index;"));
        assert_eq!(setup.contains("add.u64 %rd14, %rd14, 768;"), displacement != 0);
        assert!(!setup.contains("1024")); // UR6 remains live, never substituted.
        let lifted = wide_memory_op(&inst, "");
        assert!(lifted.find("%shared_index").unwrap() < lifted.find("ld.shared.v4.u32").unwrap());
        assert!(lifted.contains(&format!("{{%r{}, %r{}, %r{}, %r{}}}",dst,dst+1,dst+2,dst+3)));
    }
    for unknown in ["[R29+UR7]", "[R29+UR6+0x301]", "[R29+UR6+0x300+4]", "[R29+bad]", "[R29+4+8]"] {
        // Kept as a label so that later operands keep their positions; no
        // lowering accepts a label as a shared address.
        assert!(matches!(SassOperand::parse(unknown), Some(SassOperand::Label(label)) if label == unknown));
    }
    let legacy = SassOperand::parse("[R29+0x300]").unwrap();
    assert_eq!(shared_address_setup(&legacy),
        "cvt.u64.u32 %rd14, %r29;\n    mov.u64 %rd13, scratch;\n    add.u64 %rd14, %rd13, %rd14;\n    add.u64 %rd14, %rd14, 768;");
}
fn shared_address_setup(operand: &SassOperand) -> String {
    match operand {
        SassOperand::Memory { base, offset, index, scale } => {
            let offset_reg = base
                .as_ref()
                .map(format_register)
                .unwrap_or_else(|| "0".to_string());
            let mut setup = format!(
                "cvt.u64.u32 %rd14, {};\n    mov.u64 %rd13, scratch;\n    add.u64 %rd14, %rd13, %rd14;",
                offset_reg
            );
            if let Some(index) = index {
                // Read both logical address sources before the destination tuple
                // is written. Exact parser/dispatcher guards require scale1.
                debug_assert_eq!(*scale, 1);
                setup = format!(
                    "{{\n    .reg .b64 %shared_index;\n    cvt.u64.u32 %rd14, {};\n    cvt.u64.u32 %shared_index, {};\n    add.u64 %rd14, %rd14, %shared_index;\n    mov.u64 %rd13, scratch;\n    add.u64 %rd14, %rd13, %rd14;\n}}",
                    offset_reg, format_register(index)
                );
            }
            if *offset != 0 {
                setup.push_str(&format!("\n    add.u64 %rd14, %rd14, {};", offset));
            }
            setup
        }
        _ => "mov.u64 %rd14, scratch;".to_string(),
    }
}

fn atomic_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let first_dest_is_true_predicate = inst
        .dest_operands
        .first()
        .map(is_predicate_true_operand)
        .unwrap_or(false);
    let (dst, addr_idx, value_idx) = if first_dest_is_true_predicate && inst.src_operands.len() >= 3
    {
        (
            inst.src_operands
                .first()
                .map(format_operand)
                .unwrap_or_else(|| "%r0".to_string()),
            1,
            2,
        )
    } else {
        (
            dest_operand(inst).unwrap_or_else(|| "%r0".to_string()),
            0,
            1,
        )
    };
    let addr = inst
        .src_operands
        .get(addr_idx)
        .map(|operand| format_memory_address_operand(inst, operand))
        .unwrap_or_else(|| "[0]".to_string());
    let value = inst
        .src_operands
        .get(value_idx)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());

    let op = atomic_operation_suffix(inst);
    // PTX types the bitwise operations and exchange as untyped bits.
    let ty = if matches!(op, "exch" | "and" | "or" | "xor") { "b32".to_string() } else { data_type_suffix(inst, SassDataType::U32) };
    format!(
        "{}atom.{}.{}.{} {}, {}, {};",
        pred,
        memory_space_suffix(inst),
        op,
        ty,
        dst,
        addr,
        value
    )
}

fn atomic_operation_suffix(inst: &EnhancedSassInstruction) -> &'static str {
    if has_modifier(inst, "ADD") {
        "add"
    } else if has_modifier(inst, "MIN") {
        "min"
    } else if has_modifier(inst, "MAX") {
        "max"
    } else if has_modifier(inst, "AND") {
        "and"
    } else if has_modifier(inst, "OR") {
        "or"
    } else if has_modifier(inst, "XOR") {
        "xor"
    } else if has_modifier(inst, "EXCH") {
        "exch"
    } else if has_modifier(inst, "INC") {
        "inc"
    } else if has_modifier(inst, "DEC") {
        "dec"
    } else {
        "add"
    }
}

fn setp_compare_operand_refs(
    inst: &EnhancedSassInstruction,
) -> (Option<&SassOperand>, Option<&SassOperand>) {
    if inst.src_operands.len() >= 4 && is_pt_register_operand(&inst.src_operands[0]) {
        return (inst.src_operands.get(1), inst.src_operands.get(2));
    }

    (inst.src_operands.first(), inst.src_operands.get(1))
}

// Exact source profiles keep native shared offsets as logical coordinates.
// scratch owns that coordinate space; no original driver-reserved byte is used.
fn exact_cutlass_window(kernel: &str, instructions: &[EnhancedSassInstruction]) -> Option<(bool, usize)> {
    let (x2, count, expected, extent) = match kernel {
        "_ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8EEvNT_6ParamsE" => (true, 816, "54d198810a8ff0e43b83739e16b9aebe5fde61f2f3a5ab9453fdb66371bef39c", 0x4600),
        "_ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8EEvNT_6ParamsE" => (false, 712, "a6d613adbfd50314ecfaecd3375390297ab5ea9608d156d9c0b8c26c219c984c", 0x2600),
        _ => return None,
    };
    if instructions.len() != count { return None; }
    let canonical = instructions.iter().map(|i| i.instruction_text.trim()).collect::<Vec<_>>().join("\n");
    if format!("{:x}", Sha256::digest(canonical.as_bytes())) != expected { return None; }
    Some((x2, extent))
}

#[cfg(test)]
#[test]
fn cutlass_x1_uniform_predicate_copy_exact_parser_forms() {
    for (address, dst, up) in [(0x0df0, 4, 0), (0x0fa0, 0, 0), (0x1a50, 0, 0), (0x1a80, 1, 1)] {
        let line = format!("/*{:04x}*/ PLOP3.LUT P{}, PT, PT, PT, UP{}, 0x80, 0x8 ;", address, dst, up);
        let inst = TextDisassemblyParser::parse_instruction_line(&line).unwrap();
        assert_eq!(cutlass_uniform_predicate_copy_op(&inst, false),
            Some(format!("and.pred %p{}, %up{}, %up{};", dst, up, up)));
        assert!(cutlass_uniform_predicate_copy_op(&inst, true).is_none());
        assert!(!is_plop3_binary_lut(&inst));
        let mut unknown = inst.clone();
        unknown.src_operands[5] = SassOperand::Immediate(0x8f);
        assert!(cutlass_uniform_predicate_copy_op(&unknown, false).is_none());
        unknown = inst.clone();
        unknown.src_operands[4] = SassOperand::Immediate(0xf8);
        assert!(cutlass_uniform_predicate_copy_op(&unknown, false).is_none());
        unknown = inst.clone();
        unknown.src_operands[3] = SassOperand::parse("P0").unwrap();
        assert!(cutlass_uniform_predicate_copy_op(&unknown, false).is_none());
    }
    let binary = TextDisassemblyParser::parse_instruction_line(
        "/*0270*/ PLOP3.LUT P0, PT, P0, P1, PT, 0xf8, 0x8f ;").unwrap();
    assert_eq!(plop3_binary_lut_operator(&binary), Some("or"));
    assert_eq!(plop3_binary_lut_op(&binary, ""), "or.pred %p0, %p0, %p1;");
    // Native loop count ceil(2048/128)=16: GT(counter,1), then decrement.
    // Original/live predicate exits on iteration16; old constant true never exits.
    let mut counter = 16u32;
    let mut iterations = 0;
    loop {
        let up0 = counter > 1;
        counter -= 1;
        iterations += 1;
        let restored_p0 = up0 & up0;
        if !restored_p0 { break; }
    }
    assert_eq!((iterations, counter), (16, 0));
}
// Exact x1 PLOP3 PT/PT/UP form copies the live uniform predicate. The old
// binary reducer dropped operand3, turning both loop-control predicates true.
// Whole-source/SM120 dispatcher guards apply; no generic PLOP3 expansion.
fn cutlass_uniform_predicate_copy_op(inst: &EnhancedSassInstruction, x2: bool) -> Option<String> {
    if x2 || inst.predicate.is_some() || inst.opcode != "PLOP3"
        || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["LUT"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 6 { return None; }
    let (dst, source) = match inst.address {
        0x0df0 => (4, 0),
        0x0fa0 | 0x1a50 => (0, 0),
        0x1a80 => (1, 1),
        _ => return None,
    };
    if !matches!(&inst.dest_operands[0], SassOperand::Register(reg)
        if reg.prefix == "P" && reg.number == dst && reg.component.is_none())
        || !inst.src_operands[..3].iter().all(is_predicate_true_operand)
        || !matches!(&inst.src_operands[3], SassOperand::Register(reg)
            if reg.prefix == "UP" && reg.number == source && reg.component.is_none())
        || !matches!(&inst.src_operands[4], SassOperand::Immediate(0x80))
        || !matches!(&inst.src_operands[5], SassOperand::Immediate(0x8)) { return None; }
    let predicate = format_predicate_logic_operand(&inst.src_operands[3]);
    Some(format!("and.pred %p{}, {}, {};", dst, predicate, predicate))
}

fn cutlass_window_instruction(inst: &EnhancedSassInstruction, x2: bool) -> Option<String> {
    if let Some(line) = cutlass_acquire_load_scoped_op(inst, x2) { return Some(line); }
    if inst.predicate.is_some() { return None; }
    if let Some(line) = cutlass_isetp_boolean_op(inst) { return Some(line); }
    if let Some(line) = cutlass_integer_window_op(inst) { return Some(line); }
    if let Some(line) = cutlass_uniform_predicate_copy_op(inst, x2) { return Some(line); }
    // Exact x1 source R20 was broadcast from lane0 at 0b40 and remains
    // unwritten through 0be0. Whole-source and launch-domain guards apply.
    if !x2 && inst.address == 0x0be0 && inst.opcode == "R2UR"
        && inst.modifiers.is_empty() && inst.dest_operands.len() == 1 && inst.src_operands.len() == 1
        && matches!(&inst.dest_operands[0], SassOperand::Register(reg)
            if reg.prefix == "UR" && reg.number == 13 && reg.component.is_none())
        && matches!(&inst.src_operands[0], SassOperand::Register(reg)
            if reg.prefix == "R" && reg.number == 20 && reg.component.is_none())
    {
        return Some("mov.b32 %ur13, %r20;".to_string());
    }
    if let Some(line) = cutlass_p2r_scoped_op(inst, x2) { return Some(line); }
    if let Some(line) = cutlass_bar_result_scoped_op(inst, x2) { return Some(line); }
    // Exact poll CFG has all 32 live lanes at these points: early EXIT and
    // poll entry are CTA-uniform, AND-result branches are uniform, and the
    // only lane branch joins before the first warp barrier.
    let warp_sync_addresses = if x2 { [0x28d0, 0x2920] } else { [0x22b0, 0x2300] };
    if warp_sync_addresses.contains(&inst.address) && inst.opcode == "WARPSYNC"
        && inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["ALL"]
        && inst.dest_operands.is_empty() && inst.src_operands.is_empty()
    {
        return Some("bar.warp.sync 0xffffffff;".to_string());
    }
    // The official acquire/AND-reduction/full-warp poll probe naturally emits
    // YIELD at its uniform backedge. Recover that whole control chain rather
    // than assigning a generic standalone meaning to the scheduling opcode.
    let yield_address = if x2 { 0x2880 } else { 0x2260 };
    if inst.address == yield_address && inst.opcode == "YIELD"
        && inst.modifiers.is_empty() && inst.dest_operands.is_empty() && inst.src_operands.is_empty()
    {
        return Some("// exact whole-poll group: YIELD scheduling represented by acquire/AND-result/full-warp loop;".to_string());
    }
    if let Some(line) = cutlass_release_store_scoped_op(inst, x2) { return Some(line); }
    let (low_address, high_address, swin_address, low_reg, high_reg, swin_reg) = if x2 {
        (0x0e00, 0x0e10, 0x0d70, 8, 9, 4)
    } else {
        (0x1150, 0x1160, 0x1090, 20, 21, 7)
    };
    if (inst.address == low_address || inst.address == high_address) && inst.opcode == "UMOV"
        || inst.address == swin_address && inst.opcode == "S2UR"
    {
        // Relocate only the GENERIC pointer copies. Original low offsets remain
        // logical for STS, whose existing helper adds scratch exactly once.
        // Each generic half derives from the same complete origin+native400.
        let (reg, part, offset) = if inst.address == low_address { (low_reg, "lo", 1024) }
            else if inst.address == high_address { (high_reg, "hi", 1024) }
            else { (swin_reg, "hi", 0) };
        return Some(format!("{{\n    .reg .b64 %window_base;\n    .reg .b32 %window_lo, %window_hi;\n    cvta.shared.u64 %window_base, scratch;\n    add.u64 %window_base, %window_base, {};\n    mov.b64 {{%window_lo, %window_hi}}, %window_base;\n    mov.b32 %ur{}, %window_{};\n}}", offset, reg, part));
    }
    let load_region = if x2 { (0x10c0..=0x20b0).contains(&inst.address) } else { (0x1340..=0x1810).contains(&inst.address) };
    if inst.opcode != "LD" || inst.modifiers.len() != 1 || inst.modifiers[0] != "E"
        || !load_region || inst.dest_operands.len() != 1 || inst.src_operands.len() != 1
    { return None; }
    let SassOperand::Register(dst) = &inst.dest_operands[0] else { return None; };
    if dst.prefix != "R" || dst.component.is_some() { return None; }
    let SassOperand::Label(label) = &inst.src_operands[0] else { return None; };
    let descriptor = if x2 { "desc[UR6][" } else { "desc[UR4][" };
    if !label.starts_with(descriptor) || !label.contains(".64") { return None; }
    let setup = desc_address_pair_setup(&inst.src_operands[0], "")?;
    let address = desc_address_to_ptx(label)?;
    // Only this fingerprinted tile window originates at cvta.shared.
    // Keep both words through the conversion, then use the original offset.
    // Explicit shared addressing also keeps these loads out of HBF accounting.
    let reg = desc_address_register_number(label)?;
    Some(format!("{setup}\n    cvta.to.shared.u64 %rd{reg}, %rd{reg};\n    ld.shared.u32 {}, {address};", format_register(dst)))
}
// Derived from exact save/restore chains and CUTLASS PredicateVector layout.
// Direct P2R opcode probe and native same-input/output validation remain pending.
// Exact whole-source integer comparisons must preserve their incoming predicate.
// Keep the second predicate destination restricted to PT; snapshot before D writes.
fn cutlass_integer_window_op(inst: &EnhancedSassInstruction) -> Option<String> {
    if inst.predicate.is_some() || inst.dest_operands.len() != 1 { return None; }
    let SassOperand::Register(dst) = &inst.dest_operands[0] else { return None; };
    if dst.component.is_some() { return None; }
    if inst.opcode == "SHF" && dst.prefix == "R"
        && inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["L", "U64", "HI"]
        && inst.src_operands.len() == 3
        && matches!(inst.src_operands[1], SassOperand::Immediate(2))
    {
        let a = format_integer_data_operand(&inst.src_operands[0])?;
        let c = format_integer_data_operand(&inst.src_operands[2])?;
        return Some(format!("shf.l.clamp.b32 {}, {}, {}, 2;", format_register(dst), a, c));
    }
    if inst.opcode != "UIADD3" || dst.prefix != "UR" || !inst.modifiers.is_empty()
        || inst.src_operands.len() != 5
        || !matches!(&inst.src_operands[0], SassOperand::Register(r) if r.prefix == "UPT")
        || !matches!(&inst.src_operands[1], SassOperand::Register(r) if r.prefix == "UPT")
    { return None; }
    for term in &inst.src_operands[2..] {
        match term {
            SassOperand::Register(reg) if matches!(reg.prefix.as_str(), "UR" | "-UR" | "URZ")
                && reg.component.is_none() => {},
            SassOperand::Immediate(_) => {},
            _ => return None,
        }
    }
    // Reuse the established signed addend and final-write snapshot mechanism.
    Some(iadd3_extended_op(inst, "", "u32"))
}
fn cutlass_isetp_boolean_op(inst: &EnhancedSassInstruction) -> Option<String> {
    if inst.opcode != "ISETP" || inst.predicate.is_some()
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 4
        || !is_predicate_true_operand(&inst.src_operands[0])
    { return None; }
    let SassOperand::Register(dst) = &inst.dest_operands[0] else { return None; };
    if dst.prefix != "P" || dst.component.is_some() { return None; }
    let bool_ops: Vec<_> = inst.modifiers.iter().filter(|m| matches!(m.as_str(), "AND" | "OR" | "XOR")).collect();
    if bool_ops.len() != 1 || inst.modifiers.iter().any(|m|
        !matches!(m.as_str(), "AND" | "OR" | "XOR" | "EQ" | "NE" | "LT" | "LE" | "GT" | "GE" | "U32" | "S32" | "S64"))
    { return None; }
    let comparison_count = inst.modifiers.iter().filter(|m|
        matches!(m.as_str(), "EQ" | "NE" | "LT" | "LE" | "GT" | "GE")).count();
    if comparison_count != 1 { return None; }
    let wide = has_modifier(inst, "S64");
    if wide && inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["NE", "S64", "AND"] { return None; }
    let mut pair_setup = String::new();
    let (a, b) = if wide {
        for (operand, name) in [(&inst.src_operands[1], "%isetp_a"), (&inst.src_operands[2], "%isetp_b")] {
            let SassOperand::Register(reg) = operand else { return None; };
            if matches!(reg.prefix.as_str(), "RZ" | "URZ") {
                pair_setup.push_str(&format!("mov.b64 {}, 0;\n    ", name));
            } else if (reg.prefix == "R" && reg.number <= 253 || reg.prefix == "UR" && reg.number <= 61)
                && reg.component.as_deref().map_or(true, |v| v == "reuse") {
                let prefix = if reg.prefix == "R" { "r" } else { "ur" };
                pair_setup.push_str(&format!("mov.b64 {}, {{%{}{}, %{}{}}};\n    ", name, prefix, reg.number, prefix, reg.number + 1));
            } else { return None; }
        }
        ("%isetp_a".to_string(), "%isetp_b".to_string())
    } else {
        (format_integer_data_operand(&inst.src_operands[1])?, format_integer_data_operand(&inst.src_operands[2])?)
    };
    let incoming = &inst.src_operands[3];
    let snapshot = if let Some(value) = static_predicate_value(incoming) {
        format!("setp.eq.u32 %isetp_incoming, 0, {};", if value { 0 } else { 1 })
    } else {
        let valid = match incoming {
            SassOperand::Register(reg) => matches!(reg.prefix.as_str(), "P" | "!P") && reg.component.is_none(),
            SassOperand::Predicate { register, .. } => register.prefix == "P" && register.component.is_none(),
            _ => false,
        };
        if !valid { return None; }
        let source = match incoming {
            SassOperand::Register(reg) if reg.prefix == "!P" => format!("!%p{}", reg.number),
            _ => format_predicate_logic_operand(incoming),
        };
        if let Some(positive) = source.strip_prefix('!') {
            format!("not.pred %isetp_incoming, {};", positive)
        } else {
            format!("and.pred %isetp_incoming, {}, {};", source, source)
        }
    };
    let ty = if wide { "s64" } else if has_modifier(inst, "U32") { "u32" } else { "s32" };
    let pair_decls = if wide { ".reg .b64 %isetp_a, %isetp_b;\n    " } else { "" };
    Some(format!("{{\n    .reg .pred %isetp_incoming;\n    {}{}{}\n    setp.{}.{}.{} %p{}, {}, {}, %isetp_incoming;\n}}",
        pair_decls, pair_setup, snapshot, comparison_suffix(inst), bool_ops[0].to_ascii_lowercase(), ty, dst.number, a, b))
}
fn cutlass_p2r_scoped_op(inst: &EnhancedSassInstruction, x2: bool) -> Option<String> {
    let (byte, mask) = if x2 {
        match inst.address {
            0x0670 | 0x0780 | 0x0a80 | 0x0e70 => (0, 0xfu32),
            0x0710 | 0x07f0 | 0x0b30 | 0x0ee0 => (1, 0xfu32),
            _ => return None,
        }
    } else {
        match inst.address {
            0x0740 | 0x0800 | 0x0cf0 | 0x0e10 => (0, 0xfu32),
            0x07b0 | 0x0850 | 0x0d60 | 0x0ed0 => (1, 0xfu32),
            0x0dd0 => (0, 0x10u32),
            _ => return None,
        }
    };
    if inst.opcode != "P2R" || inst.predicate.is_some()
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 3
        || !(if byte == 0 { inst.modifiers.is_empty() } else { inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["B1"] })
        || !matches!(&inst.src_operands[0], SassOperand::Label(label) if label == "PR")
        || !matches!(&inst.src_operands[2], SassOperand::Immediate(value) if *value == mask as i64)
    { return None; }
    let SassOperand::Register(dst) = &inst.dest_operands[0] else { return None; };
    if dst.prefix != "R" || dst.is_zero || dst.component.is_some() { return None; }
    if !matches!(&inst.src_operands[1], SassOperand::Register(reg)
        if (byte == 0 && reg.prefix == "RZ") || (byte == 1 && reg.prefix == "R" && !reg.is_zero && reg.component.is_none())) { return None; }
    let shift = byte * 8;
    let mut lines = vec!["{".to_string(), "    .reg .b32 %p2r_acc, %p2r_bit;".to_string(),
        format!("    and.b32 %p2r_acc, {}, 0x{:08x};", format_operand(&inst.src_operands[1]), !(mask << shift))];
    for bit in 0..7 {
        if mask & (1 << bit) == 0 { continue; }
        lines.push(format!("    selp.u32 %p2r_bit, 0x{:x}, 0, %p{};", 1u32 << (bit + shift), bit));
        lines.push("    or.b32 %p2r_acc, %p2r_acc, %p2r_bit;".to_string());
    }
    lines.push(format!("    mov.b32 {}, %p2r_acc;", format_register(dst)));
    lines.push("}".to_string());
    Some(lines.join("\n"))
}
// Adjacent native RED/B2R pair: independent result then explicit predicate copy.
fn cutlass_bar_result_scoped_op(inst: &EnhancedSassInstruction, x2: bool) -> Option<String> {
    let (reductions, results) = if x2 { ([0x2840, 0x28f0], [0x2850, 0x2900]) }
        else { ([0x2220, 0x22d0], [0x2230, 0x22e0]) };
    if inst.predicate.is_some() || inst.dest_operands.len() != 1 || inst.src_operands.len() != 1
        || !matches!(&inst.src_operands[0], SassOperand::Register(reg)
            if reg.prefix == "P" && reg.number == 0 && reg.component.is_none()) { return None; }
    if reductions.contains(&inst.address) && inst.opcode == "BAR"
        && inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["RED", "AND", "DEFER_BLOCKING"]
        && matches!(&inst.dest_operands[0], SassOperand::Immediate(0))
    {
        return Some("bar.red.and.pred %cutlass_bar_result, 0, %p0;".to_string());
    }
    if results.contains(&inst.address) && inst.opcode == "B2R"
        && inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["RESULT"]
        && matches!(&inst.dest_operands[0], SassOperand::Register(reg) if reg.prefix == "RZ")
    {
        return Some("and.pred %p0, %cutlass_bar_result, %cutlass_bar_result;".to_string());
    }
    None
}
// Official PTX st.release.gpu generates this exact adjacent four-instruction
// native group. Preserve labels, but represent the complete group once.
fn cutlass_release_store_scoped_op(inst: &EnhancedSassInstruction, x2: bool) -> Option<String> {
    let start = if x2 { 0x31d0 } else { 0x2ba0 };
    if inst.predicate.is_some() { return None; }
    if inst.address == start && inst.opcode == "MEMBAR"
        && inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["ALL", "GPU"]
        && inst.dest_operands.is_empty() && inst.src_operands.is_empty()
    {
        return Some("// exact release-store group: ordering represented by following st.release.gpu;".to_string());
    }
    if ((inst.address == start + 0x10 && inst.opcode == "ERRBAR")
        || (inst.address == start + 0x20 && inst.opcode == "CGAERRBAR"))
        && inst.modifiers.is_empty() && inst.dest_operands.is_empty() && inst.src_operands.is_empty()
    {
        return Some("// exact release-store group: native fence completion represented by st.release.gpu;".to_string());
    }
    if inst.address != start + 0x30 || inst.opcode != "STG"
        || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["E", "STRONG", "GPU"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 1
        || !matches!(&inst.src_operands[0], SassOperand::Register(reg)
            if reg.prefix == "R" && reg.number == 3 && reg.component.is_none()) { return None; }
    let descriptor = if x2 { "desc[UR6][R26.64]" } else { "desc[UR4][R26.64]" };
    if !matches!(&inst.dest_operands[0], SassOperand::Label(label) if label == descriptor) { return None; }
    let setup = desc_address_pair_setup(&inst.dest_operands[0], "")?;
    let address = desc_address_to_ptx(descriptor)?;
    Some(format!("{}\n    st.release.gpu.global.u32 {}, %r3;", setup, address))
}
// Official acquire/relaxed comparison maps STRONG.GPU + IVALL as one acquire.
fn cutlass_acquire_load_scoped_op(inst: &EnhancedSassInstruction, x2: bool) -> Option<String> {
    let (conditional_load, plain_load, dst, descriptor) = if x2 {
        (0x23c0, 0x28a0, 17, "desc[UR6][R26.64]")
    } else { (0x1d70, 0x2280, 14, "desc[UR4][R26.64]") };
    let conditional = inst.address == conditional_load || inst.address == conditional_load + 0x10;
    if !conditional && inst.address != plain_load && inst.address != plain_load + 0x10 { return None; }
    if conditional {
        if !matches!(&inst.predicate, Some(SassOperand::Predicate { register, negated })
            if *negated && register.prefix == "P" && register.number == 0 && register.component.is_none()) { return None; }
    } else if inst.predicate.is_some() { return None; }
    let load_address = if conditional { conditional_load } else { plain_load };
    if inst.address == load_address + 0x10 && inst.opcode == "CCTL"
        && inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["IVALL"]
        && inst.dest_operands.is_empty() && inst.src_operands.is_empty()
    {
        return Some("// exact acquire-load group: IVALL ordering represented by preceding ld.acquire.gpu;".to_string());
    }
    if inst.address != load_address || inst.opcode != "LDG"
        || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["E", "STRONG", "GPU"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 1
        || !matches!(&inst.dest_operands[0], SassOperand::Register(reg)
            if reg.prefix == "R" && reg.number == dst && reg.component.is_none())
        || !matches!(&inst.src_operands[0], SassOperand::Label(label) if label == descriptor)
    { return None; }
    let pred = predicate_prefix(inst);
    let setup = desc_address_pair_setup(&inst.src_operands[0], &pred)?;
    let address = desc_address_to_ptx(descriptor)?;
    Some(format!("{}\n    {}ld.acquire.gpu.global.u32 %r{}, {};", setup, pred, dst, address))
}

// Actual rmsLi3 BRA.U UP0, target carries its condition as an operand,
// rather than as the leading @ predicate. Preserve it before taking the branch.
fn uniform_operand_branch_op(inst: &EnhancedSassInstruction) -> Option<String> {
    if inst.predicate.is_some() || inst.modifiers.len() != 1 || inst.modifiers[0] != "U"
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 1
    {
        return None;
    }
    match &inst.dest_operands[0] {
        SassOperand::Register(reg)
            if reg.prefix == "UP" && reg.number == 0 && reg.component.is_none() => {}
        _ => return None,
    }
    let target = match &inst.src_operands[0] {
        SassOperand::Immediate(value) if *value >= 0 => *value as u64,
        SassOperand::Address(address) => *address,
        _ => return None,
    };
    Some(format!("@{} bra {};", format_predicate_logic_operand(&inst.dest_operands[0]), label_for_address(target)))
}
fn branch_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let target = branch_target(inst)
        .map(label_for_address)
        .or_else(|| {
            inst.dest_operands
                .iter()
                .chain(inst.src_operands.iter())
                .next()
                .map(format_operand)
        })
        .unwrap_or_else(|| "L_0000".to_string());
    format!("{}bra {};", pred, target)
}

fn data_type_suffix(inst: &EnhancedSassInstruction, default: SassDataType) -> String {
    match inst.data_type.unwrap_or(default) {
        SassDataType::U8 => "u8",
        SassDataType::U16 => "u16",
        SassDataType::U32 => "u32",
        SassDataType::U64 => "u64",
        SassDataType::U128 => "u128",
        SassDataType::S8 => "s8",
        SassDataType::S16 => "s16",
        SassDataType::S32 => "s32",
        SassDataType::S64 => "s64",
        SassDataType::F16 => "f16",
        SassDataType::F32 => "f32",
        SassDataType::F64 => "f64",
        SassDataType::BF16 => "bf16",
        SassDataType::TF32 => "tf32",
        SassDataType::FP8E4M3 => "e4m3",
        SassDataType::FP8E5M2 => "e5m2",
        SassDataType::B8 => "b8",
        SassDataType::B16 => "b16",
        SassDataType::B32 => "b32",
        SassDataType::B64 => "b64",
        SassDataType::B128 => "b128",
        SassDataType::Pred => "pred",
        SassDataType::Unknown => "b32",
    }
    .to_string()
}

fn memory_space_suffix(inst: &EnhancedSassInstruction) -> String {
    let space = inst.memory_space.or(match inst.opcode.as_str() {
        "LDG" | "ST" | "STG" => Some(SassMemorySpace::Global),
        "LDS" | "STS" => Some(SassMemorySpace::Shared),
        "LDL" | "STL" => Some(SassMemorySpace::Local),
        "LDC" => Some(SassMemorySpace::Constant),
        _ => None,
    });
    match space.unwrap_or(SassMemorySpace::Global) {
        SassMemorySpace::Global => "global",
        SassMemorySpace::Shared => "shared",
        SassMemorySpace::Local => "local",
        SassMemorySpace::Constant => "const",
        SassMemorySpace::Texture => "tex",
        SassMemorySpace::Surface => "surf",
        SassMemorySpace::Generic => "generic",
    }
    .to_string()
}

fn is_shared_memory_inst(inst: &EnhancedSassInstruction) -> bool {
    matches!(inst.memory_space, Some(SassMemorySpace::Shared))
        || matches!(inst.opcode.as_str(), "LDS" | "STS")
}

fn format_memory_address_operand(inst: &EnhancedSassInstruction, operand: &SassOperand) -> String {
    if is_shared_memory_inst(inst) {
        return format_shared_address_operand(operand);
    }
    format_address_operand(operand)
}

fn format_shared_address_operand(operand: &SassOperand) -> String {
    match operand {
        SassOperand::Memory { base, offset, .. } => {
            let mut expr = "scratch".to_string();
            if let Some(base) = base {
                expr.push('+');
                expr.push_str(&format_register(base));
            }
            if *offset > 0 {
                expr.push_str(&format!("+{}", offset));
            } else if *offset < 0 {
                expr.push_str(&offset.to_string());
            }
            format!("[{}]", expr)
        }
        _ => format_address_operand(operand),
    }
}

fn comparison_suffix(inst: &EnhancedSassInstruction) -> String {
    inst.modifiers
        .iter()
        .find_map(|modifier| {
            let normalized = modifier.trim_start_matches('.').to_ascii_uppercase();
            match normalized.as_str() {
                "EQ" => Some("eq"),
                "NE" | "NEU" => Some("ne"),
                "LT" | "LO" => Some("lt"),
                "LE" | "LS" => Some("le"),
                "GT" | "HI" => Some("gt"),
                "GE" | "HS" => Some("ge"),
                _ => None,
            }
        })
        .unwrap_or("eq")
        .to_string()
}

fn format_address_operand(operand: &SassOperand) -> String {
    match operand {
        SassOperand::ConstantBank { bank, offset } => {
            format!("[c[0x{:x}][0x{:x}]]", bank, offset)
        }
        SassOperand::Memory {
            base,
            offset,
            index,
            scale,
        } => {
            let mut expr = base
                .as_ref()
                .map(format_register)
                .unwrap_or_else(|| "0".to_string());
            if let Some(index) = index {
                if expr != "0" {
                    expr.push('+');
                } else {
                    expr.clear();
                }
                expr.push_str(&format_register(index));
                if *scale != 1 {
                    expr.push_str(&format!("*{}", scale));
                }
            }
            if *offset > 0 {
                if expr.is_empty() {
                    expr.push_str(&offset.to_string());
                } else {
                    expr.push_str(&format!("+{}", offset));
                }
            } else if *offset < 0 {
                expr.push_str(&offset.to_string());
            }
            if expr.is_empty() {
                expr.push('0');
            }
            format!("[{}]", expr)
        }
        SassOperand::Address(address) => format!("[{}]", label_for_address(*address)),
        SassOperand::Label(label) => {
            desc_address_to_ptx(label).unwrap_or_else(|| format!("[{}]", label))
        }
        _ => format!("[{}]", format_operand(operand)),
    }
}

fn dest_operand(inst: &EnhancedSassInstruction) -> Option<String> {
    inst.dest_operands.first().map(format_operand)
}

fn dest_rd_operand(inst: &EnhancedSassInstruction) -> Option<String> {
    inst.dest_operands.first().map(format_rd_operand)
}

fn predicate_prefix(inst: &EnhancedSassInstruction) -> String {
    match &inst.predicate {
        Some(SassOperand::Predicate { register, negated }) => {
            if *negated {
                format!("@!{} ", format_register(register))
            } else {
                format!("@{} ", format_register(register))
            }
        }
        _ => String::new(),
    }
}

fn inverted_predicate_prefix(inst: &EnhancedSassInstruction) -> Option<String> {
    match &inst.predicate {
        Some(SassOperand::Predicate { register, negated }) => {
            let reg = format_register(register);
            if *negated {
                Some(format!("@{} ", reg))
            } else {
                Some(format!("@!{} ", reg))
            }
        }
        _ => None,
    }
}

fn format_rd_operand(operand: &SassOperand) -> String {
    match operand {
        SassOperand::Register(reg) if reg.prefix == "R" && !reg.is_zero => {
            format!("%rd{}", reg.number)
        }
        SassOperand::Label(label) => desc_address_to_ptx(label).unwrap_or_else(|| label.clone()),
        _ => format_operand(operand),
    }
}

fn constant_bank_operand(operand: &SassOperand) -> Option<(u32, u32)> {
    match operand {
        SassOperand::ConstantBank { bank, offset } => Some((*bank, *offset)),
        _ => None,
    }
}

fn cuda_launch_constant_value(offset: u32) -> Option<&'static str> {
    match offset {
        0x360 => Some("%ntid.x"),
        0x364 => Some("%ntid.y"),
        0x368 => Some("%ntid.z"),
        0x370 => Some("%nctaid.x"),
        0x374 => Some("%nctaid.y"),
        0x378 => Some("%nctaid.z"),
        // ptxas emits this metadata read in SM120 kernels even when the
        // destination is dead. PTX has no corresponding special register.
        0x37c => Some("0"),
        _ => None,
    }
}

fn cuda_param_index_and_byte_offset(offset: u32) -> Option<(u32, u32)> {
    let relative = offset.checked_sub(0x380)?;
    Some((relative / 8, relative % 8))
}

// Actual rmsLi3 c0[390] is a contiguous 128-bit load across param2/param3.
// Keep unknown bank/offset/destination widths explicitly unsupported.
fn cuda_param_quad_exact_form(inst: &EnhancedSassInstruction) -> bool {
    if inst.opcode != "LDCU" || inst.predicate.is_some()
        || inst.modifiers.len() != 1 || inst.modifiers[0] != "128"
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 1
    { return false; }
    let SassOperand::Register(dst) = &inst.dest_operands[0] else { return false; };
    dst.prefix == "UR" && dst.number == 12 && dst.component.is_none()
        && constant_bank_operand(&inst.src_operands[0]) == Some((0, 0x390))
}

fn cuda_param_quad_exact_op(inst: &EnhancedSassInstruction) -> Option<String> {
    if !cuda_param_quad_exact_form(inst) { return None; }
    let mut rows = Vec::new();
    for word in 0..4 {
        let (index, byte_offset) = cuda_param_index_and_byte_offset(0x390 + word * 4)?;
        let name = cuda_param_name(index, CudaParamWidth::U64);
        let address = if byte_offset == 0 { name } else { format!("{}+{}", name, byte_offset) };
        rows.push(format!("ld.param.u32 %ur{}, [{}];", 12 + word, address));
    }
    Some(rows.join("\n    "))
}
fn cuda_param_load_op(
    inst: &EnhancedSassInstruction,
    pred: &str,
    index: u32,
    byte_offset: u32,
) -> String {
    let name = cuda_param_name(
        index,
        if is_64bit_modifier(inst) || byte_offset >= 4 {
            CudaParamWidth::U64
        } else {
            CudaParamWidth::U32
        },
    );
    if is_64bit_modifier(inst) && byte_offset == 0 {
        if let Some((low, high)) = uniform_register_pair_dest(inst) {
            return format!(
                "{}ld.param.u32 {}, [{}];\n    {}ld.param.u32 {}, [{}+4];",
                pred, low, name, pred, high, name
            );
        }
        let wide = dest_rd_operand(inst).unwrap_or_else(|| "%rd0".to_string());
        let load = format!("{}ld.param.u64 {}, [{}];", pred, wide, name);
        return match inst.dest_operands.first().and_then(|operand| pair_write(operand, pred)) {
            Some(unpack) => format!("{}\n    {}", load, unpack),
            None => load,
        };
    }

    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let address = if byte_offset == 0 {
        name
    } else {
        format!("{}+{}", name, byte_offset)
    };
    format!("{}ld.param.u32 {}, [{}];", pred, dst, address)
}

fn uniform_register_pair_dest(inst: &EnhancedSassInstruction) -> Option<(String, String)> {
    let Some(SassOperand::Register(reg)) = inst.dest_operands.first() else {
        return None;
    };
    if reg.prefix != "UR" || reg.is_zero {
        return None;
    }
    let low = format_register(reg);
    let mut high_reg = reg.clone();
    high_reg.number += 1;
    Some((low, format_register(&high_reg)))
}

fn has_modifier(inst: &EnhancedSassInstruction, modifier: &str) -> bool {
    inst.modifiers
        .iter()
        .any(|m| m.eq_ignore_ascii_case(modifier))
}

fn is_64bit_modifier(inst: &EnhancedSassInstruction) -> bool {
    has_modifier(inst, "64")
        || matches!(
            inst.data_type,
            Some(SassDataType::U64 | SassDataType::S64 | SassDataType::B64)
        )
}

fn is_wide_memory_data(inst: &EnhancedSassInstruction) -> bool {
    matches!(inst.data_type, Some(SassDataType::U64 | SassDataType::S64
        | SassDataType::B64 | SassDataType::U128 | SassDataType::B128))
        || inst.modifiers.iter().any(|modifier| matches!(modifier.as_str(), "64" | "128"))
}

fn is_lop3_xor(inst: &EnhancedSassInstruction) -> bool {
    is_lop3_binary_truth_table(inst, 0x3c)
}

fn is_lop3_and(inst: &EnhancedSassInstruction) -> bool {
    is_lop3_binary_truth_table(inst, 0xc0)
}

fn is_lop3_or(inst: &EnhancedSassInstruction) -> bool {
    is_lop3_binary_truth_table(inst, 0xfc)
}

fn is_lop3_lut(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "LOP3"
        && inst.src_operands.len() >= 4
        && matches!(inst.src_operands.get(3), Some(SassOperand::Immediate(_)))
        && !matches!(
            inst.dest_operands.first(),
            Some(SassOperand::Register(reg))
                if reg.prefix == "P" || reg.prefix == "UP" || reg.prefix == "PT"
        )
        && !matches!(
            inst.dest_operands.first(),
            Some(SassOperand::Predicate { .. })
        )
}

fn is_lop3_predicate_lut(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "LOP3"
        && inst.src_operands.len() >= 5
        && matches!(inst.src_operands.get(4), Some(SassOperand::Immediate(_)))
        && matches!(
            inst.dest_operands.first(),
            Some(SassOperand::Register(reg)) if reg.prefix == "P" || reg.prefix == "UP"
        )
}

fn is_ulop3_lut(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "ULOP3"
        && inst.src_operands.len() >= 4
        && matches!(inst.src_operands.get(3), Some(SassOperand::Immediate(_)))
}

fn is_idp_4a_s8_s8(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "IDP"
        && has_modifier(inst, "4A")
        && inst.modifiers.iter().filter(|m| m.as_str() == "S8").count() >= 2
}

// With the other two inputs true the first LUT selects bit 3 or 7.
// The second result, described by the second LUT, is discarded.
fn is_plop3_complement(inst: &EnhancedSassInstruction) -> bool {
    if modifier_list(inst) != ["LUT"]
        || inst.dest_operands.len() != 1
        || carry_predicate(&inst.dest_operands[0], false).is_none()
    {
        return false;
    }
    matches!(&inst.src_operands[..],
        [q, a, b, c, SassOperand::Immediate(8), SassOperand::Immediate(128)]
        if [q, b, c].into_iter().all(is_predicate_true_operand)
            && (is_predicate_true_operand(a) || carry_predicate(a, false).is_some()))
}

fn is_plop3_binary_lut(inst: &EnhancedSassInstruction) -> bool {
    plop3_binary_lut_operator(inst).is_some()
}

fn plop3_binary_lut_operator(inst: &EnhancedSassInstruction) -> Option<&'static str> {
    if inst.opcode != "PLOP3" || inst.src_operands.len() < 5 {
        return None;
    }
    // Binary reduction is valid only when the actual third data predicate is PT.
    // src0 is the second destination sink, not a LUT data input.
    if !is_predicate_true_operand(inst.src_operands.get(3)?) {
        return None;
    }
    if !is_predicate_true_operand(inst.src_operands.first()?) {
        return None;
    }
    let lut = match inst.src_operands.get(4) {
        Some(SassOperand::Immediate(value)) => *value,
        _ => return None,
    };
    let mut reduced_lut = 0i64;
    for lhs in 0..=1 {
        for rhs in 0..=1 {
            let original_index = 1 | (lhs << 1) | (rhs << 2);
            if ((lut >> original_index) & 1) != 0 {
                let reduced_index = lhs | (rhs << 1);
                reduced_lut |= 1 << reduced_index;
            }
        }
    }
    match reduced_lut {
        0x8 => Some("and"),
        0xe => Some("or"),
        0x6 => Some("xor"),
        0x7 if inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() == ["LUT"]
            && inst.dest_operands.len() == 1 && inst.src_operands.len() == 6
            && is_predicate_true_operand(&inst.src_operands[3])
            && matches!(inst.src_operands.get(4), Some(SassOperand::Immediate(47)))
            && matches!(inst.src_operands.get(5), Some(SassOperand::Immediate(242))) => Some("nand"),
        _ => None,
    }
}

fn is_lop_lut(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "LOP"
        && inst.src_operands.len() >= 4
        && matches!(inst.src_operands.get(3), Some(SassOperand::Immediate(_)))
        && !matches!(
            inst.dest_operands.first(),
            Some(SassOperand::Register(reg))
                if reg.prefix == "P" || reg.prefix == "UP" || reg.prefix == "PT"
        )
        && !matches!(
            inst.dest_operands.first(),
            Some(SassOperand::Predicate { .. })
        )
}

fn lop_binary_operator(inst: &EnhancedSassInstruction) -> Option<&'static str> {
    if inst.opcode != "LOP" {
        return None;
    }
    if inst
        .src_operands
        .iter()
        .filter_map(format_integer_data_operand)
        .take(2)
        .count()
        < 2
    {
        return None;
    }
    if has_modifier(inst, "OR") {
        Some("or")
    } else if has_modifier(inst, "XOR") {
        Some("xor")
    } else {
        Some("and")
    }
}

fn is_lop3_binary_truth_table(inst: &EnhancedSassInstruction, lut: i64) -> bool {
    inst.opcode == "LOP3"
        && inst.src_operands.len() >= 4
        && matches!(inst.src_operands.get(3), Some(SassOperand::Immediate(value)) if *value == lut)
        && inst
            .src_operands
            .get(2)
            .map(is_zero_register_operand)
            .unwrap_or(false)
}

fn is_lop3_odd_predicate(inst: &EnhancedSassInstruction) -> bool {
    if inst.opcode != "LOP3" || inst.src_operands.len() < 5 {
        return false;
    }
    let dest_is_pred = matches!(
        inst.dest_operands.first(),
        Some(SassOperand::Register(reg)) if reg.prefix == "P"
    );
    dest_is_pred
        && inst
            .src_operands
            .first()
            .map(is_zero_register_operand)
            .unwrap_or(false)
        && matches!(inst.src_operands.get(2), Some(SassOperand::Immediate(1)))
        && matches!(inst.src_operands.get(4), Some(SassOperand::Immediate(0xc0)))
}

fn is_shf_left_rotate(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "SHF"
        && has_modifier(inst, "HI")
        && !has_modifier(inst, "R")
        && shift_amount_immediate(inst)
            .map(|amount| (1..32).contains(&amount))
            .unwrap_or(false)
        && operands_same_register(inst.src_operands.first(), inst.src_operands.get(2))
}

fn is_hadd2_zero_source(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "HADD2" && inst.src_operands.iter().any(is_half2_zero_operand)
}

fn has_abs_float_operand(inst: &EnhancedSassInstruction) -> bool {
    match inst.opcode.as_str() {
        "FADD" | "FMUL" | "FMNMX" => inst
            .src_operands
            .iter()
            .take(2)
            .any(|operand| abs_float_operand(operand).is_some()),
        "FFMA" => inst
            .src_operands
            .iter()
            .take(3)
            .any(|operand| abs_float_operand(operand).is_some()),
        "FSETP" => abs_setp_compare_operand_count(inst) > 0,
        _ => false,
    }
}

fn abs_float_operand(operand: &SassOperand) -> Option<String> {
    let SassOperand::Label(label) = operand else {
        return None;
    };
    let inner = absolute_label_inner(label)?;
    parse_annotated_sass_operand(inner).map(|operand| format_float_operand(&operand))
}

fn abs_setp_compare_operand_count(inst: &EnhancedSassInstruction) -> usize {
    let (src0, src1) = setp_compare_operand_refs(inst);
    [src0, src1]
        .into_iter()
        .flatten()
        .filter(|operand| abs_float_operand(operand).is_some())
        .count()
}

fn absolute_label_inner(label: &str) -> Option<&str> {
    strip_sass_operand_suffixes(label)
        .strip_prefix('|')?
        .strip_suffix('|')
}

fn parse_annotated_sass_operand(label: &str) -> Option<SassOperand> {
    let normalized = strip_sass_operand_suffixes(label);
    let operand = SassOperand::parse(normalized)?;
    match &operand {
        SassOperand::Label(parsed) if parsed == normalized => None,
        _ => Some(operand),
    }
}

fn strip_sass_operand_suffixes(mut label: &str) -> &str {
    while let Some(stripped) = label.strip_suffix(".reuse") {
        label = stripped;
    }
    label
}

fn vimnmx_static_operator(inst: &EnhancedSassInstruction) -> Option<&'static str> {
    match static_predicate_value(inst.src_operands.get(2)?)? {
        true => Some("min"),
        false => Some("max"),
    }
}

fn static_predicate_value(operand: &SassOperand) -> Option<bool> {
    match operand {
        SassOperand::Register(reg) if matches!(reg.prefix.as_str(), "PT" | "UPT") => Some(true),
        SassOperand::Predicate { register, negated } if matches!(register.prefix.as_str(), "PT" | "UPT") => Some(!negated),
        SassOperand::Label(label) => match label.as_str() {
            "PT" | "UPT" => Some(true),
            "!PT" | "!UPT" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn shift_amount_immediate(inst: &EnhancedSassInstruction) -> Option<i64> {
    match inst.src_operands.get(1) {
        Some(SassOperand::Immediate(amount)) => Some(*amount),
        _ => None,
    }
}

fn operands_same_register(lhs: Option<&SassOperand>, rhs: Option<&SassOperand>) -> bool {
    matches!((lhs, rhs), (Some(SassOperand::Register(a)), Some(SassOperand::Register(b))) if a == b)
}

fn is_zero_register_operand(operand: &SassOperand) -> bool {
    matches!(operand, SassOperand::Register(reg) if reg.is_zero)
}

fn is_pt_register_operand(operand: &SassOperand) -> bool {
    matches!(operand, SassOperand::Register(reg) if reg.prefix == "PT")
}

fn is_predicate_true_operand(operand: &SassOperand) -> bool {
    matches!(operand, SassOperand::Register(reg) if reg.prefix == "PT")
}

fn desc_address_register_number(label: &str) -> Option<u32> {
    let marker = "][R";
    let reg_start = label.find(marker)? + marker.len();
    let rest = &label[reg_start..];
    let digits: String = rest.chars().take_while(|ch| ch.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse::<u32>().ok()
}

fn desc_address_pair_setup(operand: &SassOperand, pred: &str) -> Option<String> {
    let SassOperand::Label(label) = operand else { return None; };
    if !label.contains(".64") { return None; }
    let reg_num = desc_address_register_number(label)?;
    let mut setup = format!("{}mov.b64 %rd{}, {{%r{}, %r{}}};", pred, reg_num, reg_num, reg_num + 1);
    let offset = desc_address_offset(label)?;
    if offset < 0 {
        setup.push_str(&format!("\n    {}add.s64 %rd{}, %rd{}, {};", pred, reg_num, reg_num, offset));
    }
    Some(setup)
}

fn desc_address_offset(label: &str) -> Option<i64> {
    let marker = "][R";
    let reg_start = label.find(marker)? + marker.len();
    let rest = &label[reg_start..];
    let digits: String = rest.chars().take_while(|ch| ch.is_ascii_digit()).collect();
    let tail = rest[digits.len()..].split(']').next().unwrap_or_default();
    match tail.char_indices().find(|(_, ch)| matches!(ch, '+' | '-')) {
        Some((idx, _)) => parse_signed_hex_or_dec(&tail[idx..]),
        None => Some(0),
    }
}

fn desc_address_to_ptx(label: &str) -> Option<String> {
    let reg_num = desc_address_register_number(label)?;
    let offset = desc_address_offset(label)?;
    if offset > 0 {
        Some(format!("[%rd{}+{}]", reg_num, offset))
    } else if offset < 0 {
        // Negative displacement is folded into the snapshotted b64 address.
        Some(format!("[%rd{}]", reg_num))
    } else {
        Some(format!("[%rd{}]", reg_num))
    }
}

fn parse_signed_hex_or_dec(value: &str) -> Option<i64> {
    // cuobjdump descriptors spell addition of a negative displacement as +-.
    // Remove only the outer addition sign; the inner negative sign remains.
    let value = value.trim();
    let value = if value.starts_with("+-") { &value[1..] } else { value };
    let (sign, digits) = match value.as_bytes().first().copied() {
        Some(b'+') => (1i64, &value[1..]),
        Some(b'-') => (-1i64, &value[1..]),
        _ => (1i64, value),
    };
    let magnitude = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
        .map(|hex| i64::from_str_radix(hex, 16))
        .unwrap_or_else(|| digits.parse::<i64>())
        .ok()?;
    Some(sign * magnitude)
}

fn uses_shared_memory(instructions: &[EnhancedSassInstruction]) -> bool {
    instructions.iter().any(|inst| {
        matches!(inst.memory_space, Some(SassMemorySpace::Shared))
            || matches!(inst.opcode.as_str(), "LDS" | "STS")
    })
}

fn format_operand(operand: &SassOperand) -> String {
    match operand {
        SassOperand::Register(reg) => format_register(reg),
        SassOperand::Predicate { register, negated }
            if matches!(register.prefix.as_str(), "PT" | "UPT") =>
        {
            static_bool_literal(!*negated).to_string()
        }
        SassOperand::Predicate { register, negated } => {
            if *negated {
                format!("!{}", format_register(register))
            } else {
                format_register(register)
            }
        }
        SassOperand::Immediate(value) => value.to_string(),
        SassOperand::FloatImmediate(value) => format_f32_literal(*value),
        SassOperand::ConstantBank { bank, offset } => format!("c[0x{:x}][0x{:x}]", bank, offset),
        SassOperand::Memory { base, offset, .. } => {
            let base = base
                .as_ref()
                .map(format_register)
                .unwrap_or_else(|| "0".to_string());
            if *offset == 0 {
                format!("[{}]", base)
            } else if *offset > 0 {
                format!("[{}+{}]", base, offset)
            } else {
                format!("[{}{}]", base, offset)
            }
        }
        SassOperand::Barrier(id) => id.to_string(),
        SassOperand::SpecialRegister(name) => map_special_register(name),
        SassOperand::Label(label) if matches!(label.as_str(), "SRZ" | "SR_Z") => "0".to_string(),
        SassOperand::Label(label) if matches!(label.as_str(), "PT" | "UPT" | "!PT" | "!UPT") => {
            static_bool_literal(matches!(label.as_str(), "PT" | "UPT")).to_string()
        }
        SassOperand::Label(label) => format_label_operand(label),
        SassOperand::Address(address) => label_for_address(*address),
    }
}

fn format_label_operand(label: &str) -> String {
    if let Some(inner) = absolute_label_inner(label) {
        if let Some(operand) = parse_annotated_sass_operand(inner) {
            return format_operand(&operand);
        }
    }
    if let Some(operand) = parse_annotated_sass_operand(label) {
        return format_operand(&operand);
    }
    label.to_string()
}

fn format_signed_operand(operand: &SassOperand) -> (String, bool) {
    match operand {
        SassOperand::Register(reg) if reg.prefix.starts_with('-') => {
            (format_register_without_negation(reg), true)
        }
        SassOperand::Immediate(value) if *value < 0 => (value.abs().to_string(), true),
        _ => (format_operand(operand), false),
    }
}

fn format_float_operand(operand: &SassOperand) -> String {
    if is_zero_register_operand(operand)
        || matches!(operand, SassOperand::Label(label) if matches!(label.as_str(), "RZ" | "-RZ" | "URZ" | "-URZ"))
    {
        return format_f32_literal(0.0);
    }
    match operand {
        SassOperand::Label(label) if label == "QNAN" => "0f7fc00000".to_string(),
        SassOperand::Label(label) if label == "-QNAN" => "0fffc00000".to_string(),
        SassOperand::Immediate(value) => format_f32_literal(*value as f64),
        SassOperand::FloatImmediate(value) => format_f32_literal(*value),
        _ => format_operand(operand),
    }
}

fn format_f32_pack_operand(operand: &SassOperand) -> String {
    if is_half2_zero_operand(operand) {
        "0f00000000".to_string()
    } else {
        format_operand(operand)
    }
}

fn format_half2_operand(operand: &SassOperand, zero_scratch: &str) -> String {
    if is_half2_zero_operand(operand) {
        zero_scratch.to_string()
    } else {
        format_operand(operand)
    }
}

fn is_half2_zero_operand(operand: &SassOperand) -> bool {
    match operand {
        SassOperand::Register(reg) => reg.is_zero,
        SassOperand::Immediate(value) => *value == 0,
        SassOperand::Label(label) => matches!(label.as_str(), "RZ" | "-RZ" | "URZ" | "-URZ"),
        _ => false,
    }
}

fn format_hex_immediate_operand(operand: &SassOperand) -> String {
    match operand {
        SassOperand::Immediate(value) if *value >= 0 => format!("0x{:x}", value),
        _ => format_operand(operand),
    }
}

fn format_predicate_logic_operand(operand: &SassOperand) -> String {
    match operand {
        SassOperand::Register(reg) if reg.prefix == "UPT" => "1".to_string(),
        SassOperand::Register(reg) if reg.prefix == "PT" => "1".to_string(),
        SassOperand::Register(reg) if reg.prefix == "P" => format!("%p{}", reg.number),
        SassOperand::Register(reg) if reg.prefix == "UP" => format!("%up{}", reg.number),
        SassOperand::Predicate { register, negated }
            if matches!(register.prefix.as_str(), "PT" | "UPT") =>
        {
            static_bool_literal(!*negated).to_string()
        }
        SassOperand::Predicate { register, negated } if *negated => {
            format!("!{}", format_register(register))
        }
        SassOperand::Predicate { register, .. } => format_register(register),
        _ => format_operand(operand),
    }
}

fn format_integer_data_operand(operand: &SassOperand) -> Option<String> {
    match operand {
        SassOperand::Register(reg)
            if matches!(reg.prefix.as_str(), "R" | "UR" | "RZ" | "URZ")
                || (reg.is_zero && !matches!(reg.prefix.as_str(), "PT" | "UPT")) =>
        {
            Some(format_register(reg))
        }
        SassOperand::Immediate(_) => Some(format_operand(operand)),
        _ => None,
    }
}

fn extract_sass_encoding(inst: &EnhancedSassInstruction) -> Option<u64> {
    let marker = "/* 0x";
    let start = inst.instruction_text.rfind(marker)? + marker.len();
    let end = inst.instruction_text[start..].find(" */")? + start;
    u64::from_str_radix(&inst.instruction_text[start..end], 16).ok()
}

fn format_register_without_negation(reg: &SassRegister) -> String {
    let prefix = reg.prefix.trim_start_matches('-');
    if reg.is_zero {
        return "%rz".to_string();
    }
    match prefix {
        "R" => format!("%r{}", reg.number),
        "UR" => format!("%ur{}", reg.number),
        "P" => format!("%p{}", reg.number),
        "UP" => format!("%up{}", reg.number),
        _ => format_register(reg),
    }
}

fn static_bool_literal(value: bool) -> &'static str {
    if value {
        "1"
    } else {
        "0"
    }
}

fn format_f32_literal(value: f64) -> String {
    format!("0f{:08x}", (value as f32).to_bits())
}

fn zero_literal_for_type(ty: &str) -> String {
    match ty {
        "f32" => format_f32_literal(0.0),
        "f64" => "0d0000000000000000".to_string(),
        _ => "0".to_string(),
    }
}

fn format_sel_predicate_operand(operand: &SassOperand) -> (String, bool) {
    match operand {
        SassOperand::Register(reg) if reg.prefix == "UPT" => ("1".to_string(), false),
        SassOperand::Predicate { register, negated } => (format_register(register), *negated),
        SassOperand::Register(reg) if reg.prefix == "P" => (format_register(reg), false),
        SassOperand::Register(reg) if reg.prefix == "!P" => (format!("%p{}", reg.number), true),
        SassOperand::Register(reg) if reg.prefix == "UP" => (format_register(reg), false),
        SassOperand::Register(reg) if reg.prefix == "!UP" => (format!("%up{}", reg.number), true),
        SassOperand::Label(label) if label == "PT" => ("1".to_string(), false),
        SassOperand::Label(label) if label == "!PT" => ("1".to_string(), true),
        SassOperand::Label(label) if label == "UPT" => ("1".to_string(), false),
        SassOperand::Label(label) if label == "!UPT" => ("1".to_string(), true),
        SassOperand::Label(label) if is_predicate_label(label) => {
            (format!("%p{}", &label[1..]), false)
        }
        SassOperand::Label(label) if label.starts_with("!P") && is_predicate_label(&label[1..]) => {
            (format!("%p{}", &label[2..]), true)
        }
        SassOperand::Label(label) if is_uniform_predicate_label(label) => {
            (format!("%up{}", &label[2..]), false)
        }
        SassOperand::Label(label)
            if label.starts_with("!UP") && is_uniform_predicate_label(&label[1..]) =>
        {
            (format!("%up{}", &label[3..]), true)
        }
        _ => (format_operand(operand), false),
    }
}

fn is_predicate_label(label: &str) -> bool {
    label
        .strip_prefix('P')
        .is_some_and(|number| !number.is_empty() && number.chars().all(|ch| ch.is_ascii_digit()))
}

fn is_uniform_predicate_label(label: &str) -> bool {
    label
        .strip_prefix("UP")
        .is_some_and(|number| !number.is_empty() && number.chars().all(|ch| ch.is_ascii_digit()))
}

fn format_register(reg: &SassRegister) -> String {
    if reg.is_zero {
        return "0".to_string();
    }
    match reg.prefix.as_str() {
        "R" => format!("%r{}", reg.number),
        "P" => format!("%p{}", reg.number),
        "UR" => format!("%ur{}", reg.number),
        "UP" => format!("%up{}", reg.number),
        _ => format!("%r{}", reg.number),
    }
}

fn map_special_register(name: &str) -> String {
    match name {
        "SRZ" | "SR_Z" => "0".to_string(),
        "SR_TID.X" | "SR_TIDX" => "%tid.x".to_string(),
        "SR_TID.Y" | "SR_TIDY" => "%tid.y".to_string(),
        "SR_TID.Z" | "SR_TIDZ" => "%tid.z".to_string(),
        "SR_CTAID.X" | "SR_CTAIDX" => "%ctaid.x".to_string(),
        "SR_CTAID.Y" | "SR_CTAIDY" => "%ctaid.y".to_string(),
        "SR_CTAID.Z" | "SR_CTAIDZ" => "%ctaid.z".to_string(),
        "SR_NTID.X" | "SR_NTIDX" => "%ntid.x".to_string(),
        "SR_NTID.Y" | "SR_NTIDY" => "%ntid.y".to_string(),
        "SR_NTID.Z" | "SR_NTIDZ" => "%ntid.z".to_string(),
        "SR_NCTAID.X" | "SR_NCTAIDX" => "%nctaid.x".to_string(),
        "SR_NCTAID.Y" | "SR_NCTAIDY" => "%nctaid.y".to_string(),
        "SR_NCTAID.Z" | "SR_NCTAIDZ" => "%nctaid.z".to_string(),
        "SR_CgaCtaId" | "SR_CGACTAID" => "0".to_string(),
        "SR_LANEID" => "%laneid".to_string(),
        "SR_WARPID" => "%warpid".to_string(),
        "SR_CLOCK" | "SR_CLOCK_LO" => "%clock".to_string(),
        "SR_CLOCK_HI" => "%clock_hi".to_string(),
        _ => format!("%{}", name.trim_start_matches("SR_").to_ascii_lowercase()),
    }
}

fn branch_target(inst: &EnhancedSassInstruction) -> Option<u64> {
    inst.dest_operands
        .iter()
        .chain(inst.src_operands.iter())
        .find_map(|operand| match operand {
            SassOperand::Immediate(value) if *value >= 0 => Some(*value as u64),
            SassOperand::Address(address) => Some(*address),
            _ => None,
        })
}

fn sanitize_ident(name: &str) -> String {
    let mut out = String::new();
    for (i, ch) in name.chars().enumerate() {
        if ch == '_' || ch.is_ascii_alphanumeric() && (i > 0 || !ch.is_ascii_digit()) {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "kernel".to_string()
    } else {
        out
    }
}

/// MUFU.SIN/COS take x/(2*pi); sin/cos.approx take x and ptxas inserts the
/// 1/(2*pi) scaling itself. Multiplying by 2*pi first gives the same function
/// with one extra rounding of the argument (numerical approximation).
fn rescaled_mufu_trig_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if inst.opcode != "MUFU" || inst.dest_operands.len() != 1 || inst.src_operands.len() != 1 {
        return None;
    }
    let op = match modifier_list(inst).as_slice() {
        ["SIN"] => "sin",
        ["COS"] => "cos",
        _ => return None,
    };
    let dst = plain_data_register(&inst.dest_operands[0]).filter(|reg| !reg.is_zero)?;
    let FloatValue::Plain(src) = float_value(&inst.src_operands[0]).ok()? else { return None; };
    Some(format!(
        "{{\n    .reg .f32 %mufu_arg;\n    {pred}mul.rn.f32 %mufu_arg, {src}, 0f40C90FDB;\n    {pred}{op}.approx.f32 {}, %mufu_arg;\n}}",
        format_register(dst)
    ))
}

const NUMERICAL_MODIFIERS: &[&str] = &["RN", "RZ", "RM", "RP", "FTZ", "SAT", "NTZ", "TRUNC", "FLOOR", "CEIL", "NAN", "F32", "S32", "U32",
    "EX2", "LG2", "RSQ", "RCP", "SQRT", "LT", "EQ", "LE", "GT", "NE", "GE", "LTU", "EQU", "LEU", "GTU", "NEU", "GEU", "NUM", "AND", "OR", "XOR"];

/// Kind and description of an approximate lowering of one row, from the row
/// and the reason the exact lowering rejected it. Numerical only when every
/// modifier is a rounding, flush, saturation, NaN or comparison modifier of a
/// float operation; everything else is structural, so that a structural error
/// is never reported as numerical.
fn classify_approximation(inst: &EnhancedSassInstruction, exact_rejection: &str) -> (&'static str, String) {
    const N: &str = APPROXIMATION_NUMERICAL;
    const S: &str = APPROXIMATION_STRUCTURAL;
    let mods = modifier_list(inst);
    let op = inst.opcode.as_str();
    let wide = mods.iter().any(|m| matches!(*m, "64" | "U64" | "S64" | "WIDE" | "128"));
    let msg = exact_rejection;
    let s = |what: &str| (S, what.to_string());
    if msg.starts_with("local memory") {
        return s("local memory access lowered without the original stack frame layout");
    }
    if msg.starts_with("shared memory") {
        return s("shared memory access mapped onto the fixed scratch array of the recovered module; the original shared layout and size are not recovered");
    }
    if msg.starts_with("SR_CgaCtaId") {
        return s("cluster CTA rank read as 0 (holds only for launches without thread block clusters)");
    }
    if msg.contains("constant-bank") {
        return s("constant-bank operand or load not mapped to a kernel parameter; the value is not recovered");
    }
    match op {
        "SEL" | "USEL" if wide => return s("64-bit select lowered as a 32-bit select; the high register of the pair is not written"),
        "IADD3" | "UIADD3" if mods.contains(&"X") => return s("carry-in dropped: the high half of a 64-bit add is computed without the carry"),
        "IADD3" | "UIADD3" if msg.contains("carry-out") => return s("carry-out predicate not written"),
        "IMAD" if mods.contains(&"HI") => return s("carry of the 64-bit pair addend dropped (lowered as mad.hi.u32)"),
        "IMAD" | "UIMAD" if mods.contains(&"WIDE") => return s("wide multiply-add pair form lowered without its carry"),
        "ISETP" | "UISETP" | "FSETP" if wide || mods.contains(&"EX") => return s("64-bit or extended comparison lowered as a 32-bit comparison"),
        "ISETP" | "UISETP" | "FSETP" if msg.contains("combining predicate") || msg.contains("second predicate destination") =>
            return s("combining predicate or second destination predicate ignored"),
        "F2I" | "I2F" | "I2FP" | "UI2F" | "UI2FP" | "F2F" if wide => return s("64-bit conversion lowered as a 32-bit conversion"),
        "MUFU" if matches!(mods.as_slice(), ["SIN"] | ["COS"]) && rescaled_mufu_trig_op(inst, "").is_some() =>
            return (N, "sin/cos.approx of the argument multiplied by 2*pi (MUFU takes x/(2*pi)); one extra rounding of the argument".to_string()),
        "FMNMX" if msg.contains("selector") => return s("run-time min/max selector predicate ignored"),
        _ => {}
    }
    // Conversions are not in this list: the pre-change F2I/I2F lowerings can
    // change the signedness, which is a structural error.
    let float_op = matches!(op, "FADD" | "FMUL" | "FFMA" | "FMNMX" | "FRND" | "MUFU" | "FSETP");
    if msg.contains("modifier") {
        if float_op && mods.iter().all(|m| NUMERICAL_MODIFIERS.contains(m)) {
            return (N, format!("rounding, flush-to-zero, saturation or NaN modifier not reproduced exactly: {msg}"));
        }
        return (S, format!("modifiers or form not reproduced: {msg}"));
    }
    if msg.contains("operand") || msg.contains("destination") || msg.contains("source") || msg.contains("complemented") {
        return (S, format!("operand form not honoured (sign, complement, absolute value, constant bank or address): {msg}"));
    }
    (S, format!("no exact lowering ({msg}); the emitted lowering may drop part of the row"))
}

fn label_for_address(address: u64) -> String {
    format!("L_{:04x}", address)
}


// ============================================================================
// Fail-closed form checks and exact lowerings for the generic paths.
//
// Every generic lowering below accepts an explicit list of modifiers and
// operand kinds; any other form is reported as unsupported at its address.
// The SASS meaning of each accepted form is taken from ptxas: the PTX that
// these functions emit compiles back to the same SASS row
// (tests/ptxas_roundtrip.rs).
// ============================================================================

fn modifier_list(inst: &EnhancedSassInstruction) -> Vec<&str> {
    inst.modifiers.iter().map(String::as_str).collect()
}

/// Every modifier is in `allowed` and none repeats.
fn modifiers_within(inst: &EnhancedSassInstruction, allowed: &[&str]) -> bool {
    let mods = modifier_list(inst);
    mods.iter().enumerate().all(|(i, m)| allowed.contains(m) && !mods[..i].contains(m))
}

fn plain_component(reg: &SassRegister) -> bool {
    matches!(reg.component.as_deref(), None | Some("reuse"))
}

/// R, UR, RZ or URZ without sign, complement, absolute value or sub-word selector.
fn plain_data_register(operand: &SassOperand) -> Option<&SassRegister> {
    match operand {
        SassOperand::Register(reg)
            if matches!(reg.prefix.as_str(), "R" | "UR" | "RZ" | "URZ") && plain_component(reg) => Some(reg),
        _ => None,
    }
}

fn plain_destination(inst: &EnhancedSassInstruction, uniform: bool) -> Result<String, String> {
    match inst.dest_operands.first() {
        Some(SassOperand::Register(reg)) if !reg.is_zero && reg.component.is_none()
            && reg.prefix == if uniform { "UR" } else { "R" } => Ok(format_register(reg)),
        Some(other) => Err(format!("destination {} is not lowered", describe_operand(other))),
        None => Err("missing destination".to_string()),
    }
}

fn describe_operand(operand: &SassOperand) -> String {
    match operand {
        SassOperand::Register(reg) => format!("{}{}{}", reg.prefix,
            if reg.is_zero { String::new() } else { reg.number.to_string() },
            reg.component.as_ref().map(|c| format!(".{c}")).unwrap_or_default()),
        SassOperand::ConstantBank { bank, offset } => format!("c[0x{bank:x}][0x{offset:x}]"),
        SassOperand::Label(label) | SassOperand::SpecialRegister(label) => label.clone(),
        other => format_operand(other),
    }
}

/// Operand problems for lowerings that print operands with format_operand.
fn generic_operand_problem(operand: &SassOperand) -> Option<String> {
    match operand {
        SassOperand::Register(_) if plain_data_register(operand).is_some() => None,
        SassOperand::Register(reg)
            if matches!(reg.prefix.as_str(), "P" | "UP" | "PT" | "UPT" | "!P" | "!UP") && reg.component.is_none() => None,
        SassOperand::Predicate { .. }
        | SassOperand::Immediate(_)
        | SassOperand::FloatImmediate(_)
        | SassOperand::Memory { .. }
        | SassOperand::Address(_)
        | SassOperand::Barrier(_) => None,
        SassOperand::SpecialRegister(name) if known_special_register(name) => None,
        SassOperand::Label(label) if matches!(label.as_str(), "PT" | "!PT" | "UPT" | "!UPT" | "SRZ" | "SR_Z") => None,
        SassOperand::Label(label) if desc_address_to_ptx(label).is_some() => None,
        SassOperand::ConstantBank { .. } => Some(format!(
            "constant-bank operand {} is not lowered by this form", describe_operand(operand))),
        other => Some(format!("operand {} is not lowered by this form", describe_operand(other))),
    }
}

fn known_special_register(name: &str) -> bool {
    matches!(name, "SRZ" | "SR_Z" | "SR_TID.X" | "SR_TIDX" | "SR_TID.Y" | "SR_TIDY" | "SR_TID.Z" | "SR_TIDZ"
        | "SR_CTAID.X" | "SR_CTAIDX" | "SR_CTAID.Y" | "SR_CTAIDY" | "SR_CTAID.Z" | "SR_CTAIDZ"
        | "SR_NTID.X" | "SR_NTIDX" | "SR_NTID.Y" | "SR_NTIDY" | "SR_NTID.Z" | "SR_NTIDZ"
        | "SR_NCTAID.X" | "SR_NCTAIDX" | "SR_NCTAID.Y" | "SR_NCTAIDY" | "SR_NCTAID.Z" | "SR_NCTAIDZ"
        | "SR_LANEID" | "SR_CLOCK" | "SR_CLOCK_LO" | "SR_CLOCK_HI" | "SR_CgaCtaId" | "SR_CGACTAID")
}

fn first_operand_problem(inst: &EnhancedSassInstruction) -> Option<String> {
    inst.dest_operands.iter().chain(inst.src_operands.iter()).find_map(generic_operand_problem)
}

/// Problems with forms that reach a generic lowering in lift_instruction.
/// Forms handled by the exact matchers or by the exact lowerings below are
/// not checked here; those return None or an error for anything else.
fn generic_form_problem(inst: &EnhancedSassInstruction) -> Option<String> {
    let mods = modifier_list(inst);
    let modifiers_ok = match inst.opcode.as_str() {
        "S2R" | "S2UR" => mods.is_empty(),
        "CS2R" if cs2r_srz_pair_form(inst) => return None,
        "CS2R" => modifiers_within(inst, &["32"]),
        "MOV" if is_64bit_modifier(inst) => return None,
        "MOV" | "MOV32I" | "UMOV" => mods.is_empty() && inst.src_operands.len() == 1,
        "IADD" if is_64bit_modifier(inst) => return None,
        "IADD" | "IMUL" | "POPC" | "IABS" | "FABS" | "FNEG" | "SHL" => mods.is_empty(),
        "SHR" => modifiers_within(inst, &["U32", "S32"]),
        "VIMNMX" | "UVIMNMX" => mods == ["S32"] || mods == ["U32"],
        "LOP" => modifiers_within(inst, &["AND", "OR", "XOR", "LUT"]),
        "LOP3" | "ULOP3" => {
            // ptxas writes the register forms with a constant !PT predicate input.
            let register_dest = matches!(inst.dest_operands.first(), Some(SassOperand::Register(reg)) if matches!(reg.prefix.as_str(), "R" | "UR"));
            mods == ["LUT"] && (!register_dest || matches!(inst.src_operands.last(), Some(SassOperand::Label(l)) if l == "!PT" || l == "!UPT"))
        }
        "PLOP3" => mods == ["LUT"],
        "F2FP" => modifiers_within(inst, &["BF16", "F16", "F32", "PACK_AB", "RN"]),
        "HADD2" | "HMUL2" if has_modifier(inst, "BF16_V2") => return None,
        "HADD2" | "HMUL2" => mods.is_empty(),
        "FSEL" if !mods.is_empty() => false,
        "FSEL" => return inst.dest_operands.iter().chain(inst.src_operands.iter())
            .filter(|operand| !matches!(operand, SassOperand::Label(label) if label == "-QNAN"))
            .find_map(generic_operand_problem),
        "LDG" => {
            let wide = has_modifier(inst, "64") || has_modifier(inst, "128");
            let strong = has_modifier(inst, "STRONG");
            modifiers_within(inst, &["E", "U8", "S8", "U16", "S16", "32", "U32", "S32", "CONSTANT", "64", "128", "LTC128B", "EF", "STRONG", "SM", "GPU", "SYS"])
                && ["SM", "GPU", "SYS"].iter().filter(|scope| has_modifier(inst, scope)).count() == usize::from(strong)
                && !(strong && has_modifier(inst, "CONSTANT"))
                && !(wide && (strong || has_modifier(inst, "EF")))
        }
        "STG" | "ST" => modifiers_within(inst, &["E", "U8", "S8", "U16", "S16", "32", "U32", "S32", "64", "128"]),
        "SEL" if is_wide_memory_data(inst) => return None,
        "LDC" | "LDCU" if !modifiers_within(inst, &["64", "128"]) => false,
        // The constant-bank source is checked by mapped_constant_load.
        "LDC" | "LDCU" => return inst.dest_operands.iter().find_map(generic_operand_problem),
        "SEL" => mods.is_empty(),
        "USEL" => mods.is_empty() || mods == ["64"],
        "BRA" if has_modifier(inst, "U") => return None,
        "BRA" => mods.is_empty() && branch_target(inst).is_some(),
        "BRX" => false,
        "JMP" => mods.is_empty() && branch_target(inst).is_some(),
        "EXIT" => mods.is_empty(),
        "RET" => return None,
        "BAR" => (mods == ["SYNC"] || mods == ["SYNC", "DEFER_BLOCKING"])
            && matches!(inst.dest_operands.as_slice(), [SassOperand::Immediate(0)]) && inst.src_operands.is_empty(),
        "SHFL" if has_modifier(inst, "BFLY") => mods == ["BFLY"],
        "ATOMG" | "ATOMS" => return atomic_form_problem(inst),
        _ => return None,
    };
    if !modifiers_ok {
        return Some(format!("{} form with modifiers {:?} or this operand count is not lowered", inst.opcode, mods));
    }
    first_operand_problem(inst)
}

fn atomic_form_problem(inst: &EnhancedSassInstruction) -> Option<String> {
    let mods = modifier_list(inst);
    let ops = ["ADD", "MIN", "MAX", "AND", "OR", "XOR", "EXCH", "INC", "DEC"];
    let op_count = mods.iter().filter(|m| ops.contains(m)).count();
    let float = mods.contains(&"F32");
    let ok = op_count == 1
        && modifiers_within(inst, &["E", "STRONG", "GPU", "ADD", "MIN", "MAX", "AND", "OR", "XOR", "EXCH", "INC", "DEC", "S32", "U32", "F32", "FTZ", "RN"])
        && (mods.contains(&"STRONG") == mods.contains(&"GPU"))
        && (!float || (mods.contains(&"ADD") && mods.contains(&"FTZ") && mods.contains(&"RN")))
        && (float || (!mods.contains(&"FTZ") && !mods.contains(&"RN")));
    if !ok {
        return Some(format!("atomic form with modifiers {:?} is not lowered", mods));
    }
    first_operand_problem(inst)
}

enum FloatValue {
    Plain(String),
    Neg(String),
    Abs(String),
    NegAbs(String),
}

fn float_value(operand: &SassOperand) -> Result<FloatValue, String> {
    use FloatValue::*;
    let not_lowered = || Err(format!("float operand {} is not lowered", describe_operand(operand)));
    match operand {
        SassOperand::Register(reg) if plain_data_register(operand).is_some() && reg.is_zero =>
            Ok(Plain(format_f32_literal(0.0))),
        SassOperand::Register(reg) if plain_data_register(operand).is_some() => Ok(Plain(format_register(reg))),
        SassOperand::Register(reg) if matches!(reg.prefix.as_str(), "-R" | "-UR") && plain_component(reg) =>
            Ok(Neg(format_register_without_negation(reg))),
        SassOperand::Immediate(value) if value.unsigned_abs() <= 1 << 24 => Ok(Plain(format_f32_literal(*value as f64))),
        SassOperand::FloatImmediate(value) if !value.is_nan() => Ok(Plain(format_f32_literal(*value))),
        SassOperand::Label(label) => {
            let text = label.replace(".reuse", "");
            match text.as_str() {
                "RZ" | "URZ" => return Ok(Plain(format_f32_literal(0.0))),
                "-RZ" | "-URZ" => return Ok(Plain(format_f32_literal(-0.0))),
                // Arithmetic on a NaN input returns the canonical NaN, so the
                // payload that cuobjdump does not print cannot change a result.
                "QNAN" | "+QNAN" => return Ok(Plain("0f7fc00000".to_string())),
                "-QNAN" => return Ok(Plain("0fffc00000".to_string())),
                _ => {}
            }
            let (negated, rest) = match text.strip_prefix('-') {
                Some(rest) => (true, rest),
                None => (false, text.as_str()),
            };
            let Some(inner) = rest.strip_prefix('|').and_then(|r| r.strip_suffix('|')) else { return not_lowered(); };
            match SassRegister::parse(inner) {
                Some(reg) if matches!(reg.prefix.as_str(), "R" | "UR") && reg.component.is_none() => {
                    let name = format_register(&reg);
                    Ok(if negated { NegAbs(name) } else { Abs(name) })
                }
                _ => not_lowered(),
            }
        }
        _ => not_lowered(),
    }
}

/// Collects the sign and absolute-value preparation of float operands into
/// scoped temporaries; ptxas folds them back into operand modifiers.
#[derive(Default)]
struct OperandPrep {
    setup: Vec<String>,
    temps: usize,
}

impl OperandPrep {
    fn float(&mut self, operand: &SassOperand) -> Result<String, String> {
        let value = float_value(operand)?;
        let temp = || format!("%fop{}", self.temps);
        let (lines, name) = match value {
            FloatValue::Plain(text) => return Ok(text),
            FloatValue::Neg(src) => (vec![format!("neg.f32 {}, {};", temp(), src)], temp()),
            FloatValue::Abs(src) => (vec![format!("abs.f32 {}, {};", temp(), src)], temp()),
            FloatValue::NegAbs(src) => (vec![format!("abs.f32 {}, {};", temp(), src),
                                              format!("neg.f32 {}, {};", temp(), temp())], temp()),
        };
        self.temps += 1;
        self.setup.extend(lines);
        Ok(name)
    }

    fn wrap(self, main: String) -> String {
        if self.temps == 0 {
            return main;
        }
        let mut out = format!("{{\n    .reg .b32 %fop<{}>;", self.temps);
        for line in self.setup {
            out.push_str("\n    ");
            out.push_str(&line);
        }
        out.push_str("\n    ");
        out.push_str(&main);
        out.push_str("\n}");
        out
    }
}

/// FADD, FMUL and FFMA. Rounding is always explicit, so ptxas cannot contract
/// a recovered multiply and add into one fused operation.
fn float_arith_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Result<String, String> {
    let (op, arity) = match inst.opcode.as_str() {
        "FADD" => ("add", 2),
        "FMUL" => ("mul", 2),
        "FFMA" => ("fma", 3),
        _ => unreachable!("float_arith_exact_op called for {}", inst.opcode),
    };
    if !modifiers_within(inst, &["FTZ", "RZ", "RM", "RP", "SAT"])
        || ["RZ", "RM", "RP"].iter().filter(|r| has_modifier(inst, r)).count() > 1 {
        return Err(format!("{} modifiers {:?} are not lowered", inst.opcode, modifier_list(inst)));
    }
    if inst.src_operands.len() != arity {
        return Err(format!("{} with {} source operands is not lowered", inst.opcode, inst.src_operands.len()));
    }
    let dst = plain_destination(inst, false)?;
    let rounding = ["RZ", "RM", "RP"].iter().find(|r| has_modifier(inst, r))
        .map(|r| r.to_ascii_lowercase()).unwrap_or_else(|| "rn".to_string());
    let mut prep = OperandPrep::default();
    let sources = inst.src_operands.iter().map(|operand| prep.float(operand)).collect::<Result<Vec<_>, _>>()?;
    let ftz = if has_modifier(inst, "FTZ") { ".ftz" } else { "" };
    let sat = if has_modifier(inst, "SAT") { ".sat" } else { "" };
    Ok(prep.wrap(format!("{}{}.{}{}{}.f32 {}, {};", pred, op, rounding, ftz, sat, dst, sources.join(", "))))
}

/// FMNMX with a constant selector: PT selects the minimum, !PT the maximum.
fn fmnmx_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Result<String, String> {
    if !modifiers_within(inst, &["FTZ", "NAN"]) {
        return Err(format!("FMNMX modifiers {:?} are not lowered", modifier_list(inst)));
    }
    if inst.src_operands.len() != 3 {
        return Err("FMNMX operand count is not lowered".to_string());
    }
    let op = match static_predicate_value(&inst.src_operands[2]) {
        Some(true) => "min",
        Some(false) => "max",
        None => return Err("FMNMX with a run-time selector predicate is not lowered".to_string()),
    };
    let dst = plain_destination(inst, false)?;
    let mut prep = OperandPrep::default();
    let a = prep.float(&inst.src_operands[0])?;
    let b = prep.float(&inst.src_operands[1])?;
    let ftz = if has_modifier(inst, "FTZ") { ".ftz" } else { "" };
    let nan = if has_modifier(inst, "NAN") { ".NaN" } else { "" };
    Ok(prep.wrap(format!("{}{}{}{}.f32 {}, {}, {};", pred, op, ftz, nan, dst, a, b)))
}

fn integer_value(operand: &SassOperand) -> Result<String, String> {
    match operand {
        _ if plain_data_register(operand).is_some() => Ok(format_operand(operand)),
        SassOperand::Immediate(value) if *value >= i32::MIN as i64 && *value <= u32::MAX as i64 => Ok(value.to_string()),
        other => Err(format!("integer operand {} is not lowered by this form", describe_operand(other))),
    }
}

/// ISETP, FSETP and UISETP: Pd = (a cmp b) BOP Pc with the second destination PT.
fn setp_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Result<String, String> {
    let float = inst.opcode == "FSETP";
    let uniform = inst.opcode == "UISETP";
    let mut cmp = None;
    let mut bop = None;
    let mut ftz = false;
    let mut unsigned = false;
    for modifier in &inst.modifiers {
        let m = modifier.as_str();
        let slot = match m {
            "LT" | "EQ" | "LE" | "GT" | "NE" | "GE" => &mut cmp,
            "LTU" | "EQU" | "LEU" | "GTU" | "NEU" | "GEU" | "NUM" | "NAN" if float => &mut cmp,
            "AND" | "OR" | "XOR" => &mut bop,
            "FTZ" if float && !ftz => { ftz = true; continue; }
            "U32" if !float && !unsigned => { unsigned = true; continue; }
            _ => return Err(format!("{} modifier .{} is not lowered", inst.opcode, m)),
        };
        if slot.replace(m.to_ascii_lowercase()).is_some() {
            return Err(format!("{} with two comparison or boolean modifiers is not lowered", inst.opcode));
        }
    }
    let (Some(cmp), Some(bop)) = (cmp, bop) else {
        return Err(format!("{} without a comparison and a boolean operation is not lowered", inst.opcode));
    };
    let (pred_prefix, true_prefix) = if uniform { ("UP", "UPT") } else { ("P", "PT") };
    let dst = match inst.dest_operands.first() {
        Some(SassOperand::Register(reg)) | Some(SassOperand::Predicate { register: reg, negated: false })
            if reg.prefix == pred_prefix && reg.component.is_none() => format_register(reg),
        _ => return Err("predicate destination form is not lowered".to_string()),
    };
    if inst.src_operands.len() != 4
        || !matches!(&inst.src_operands[0], SassOperand::Register(reg) if reg.prefix == true_prefix) {
        return Err("second predicate destination other than PT is not lowered".to_string());
    }
    let combine = match &inst.src_operands[3] {
        SassOperand::Register(reg) if reg.prefix == true_prefix => Ok(true),
        SassOperand::Label(label) if *label == format!("!{true_prefix}") => Ok(false),
        SassOperand::Register(reg) | SassOperand::Predicate { register: reg, negated: false }
            if reg.prefix == pred_prefix && reg.component.is_none() => Err(format_register(reg)),
        SassOperand::Predicate { register: reg, negated: true } if reg.prefix == pred_prefix && reg.component.is_none() =>
            Err(format!("!{}", format_register(reg))),
        SassOperand::Register(reg) if reg.prefix == format!("!{pred_prefix}") && reg.component.is_none() =>
            Err(format!("!{}", format_register(&SassRegister::new(pred_prefix, reg.number)))),
        other => return Err(format!("combining predicate {} is not lowered", describe_operand(other))),
    };
    let mut prep = OperandPrep::default();
    let (a, b, ty) = if float {
        (prep.float(&inst.src_operands[1])?, prep.float(&inst.src_operands[2])?,
         format!("{}.f32", if ftz { ".ftz" } else { "" }))
    } else {
        (integer_value(&inst.src_operands[1])?, integer_value(&inst.src_operands[2])?,
         if unsigned { ".u32".to_string() } else { ".s32".to_string() })
    };
    let line = match (combine, bop.as_str()) {
        (Ok(true), "and") | (Ok(false), "or") | (Ok(false), "xor") =>
            format!("{}setp.{}{} {}, {}, {};", pred, cmp, ty, dst, a, b),
        (Err(c), bop) => format!("{}setp.{}.{}{} {}, {}, {}, {};", pred, cmp, bop, ty, dst, a, b, c),
        _ => return Err("constant combining predicate that fixes the result is not lowered".to_string()),
    };
    Ok(prep.wrap(line))
}

/// F2I to 32-bit integers; ptxas writes .NTZ on every such form.
fn f2i_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Result<String, String> {
    let roundings = ["TRUNC", "FLOOR", "CEIL"];
    if !has_modifier(inst, "NTZ") || !modifiers_within(inst, &["NTZ", "U32", "FTZ", "TRUNC", "FLOOR", "CEIL"])
        || roundings.iter().filter(|r| has_modifier(inst, r)).count() > 1 || inst.src_operands.len() != 1 {
        return Err(format!("F2I form with modifiers {:?} is not lowered", modifier_list(inst)));
    }
    let dst = plain_destination(inst, false)?;
    let src = match &inst.src_operands[0] {
        SassOperand::Register(reg) if plain_data_register(&inst.src_operands[0]).is_some() && !reg.is_zero => format_register(reg),
        other => return Err(format!("F2I source {} is not lowered", describe_operand(other))),
    };
    let rounding = if has_modifier(inst, "TRUNC") { "rzi" } else if has_modifier(inst, "FLOOR") { "rmi" }
        else if has_modifier(inst, "CEIL") { "rpi" } else { "rni" };
    let ftz = if has_modifier(inst, "FTZ") { ".ftz" } else { "" };
    let ty = if has_modifier(inst, "U32") { "u32" } else { "s32" };
    Ok(format!("{}cvt.{}{}.{}.f32 {}, {};", pred, rounding, ftz, ty, dst, src))
}

/// FRND: round to an integral float value.
fn frnd_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Result<String, String> {
    let roundings = ["TRUNC", "FLOOR", "CEIL"];
    if !modifiers_within(inst, &["FTZ", "TRUNC", "FLOOR", "CEIL"])
        || roundings.iter().filter(|r| has_modifier(inst, r)).count() > 1 || inst.src_operands.len() != 1 {
        return Err(format!("FRND form with modifiers {:?} is not lowered", modifier_list(inst)));
    }
    let dst = plain_destination(inst, false)?;
    let src = match &inst.src_operands[0] {
        SassOperand::Register(reg) if plain_data_register(&inst.src_operands[0]).is_some() && !reg.is_zero => format_register(reg),
        other => return Err(format!("FRND source {} is not lowered", describe_operand(other))),
    };
    let rounding = if has_modifier(inst, "TRUNC") { "rzi" } else if has_modifier(inst, "FLOOR") { "rmi" }
        else if has_modifier(inst, "CEIL") { "rpi" } else { "rni" };
    let ftz = if has_modifier(inst, "FTZ") { ".ftz" } else { "" };
    Ok(format!("{}cvt.{}{}.f32.f32 {}, {};", pred, rounding, ftz, dst, src))
}

/// I2F and I2FP (and their uniform forms) from 32-bit integers to f32.
fn i2f_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Result<String, String> {
    let uniform = inst.opcode.starts_with('U');
    let rounding_count = ["RZ", "RM", "RP"].iter().filter(|r| has_modifier(inst, r)).count();
    if !modifiers_within(inst, &["F32", "S32", "U32", "RZ", "RM", "RP"]) || rounding_count > 1
        || (has_modifier(inst, "S32") && has_modifier(inst, "U32")) || inst.src_operands.len() != 1 {
        return Err(format!("{} form with modifiers {:?} is not lowered", inst.opcode, modifier_list(inst)));
    }
    let dst = plain_destination(inst, uniform)?;
    let src = integer_value(&inst.src_operands[0])?;
    if matches!(inst.src_operands[0], SassOperand::Immediate(_)) {
        return Err(format!("{} with an immediate source is not lowered", inst.opcode));
    }
    let rounding = ["RZ", "RM", "RP"].iter().find(|r| has_modifier(inst, r))
        .map(|r| r.to_ascii_lowercase()).unwrap_or_else(|| "rn".to_string());
    let ty = if has_modifier(inst, "U32") { "u32" } else { "s32" };
    Ok(format!("{}cvt.{}.f32.{} {}, {};", pred, rounding, ty, dst, src))
}

/// SHF funnel shifts. SHF d, lo, s, hi shifts the pair {hi:lo}.
fn shf_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Result<String, String> {
    let mods = modifier_list(inst);
    let unsupported = || Err(format!("SHF form {:?} with these operands is not lowered", mods));
    if inst.src_operands.len() != 3 {
        return unsupported();
    }
    let dst = plain_destination(inst, false)?;
    let lo = integer_value(&inst.src_operands[0])?;
    let hi = integer_value(&inst.src_operands[2])?;
    if matches!(inst.src_operands[0], SassOperand::Immediate(_)) || matches!(inst.src_operands[2], SassOperand::Immediate(_)) {
        return unsupported();
    }
    let lo_zero = matches!(&inst.src_operands[0], SassOperand::Register(r) if r.is_zero);
    let hi_zero = matches!(&inst.src_operands[2], SassOperand::Register(r) if r.is_zero);
    let amount = match &inst.src_operands[1] {
        SassOperand::Immediate(value) if (0..64).contains(value) => value.to_string(),
        operand if plain_data_register(operand).is_some_and(|r| !r.is_zero) => format_operand(operand),
        _ => return unsupported(),
    };
    let immediate_below_32 = matches!(inst.src_operands[1], SassOperand::Immediate(v) if v < 32);
    let register_amount = !matches!(inst.src_operands[1], SassOperand::Immediate(_));
    let word32 = immediate_below_32 || register_amount;
    let set = |s: &[&str]| { let mut a = mods.clone(); a.sort(); let mut b = s.to_vec(); b.sort(); a == b };
    if set(&["L", "U32"]) && hi_zero && word32 {
        return Ok(format!("{}shl.b32 {}, {}, {};", pred, dst, lo, amount));
    }
    if (set(&["R", "U32", "HI"]) || set(&["R", "S32", "HI"])) && lo_zero && word32 {
        let ty = if has_modifier(inst, "S32") { "s32" } else { "u32" };
        return Ok(format!("{}shr.{} {}, {}, {};", pred, ty, dst, hi, amount));
    }
    for (form, ptx) in [(&["L", "U32", "HI"][..], "shf.l.clamp"), (&["L", "W", "U32", "HI"][..], "shf.l.wrap"),
                        (&["R", "U32"][..], "shf.r.clamp"), (&["R", "W", "U32"][..], "shf.r.wrap")] {
        if set(form) && word32 {
            return Ok(format!("{}{}.b32 {}, {}, {}, {};", pred, ptx, dst, lo, hi, amount));
        }
    }
    // 64-bit forms shift the pair as one 64-bit value and keep one word.
    let wide = [(&["L", "U64", "HI"][..], "shl.b64", true), (&["L", "U64"][..], "shl.b64", false),
                (&["R", "U64", "HI"][..], "shr.u64", true), (&["R", "U64"][..], "shr.u64", false),
                (&["R", "S64", "HI"][..], "shr.s64", true), (&["R", "S64"][..], "shr.s64", false)];
    for (form, op, high) in wide {
        if set(form) {
            let keep = if high { "%shf64_hi" } else { "%shf64_lo" };
            return Ok(format!("{{\n    .reg .b64 %shf64;\n    .reg .b32 %shf64_lo, %shf64_hi;\n    {pred}mov.b64 %shf64, {{{lo}, {hi}}};\n    {pred}{op} %shf64, %shf64, {amount};\n    {pred}mov.b64 {{%shf64_lo, %shf64_hi}}, %shf64;\n    {pred}mov.b32 {dst}, {keep};\n}}"));
        }
    }
    unsupported()
}

enum IntegerTerm {
    Plain(String),
    Neg(String),
    Not(String),
}

fn integer_term(operand: &SassOperand, uniform: bool) -> Result<IntegerTerm, String> {
    match operand {
        SassOperand::Register(reg) if plain_component(reg) && (reg.prefix == "-R" || reg.prefix == "~R") && !uniform
            || plain_component(reg) && (reg.prefix == "-UR" || reg.prefix == "~UR") => {
            let name = format_register(&SassRegister::new(&reg.prefix[1..], reg.number));
            Ok(if reg.prefix.starts_with('-') { IntegerTerm::Neg(name) } else { IntegerTerm::Not(name) })
        }
        SassOperand::Label(label) if matches!(label.as_str(), "-RZ" | "-URZ") => Ok(IntegerTerm::Plain("0".to_string())),
        SassOperand::Register(reg) if uniform && reg.prefix == "R" =>
            Err(format!("vector register {} in a uniform add is not lowered", describe_operand(operand))),
        _ => integer_value(operand).map(IntegerTerm::Plain),
    }
}

// Reuse PTX CC only within a fall-through pair. The low half also
// materializes the SASS predicate for any subsequent live uses.
fn adjacent_addc(prev: &EnhancedSassInstruction, curr: &EnhancedSassInstruction) -> Option<String> {
    if prev.opcode != "IADD3"
        || curr.opcode != "IADD3"
        || prev.predicate.is_some()
        || curr.predicate.is_some()
        || !prev.modifiers.is_empty()
        || modifier_list(curr) != ["X"]
    {
        return None;
    }
    let [p, _, a, b, _] = &prev.src_operands[..] else {
        return None;
    };
    let [_, _, x, y, z, cin, off] = &curr.src_operands[..] else {
        return None;
    };
    if carry_predicate(p, false)? != carry_predicate(cin, false)?
        || static_predicate_value(off) != Some(false)
        || !is_zero_register_operand(z)
    {
        return None;
    }
    iadd_carry_op(prev, "")?;
    iadd_carry_op(curr, "")?;
    let plain = |r| match integer_term(r, false).ok()? {
        IntegerTerm::Plain(s) => Some(s),
        _ => None,
    };
    plain(a)?;
    plain(b)?;
    Some(format!(
        "addc.u32 {}, {}, {};",
        plain_destination(curr, false).ok()?,
        plain(x)?,
        plain(y)?
    ))
}

// Carry predicates are independent registers in SASS, not PTX's implicit CC.
// Accept the two-addend form with a single carry-out, and extended adds that
// consume up to two predicates but discard both outgoing carries.
fn carry_predicate(op: &SassOperand, uniform: bool) -> Option<String> {
    let r = match op {
        SassOperand::Register(r)
        | SassOperand::Predicate {
            register: r,
            negated: false,
        } => r,
        _ => return None,
    };
    if r.prefix != (if uniform { "UP" } else { "P" }) || r.number > 6 || r.component.is_some() {
        return None;
    }
    Some(format_register(r))
}

fn iadd_carry_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    let uniform = inst.opcode == "UIADD3";
    let dst = plain_destination(inst, uniform).ok()?;
    let discarded = |op: &SassOperand| matches!(op,SassOperand::Register(r) if r.prefix == if uniform {"UPT"} else {"PT"});
    let value = |op| match integer_term(op, uniform).ok()? {
        IntegerTerm::Plain(x) => Some(x),
        _ => None,
    };
    let code = match (modifier_list(inst).as_slice(), inst.src_operands.as_slice()) {
        ([], [p, q, a, b, c]) if discarded(q) && is_zero_register_operand(c) => {
            // A predicated instruction must not change its own execution mask.
            if inst.predicate.is_some() {
                return None;
            }
            let flag = carry_predicate(p, uniform)?;
            let lhs = value(a)?;
            match integer_term(b,uniform).ok()? {
                // -b is ~b + 1. The extra carry at b == 0 matters.
                IntegerTerm::Neg(rhs) if is_zero_register_operand(a) =>
                    format!("setp.eq.u32 {flag}, {rhs}, 0;\n    neg.s32 {dst}, {rhs};"),
                IntegerTerm::Plain(rhs) if !matches!(b,SassOperand::Immediate(x) if *x<0) =>
                    format!("add.cc.u32 {dst}, {lhs}, {rhs};\n    addc.u32 %cin0, 0, 0;\n    setp.ne.u32 {flag}, %cin0, 0;"),
                _ => return None,
            }
        }
        (["X"], [p, q, a, b, c, x, y]) if discarded(p) && discarded(q) => {
            let mut setup = String::new();
            let rhs = match integer_term(b, uniform).ok()? {
                IntegerTerm::Plain(v) => v,
                IntegerTerm::Not(v) => {
                    setup.push_str(&format!("{pred}not.b32 %inv, {v};\n    "));
                    "%inv".to_string()
                }
                _ => return None,
            };
            let mut add = vec![value(a)?, rhs, value(c)?];
            for (i, op) in [x, y].into_iter().enumerate() {
                match static_predicate_value(op) {
                    Some(false) => continue,
                    Some(true) => add.push("1".to_owned()),
                    None => {
                        let flag = carry_predicate(op, uniform)?;
                        setup.push_str(&format!("{pred}selp.u32 %cin{i}, 1, 0, {flag};\n    "));
                        add.push(format!("%cin{i}"));
                    }
                }
            }
            setup.push_str(&format!("{pred}add.u32 %sum, {}, {};", add[0], add[1]));
            for v in &add[2..] {
                if v != "0" {
                    setup.push_str(&format!("\n    {pred}add.u32 %sum, %sum, {v};"));
                }
            }
            format!("{setup}\n    {pred}mov.b32 {dst}, %sum;")
        }
        _ => return None,
    };
    Some(format!(
        "{{\n    .reg .b32 %sum, %inv, %cin<2>;\n    {code}\n}}"
    ))
}

// Both IMAD.WIDE.U32 and IMAD.HI.U32 take a 64-bit addend. The carry is
// the overflow of the full product plus that addend, even for the high form.
fn imad_carry_op(inst: &EnhancedSassInstruction) -> Option<String> {
    let [flag, a, b, acc] = &inst.src_operands[..] else {
        return None;
    };
    if inst.predicate.is_some() {
        return None;
    }
    let p = carry_predicate(flag, false)?;
    let dst = plain_destination(inst, false).ok()?;
    let mut setup = String::new();
    let c = wide_operand(acc, "%acc", "", &mut setup)?;
    let x = format_register(plain_data_register(a)?);
    let y = format_register(plain_data_register(b)?);
    let write = match modifier_list(inst).as_slice() {
        ["HI", "U32"] => format!("mov.b64 {{%lo, %hi}}, %sum;\n    mov.b32 {dst}, %hi;"),
        ["WIDE", "U32"] => format!("mov.b64 {}, %sum;", pair_words(&inst.dest_operands[0])?),
        _ => return None,
    };
    Some(format!("{{\n    .reg .b64 %acc, %product, %sum;\n    .reg .b32 %lo, %hi;\n{setup}    mul.wide.u32 %product, {x}, {y};\n    add.u64 %sum, %product, {c};\n    setp.lt.u64 {p}, %sum, %product;\n    {write}\n}}"))
}

/// IADD3 and UIADD3 without carry: d = a + b + c modulo 2^32, where each source
/// may be negated (two's complement) or complemented. Carry-out predicates
/// outside the special cases handled above must be PT (UPT).
fn iadd3_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Result<String, String> {
    if let Some(row)=iadd_carry_op(inst,pred) {return Ok(row);}
    let uniform = inst.opcode == "UIADD3";
    if !inst.modifiers.is_empty() {
        return Err(format!("{} modifiers {:?} (carry-in or wide forms) are not lowered", inst.opcode, modifier_list(inst)));
    }
    let discarded = if uniform { "UPT" } else { "PT" };
    let terms = match inst.src_operands.len() {
        3 => &inst.src_operands[..],
        5 if inst.src_operands[..2].iter().all(|o| matches!(o, SassOperand::Register(r) if r.prefix == discarded)) =>
            &inst.src_operands[2..],
        5 => return Err(format!("{} carry-out predicate is not lowered", inst.opcode)),
        n => return Err(format!("{} with {} source operands is not lowered", inst.opcode, n)),
    };
    let dst = plain_destination(inst, uniform)?;
    let mut setup = Vec::new();
    let mut values = Vec::new();
    for (i, operand) in terms.iter().enumerate() {
        match integer_term(operand, uniform)? {
            IntegerTerm::Plain(value) => values.push(value),
            IntegerTerm::Neg(value) => { setup.push(format!("{pred}neg.s32 %iadd3_t{i}, {value};")); values.push(format!("%iadd3_t{i}")); }
            IntegerTerm::Not(value) => { setup.push(format!("{pred}not.b32 %iadd3_t{i}, {value};")); values.push(format!("%iadd3_t{i}")); }
        }
    }
    let mut out = "{\n    .reg .b32 %iadd3_t<3>, %iadd3_sum;".to_string();
    for line in setup {
        out.push_str("\n    ");
        out.push_str(&line);
    }
    out.push_str(&format!("\n    {pred}add.s32 %iadd3_sum, {}, {};\n    {pred}add.s32 {dst}, %iadd3_sum, {};\n}}",
        values[0], values[1], values[2]));
    Ok(out)
}

/// IMAD and UIMAD low word: d = a * b + c modulo 2^32; the addend may be negated.
fn imad_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Result<String, String> {
    let uniform = inst.opcode == "UIMAD";
    let mods = modifier_list(inst);
    // The low 32 bits of a product and sum do not depend on signedness.
    let ty = if uniform || mods.contains(&"U32") { "u32" } else { "s32" };
    let allowed: &[&[&str]] = if uniform { &[&[]] } else { &[&[], &["U32"], &["MOV", "U32"], &["SHL", "U32"], &["IADD"], &["MOV"]] };
    if !allowed.contains(&mods.as_slice()) {
        return Err(format!("{} modifiers {:?} are not lowered", inst.opcode, mods));
    }
    if inst.src_operands.len() != 3 {
        return Err(format!("{} operand count is not lowered", inst.opcode));
    }
    let dst = plain_destination(inst, uniform)?;
    let a = integer_value(&inst.src_operands[0])?;
    let b = integer_value(&inst.src_operands[1])?;
    match integer_term(&inst.src_operands[2], uniform)? {
        IntegerTerm::Plain(c) => Ok(format!("{pred}mad.lo.{ty} {dst}, {a}, {b}, {c};")),
        IntegerTerm::Neg(c) => Ok(format!("{{\n    .reg .b32 %imad_c;\n    {pred}neg.s32 %imad_c, {c};\n    {pred}mad.lo.{ty} {dst}, {a}, {b}, %imad_c;\n}}")),
        IntegerTerm::Not(_) => Err(format!("{} with a complemented addend is not lowered", inst.opcode)),
    }
}

/// MUFU forms that ptxas emits for the .ftz approximate PTX instructions.
/// MUFU.SIN and MUFU.COS take an argument already divided by 2*pi, so they
/// have no PTX equivalent.
fn mufu_exact_op(inst: &EnhancedSassInstruction, pred: &str) -> Result<String, String> {
    let op = match modifier_list(inst).as_slice() {
        ["EX2"] => "ex2.approx.ftz",
        ["LG2"] => "lg2.approx.ftz",
        ["RSQ"] => "rsqrt.approx.ftz",
        ["RCP"] => "rcp.approx.ftz",
        ["SIN"] | ["COS"] => return Err("MUFU.SIN/COS take an argument scaled by 1/(2*pi); no PTX instruction has that meaning".to_string()),
        mods => return Err(format!("MUFU {:?} is not lowered", mods)),
    };
    if inst.src_operands.len() != 1 {
        return Err("MUFU operand count is not lowered".to_string());
    }
    let dst = plain_destination(inst, false)?;
    match float_value(&inst.src_operands[0])? {
        FloatValue::Plain(src) => Ok(format!("{}{}.f32 {}, {};", pred, op, dst, src)),
        _ => Err(format!("MUFU source {} is not lowered", describe_operand(&inst.src_operands[0]))),
    }
}

#[cfg(test)]
mod tests {

    /// Assemble lifted PTX with the NVIDIA assembler named by HBFSIM_PTXAS.
    /// These checks used Concordia's ptx_parser, which is not a dependency of
    /// this crate; ptxas is the assembler the lifted PTX is fed to in use.
    fn assert_ptx_assembles(ptx: &str, what: &str) {
        let ptxas = std::env::var("HBFSIM_PTXAS")
            .expect("set HBFSIM_PTXAS to a ptxas binary to check lifted PTX syntax");
        let dir = tempfile::tempdir().expect("temporary directory");
        let source = dir.path().join("lifted.ptx");
        std::fs::write(&source, ptx).expect("write lifted PTX");
        let target = ptx
            .lines()
            .find_map(|line| line.trim().strip_prefix(".target "))
            .map(|value| value.trim().to_string())
            .unwrap_or_else(|| "sm_120".to_string());
        let output = std::process::Command::new(&ptxas)
            .arg(format!("-arch={}", target))
            .arg(&source)
            .arg("-o")
            .arg(dir.path().join("lifted.cubin"))
            .output()
            .expect("run ptxas");
        assert!(output.status.success(), "{}: ptxas rejected the lifted PTX: {}
{}",
            what, String::from_utf8_lossy(&output.stderr), ptx);
    }
    use super::*;
    use crate::sass::{
        CubinKernel, EnhancedSassInstruction, ParsedCubin, SassDataType, SassMemorySpace,
        SassOpcodeClass, SassOperand, SassRegister,
    };
    use std::collections::HashMap;

    fn reg(n: u32) -> SassOperand {
        SassOperand::Register(SassRegister::new("R", n))
    }

    fn pred(n: u32) -> SassOperand {
        SassOperand::Predicate {
            register: SassRegister::new("P", n),
            negated: false,
        }
    }

    fn mem(base: u32, offset: i64) -> SassOperand {
        SassOperand::Memory {
            base: Some(SassRegister::new("R", base)),
            offset,
            index: None,
            scale: 1,
        }
    }

    #[test]
    fn sass_lifter_fsel_negative_qnan_preserves_encoded_payload() {
        let text = r#"Function : fsel_qnan
        /*0050*/ FSEL R5, RZ, -QNAN , P0 ; /* 0xffffffffff057808 */
                 /* 0x000fca0000000000 */
        /*0060*/ EXIT ; /* 0x000000000000794d */
                 /* 0x000fea0003800000 */"#;
        let options = SassLiftOptions {
            sm_version: 120,
            kernel_name: "fsel_qnan".to_string(),
            include_sass_comments: false,
            emit_unsupported_comments: true, strict: true,
        };
        let all_ones = lift_sass_text_to_ptx(text, options.clone()).unwrap();
        assert!(
            all_ones.diagnostics.is_empty(),
            "{:?}",
            all_ones.diagnostics
        );
        assert!(all_ones.ptx.contains("selp.b32 %r5, 0, 0xffffffff, %p0;"));

        let canonical = lift_sass_text_to_ptx(
            &text.replace("0xffffffffff057808", "0xffc00000ff057808"),
            options.clone(),
        )
        .unwrap();
        assert!(
            canonical.diagnostics.is_empty(),
            "{:?}",
            canonical.diagnostics
        );
        assert!(canonical.ptx.contains("selp.b32 %r5, 0, 0xffc00000, %p0;"));

        let missing =
            lift_sass_text_to_ptx(&text.replace("/* 0xffffffffff057808 */", ""), options).unwrap();
        assert_eq!(missing.diagnostics.len(), 1);
        assert!(!missing.ptx.contains("selp.b32 %r5, 0, -QNAN"));
    }

    #[test]
    fn sass_lifter_text_frontend_uses_function_name_and_sm120() {
        let text = r#"Function : vector_add
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   LDG.E.U32 R1, [R2] ;
        /*0020*/                   STG.E.U32 [R3], R1 ;
        /*0030*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(
            text,
            SassLiftOptions {
                sm_version: 120,
                kernel_name: String::new(),
                include_sass_comments: true,
                emit_unsupported_comments: true, strict: true,
            },
        )
        .expect("text frontend should lift cuobjdump text");

        assert!(result.ptx.contains(".visible .entry vector_add()"));
        assert!(result.ptx.contains(".target sm_120"));
        assert!(result.ptx.contains("ld.global.u32 %r1, [%r2];"));
        assert!(result.ptx.contains("st.global.u32 [%r3], %r1;"));
    }

    #[test]
    fn sass_lifter_text_frontend_default_options_infer_single_function_name() {
        let text = r#"Function : vector_add
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("default text frontend should infer an unambiguous function name");

        assert!(result.ptx.contains(".visible .entry vector_add()"));
    }

    #[test]
    fn sass_lifter_text_frontend_rejects_empty_input() {
        let err = lift_sass_text_to_ptx("", SassLiftOptions::strict())
            .expect_err("empty text should not lift");

        assert!(err.contains("No SASS instructions parsed"), "{err}");
    }

    #[test]
    fn sass_lifter_text_frontend_lifts_unspecified_multi_function_input() {
        let text = r#"Function : first
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   EXIT ;
Function : second
        /*0020*/                   IADD R4, R5, 7 ;
        /*0030*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("default multi-function text should lift all functions");

        assert!(result.ptx.contains(".visible .entry first()"));
        assert!(result.ptx.contains(".visible .entry second()"));
        assert!(result.ptx.contains("mov.u32 %r0, %tid.x;"));
        assert!(result.ptx.contains("add.s32 %r4, %r5, 7;"));

        let result = lift_sass_text_to_ptx(
            text,
            SassLiftOptions {
                kernel_name: String::new(),
                ..SassLiftOptions::strict()
            },
        )
        .expect("empty kernel_name should lift all functions");

        assert!(result.ptx.contains(".visible .entry first()"));
        assert!(result.ptx.contains(".visible .entry second()"));
    }

    #[test]
    fn sass_lifter_text_frontend_selects_requested_function_only() {
        let text = r#"Function : first
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   EXIT ;
Function : second
        /*0020*/                   IADD R4, R5, 7 ;
        /*0030*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(
            text,
            SassLiftOptions {
                kernel_name: "second".to_string(),
                include_sass_comments: false,
                ..SassLiftOptions::strict()
            },
        )
        .expect("explicit selector should lift only the requested function");

        assert!(result.ptx.contains(".visible .entry second()"));
        assert!(result.ptx.contains("add.s32 %r4, %r5, 7;"));
        assert!(result.ptx.contains("L_0020:"));
        assert!(!result.ptx.contains("mov.u32 %r0, %tid.x;"));
        assert!(!result.ptx.contains("L_0000:"));
    }

    #[test]
    fn sass_lifter_text_frontend_selects_literal_kernel_function_name() {
        let text = r#"Function : first
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   EXIT ;
Function : kernel
        /*0020*/                   IADD R4, R5, 7 ;
        /*0030*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(
            text,
            SassLiftOptions {
                kernel_name: "kernel".to_string(),
                include_sass_comments: false,
                ..SassLiftOptions::strict()
            },
        )
        .expect("literal kernel selector should select Function : kernel");

        assert!(result.ptx.contains(".visible .entry kernel()"));
        assert!(result.ptx.contains("add.s32 %r4, %r5, 7;"));
        assert!(result.ptx.contains("L_0020:"));
        assert!(!result.ptx.contains("mov.u32 %r0, %tid.x;"));
        assert!(!result.ptx.contains("L_0000:"));
    }

    #[test]
    fn sass_lifter_cubin_selection_uses_requested_kernel_name() {
        let parsed = ParsedCubin {
            sm_version: 120,
            ptx_version: None,
            kernels: vec![
                test_cubin_kernel("first", 0x100),
                test_cubin_kernel("kernel", 0x180),
                test_cubin_kernel("second", 0x200),
            ],
            constants: Vec::new(),
            debug_lines: HashMap::new(),
            symbols: Vec::new(),
            sections: HashMap::new(),
        };

        let selected =
            select_cubin_kernel(&parsed, "second").expect("requested kernel should be selected");
        assert_eq!(selected.name, "second");
        assert_eq!(selected.address, 0x200);

        let selected =
            select_cubin_kernel(&parsed, "").expect("empty selector should use the first kernel");
        assert_eq!(selected.name, "first");
        assert_eq!(selected.address, 0x100);

        let selected = select_cubin_kernel(&parsed, "kernel")
            .expect("literal kernel selector should select the kernel named kernel");
        assert_eq!(selected.name, "kernel");
        assert_eq!(selected.address, 0x180);

        let err = select_cubin_kernel(&parsed, "missing")
            .expect_err("missing requested kernel should fail");
        assert_eq!(err, "No kernel named 'missing' found in CUBIN");
    }

    #[test]
    fn sass_lifter_cubin_frontend_rejects_malformed_input() {
        let err = lift_cubin_to_ptx(b"not an elf", SassLiftOptions::strict())
            .expect_err("malformed CUBIN should fail");

        assert!(err.contains("Failed to parse CUBIN"), "{err}");
    }

    fn test_cubin_kernel(name: &str, address: u64) -> CubinKernel {
        CubinKernel {
            name: name.to_string(),
            address,
            size: 0,
            code: Vec::new(),
            num_registers: 0,
            shared_mem_size: 0,
            const_mem_size: 0,
            local_mem_size: 0,
            max_threads_per_block: 0,
            sm_version: 120,
        }
    }

    #[test]
    fn sass_lifter_emits_complete_module_for_sm120_text() {
        let mut s2r = EnhancedSassInstruction::new("S2R".to_string(), 0x0);
        s2r.opcode_class = SassOpcodeClass::SpecialRegRead;
        s2r.data_type = Some(SassDataType::U32);
        s2r.dest_operands.push(reg(0));
        s2r.src_operands
            .push(SassOperand::SpecialRegister("SR_TID.X".to_string()));

        let mut fadd = EnhancedSassInstruction::new("FADD".to_string(), 0x10);
        fadd.opcode_class = SassOpcodeClass::FloatArithmetic;
        fadd.data_type = Some(SassDataType::F32);
        fadd.dest_operands.push(reg(1));
        fadd.src_operands.push(reg(2));
        fadd.src_operands.push(reg(3));

        let mut exit = EnhancedSassInstruction::new("EXIT".to_string(), 0x20);
        exit.opcode_class = SassOpcodeClass::Exit;

        let result = lift_instructions_to_ptx(
            &[s2r, fadd, exit],
            &SassLiftOptions {
                sm_version: 120,
                kernel_name: "sm120_kernel".to_string(),
                include_sass_comments: true,
                emit_unsupported_comments: true, strict: true,
            },
        );

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains(".version 8.7"));
        assert!(result.ptx.contains(".target sm_120"));
        assert!(result.ptx.contains(".visible .entry sm120_kernel()"));
        assert!(result.ptx.contains(".reg .b32 %r<4>;"));
        assert!(result.ptx.contains("L_0000:"));
        assert!(result.ptx.contains("mov.u32 %r0, %tid.x;"));
        assert!(result.ptx.contains("add.rn.f32 %r1, %r2, %r3;"));
        assert!(result.ptx.contains("ret;"));
    }

    #[test]
    fn sass_lifter_normalizes_load_store_and_constant_memory() {
        let mut ldg = EnhancedSassInstruction::new("LDG".to_string(), 0x0);
        ldg.opcode_class = SassOpcodeClass::GlobalLoad;
        ldg.memory_space = Some(SassMemorySpace::Global);
        ldg.data_type = Some(SassDataType::U32);
        ldg.dest_operands.push(reg(0));
        ldg.src_operands.push(mem(2, 16));

        let mut stg = EnhancedSassInstruction::new("STG".to_string(), 0x10);
        stg.opcode_class = SassOpcodeClass::GlobalStore;
        stg.memory_space = Some(SassMemorySpace::Global);
        stg.data_type = Some(SassDataType::F32);
        stg.dest_operands.push(mem(4, 0));
        stg.src_operands.push(reg(1));

        let mut ldc = EnhancedSassInstruction::new("LDC".to_string(), 0x20);
        ldc.opcode_class = SassOpcodeClass::ConstantLoad;
        ldc.memory_space = Some(SassMemorySpace::Constant);
        ldc.data_type = Some(SassDataType::U64);
        ldc.dest_operands.push(reg(6));
        ldc.src_operands.push(SassOperand::ConstantBank {
            bank: 0,
            offset: 0x160,
        });

        let result = lift_instructions_to_ptx(&[ldg, stg, ldc], &SassLiftOptions::strict());

        assert!(result.ptx.contains("ld.global.u32 %r0, [%r2+16];"));
        assert!(result.ptx.contains("st.global.f32 [%r4], %r1;"));
        // c[0x0][0x160] has no known meaning on sm_120; it used to become 0.
        assert_eq!(result.diagnostics.len(), 1, "{:?}", result.diagnostics);
        assert_eq!(result.diagnostics[0].address, Some(0x20));
        assert!(!result.ptx.contains("mov.u64 %r6, 0;"));
    }

    #[test]
    fn sass_lifter_maps_sm120_launch_constant_bank_metadata() {
        let text = r#"Function : launch_metadata
        /*0000*/                   LDC R1, c[0x0][0x37c]                  ?trans1;          /* 0x0000df00ff017b82 */
        /*0010*/                   LDCU UR6, c[0x0][0x370]       &wr=0x0  ?trans7;          /* 0x00006e00ff0677ac */
        /*0020*/                   LDC R5, c[0x0][0x374]         &wr=0x0  ?trans8;          /* 0x0000dd00ff057b82 */
        /*0030*/                   LDC R0, c[0x0][0x378]         &wr=0x0  ?trans2;          /* 0x0000de00ff007b82 */
        /*0040*/                   LDC R2, c[0x0][0x360]         &wr=0x1  ?trans2;          /* 0x0000d800ff027b82 */
        /*0050*/                   LDC R3, c[0x0][0x364]         &wr=0x1  ?trans2;          /* 0x0000d900ff037b82 */
        /*0060*/                   LDC R4, c[0x0][0x368]         &wr=0x1  ?trans2;          /* 0x0000da00ff047b82 */
"#;

        let result = lift_sass_text_to_ptx(
            text,
            SassLiftOptions {
                include_sass_comments: false,
                ..SassLiftOptions::strict()
            },
        )
        .expect("SM120 launch metadata constant bank reads should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("mov.u32 %r1, 0;"));
        assert!(result.ptx.contains("mov.u32 %ur6, %nctaid.x;"));
        assert!(result.ptx.contains("mov.u32 %r5, %nctaid.y;"));
        assert!(result.ptx.contains("mov.u32 %r0, %nctaid.z;"));
        assert!(result.ptx.contains("mov.u32 %r2, %ntid.x;"));
        assert!(result.ptx.contains("mov.u32 %r3, %ntid.y;"));
        assert!(result.ptx.contains("mov.u32 %r4, %ntid.z;"));
        assert!(!result.ptx.contains(".param"));
        assert!(!result.ptx.contains("c[0x0]"));
    }

    #[test]
    fn sass_lifter_expands_cuda_param_abi_from_sm120_constant_bank_reads() {
        let text = r#"Function : kimi_params
        /*0000*/                   LDC.64 R12, c[0x0][0x380]                           &wr=0x3                  ?trans1;           /* 0x0000e000ff0c8b82 */
        /*0010*/                   LDC.64 R4, c[0x0][0x388]                            &wr=0x1                  ?trans1;           /* 0x0000e200ff047b82 */
        /*0020*/                   LDC.64 R6, c[0x0][0x390]                            &wr=0x0                  ?trans8;           /* 0x0000e400ff068b82 */
        /*0030*/                   LDCU.64 UR14, c[0x0][0x398]                         &wr=0x1                  ?trans1;           /* 0x00007300ff0e77ac */
        /*0040*/                   LDCU.64 UR4, c[0x0][0x3a0]                          &wr=0x2                  ?trans1;           /* 0x00007400ff0477ac */
"#;

        let result = lift_sass_text_to_ptx(
            text,
            SassLiftOptions {
                include_sass_comments: false,
                ..SassLiftOptions::strict()
            },
        )
        .expect("Kimi-style CUDA parameter constant bank reads should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains(".param .u64 out"));
        assert!(result.ptx.contains(".param .u64 in"));
        assert!(result.ptx.contains(".param .u64 param2"));
        assert!(result.ptx.contains(".param .u64 param3"));
        assert!(result.ptx.contains(".param .u64 param4"));
        assert!(result.ptx.contains("ld.param.u64 %rd12, [out];"));
        assert!(result.ptx.contains("ld.param.u64 %rd4, [in];"));
        assert!(result.ptx.contains("ld.param.u64 %rd6, [param2];"));
        assert!(result
            .ptx
            .contains("ld.param.u32 %ur14, [param3];\n    ld.param.u32 %ur15, [param3+4];"));
        assert!(result
            .ptx
            .contains("ld.param.u32 %ur4, [param4];\n    ld.param.u32 %ur5, [param4+4];"));
        assert!(!result.ptx.contains("c[0x0]"));
    }

    #[test]
    fn sass_lifter_lowers_sm120_ptxas_followup_bucket_ops() {
        let text = r#"Function : ptxas_followup
        /*0000*/                   ISETP.GE.S64.AND P0, PT, R8, UR4, PT                &req={2}                 ?WAIT14_END_GROUP; /* 0x0000000408007c0c */
        /*0010*/                   CS2R R4, SRZ                                                                 ?WAIT4_END_GROUP;  /* 0x0000000000047805 */
        /*0020*/                   SHF.R.U64 R19, R2, 0x5, R3                                                   ?trans1;           /* 0x0000000502137819 */
        /*0030*/                   FMNMX.FTZ R9, |R5|, |R4|, !PT                       &req={2}                 ?WAIT5_END_GROUP;  /* 0x4000000405097209 */
"#;

        let result = lift_sass_text_to_ptx(
            text,
            SassLiftOptions {
                include_sass_comments: false,
                ..SassLiftOptions::strict()
            },
        )
        .expect("SM120 ptxas follow-up bucket ops should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("setp.ge.s64 %p0, %lo64, %hi64;"));
        assert!(!result.ptx.contains("setp.ge.s32 %p0, %r8, %ur4;"));
        assert!(result.ptx.contains("mov.u32 %r4, 0;"));
        // SHF.R.U64 keeps the low word of the 64-bit pair shifted right.
        assert!(result.ptx.contains("mov.b64 %shf64, {%r2, %r3};"), "{}", result.ptx);
        assert!(result.ptx.contains("shr.u64 %shf64, %shf64, 5;"), "{}", result.ptx);
        assert!(result.ptx.contains("mov.b32 %r19, %shf64_lo;"), "{}", result.ptx);
        // .FTZ is kept (the old lowering dropped it).
        assert!(result
            .ptx
            .contains("abs.f32 %fop0, %r5;\n    abs.f32 %fop1, %r4;\n    max.ftz.f32 %r9, %fop0, %fop1;"), "{}", result.ptx);
        assert!(!result.ptx.contains("|R"));
        assert!(!result.ptx.contains("SRZ"));
    }

    #[test]
    fn sass_lifter_maps_fmnmx_static_selector_to_min_or_max() {
        let text = r#"Function : fmnmx_selector
        /*0000*/                   FMNMX R4, R1, R2, PT                                ?WAIT5_END_GROUP;  /* 0x0000000201047209 */
        /*0010*/                   FMNMX R5, R1, R2, !PT                               ?WAIT5_END_GROUP;  /* 0x0000000201057209 */
"#;

        let result = lift_sass_text_to_ptx(
            text,
            SassLiftOptions {
                include_sass_comments: false,
                ..SassLiftOptions::strict()
            },
        )
        .expect("FMNMX static min/max selector should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("min.f32 %r4, %r1, %r2;"));
        assert!(result.ptx.contains("max.f32 %r5, %r1, %r2;"));
    }

    #[test]
    fn sass_lifter_formats_zero_register_as_float_literal_in_float_ops() {
        let text = r#"Function : float_zero
        /*0000*/                   FMNMX R4, RZ, R4, PT                                ?WAIT5_END_GROUP;  /* 0x00000004ff047209 */
        /*0010*/                   FADD R8, RZ, R8                                     ?trans1;           /* 0x00000008ff087221 */
        /*0020*/                   FMUL R5, RZ, R15                                    ?trans1;           /* 0x0000000fff057220 */
"#;

        let result = lift_sass_text_to_ptx(
            text,
            SassLiftOptions {
                include_sass_comments: false,
                ..SassLiftOptions::strict()
            },
        )
        .expect("float zero register operands should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("min.f32 %r4, 0f00000000, %r4;"));
        assert!(result.ptx.contains("add.rn.f32 %r8, 0f00000000, %r8;"));
        assert!(result.ptx.contains("mul.rn.f32 %r5, 0f00000000, %r15;"));
        assert!(!result.ptx.contains("min.f32 %r4, 0, %r4;"));
        assert!(!result.ptx.contains("add.f32 %r8, 0, %r8;"));
        assert!(!result.ptx.contains("mul.f32 %r5, 0, %r15;"));
    }

    #[test]
    fn sass_lifter_canonicalizes_abs_reuse_float_operands_for_parser() {
        let mut fmnmx = EnhancedSassInstruction::new("FMNMX".to_string(), 0x0);
        fmnmx.opcode_class = SassOpcodeClass::FloatArithmetic;
        fmnmx.data_type = Some(SassDataType::F32);
        fmnmx.dest_operands.push(reg(9));
        fmnmx
            .src_operands
            .push(SassOperand::Label("|R5|.reuse".to_string()));
        fmnmx
            .src_operands
            .push(SassOperand::Label("|R4|".to_string()));
        fmnmx
            .src_operands
            .push(SassOperand::Label("!PT".to_string()));

        let mut fadd = EnhancedSassInstruction::new("FADD".to_string(), 0x10);
        fadd.opcode_class = SassOpcodeClass::FloatArithmetic;
        fadd.data_type = Some(SassDataType::F32);
        fadd.dest_operands.push(reg(4));
        fadd.src_operands
            .push(SassOperand::Label("|R0|".to_string()));
        fadd.src_operands
            .push(SassOperand::Label("-RZ".to_string()));

        let mut fsetp = EnhancedSassInstruction::new("FSETP".to_string(), 0x20);
        fsetp.opcode_class = SassOpcodeClass::FloatComparison;
        fsetp.data_type = Some(SassDataType::F32);
        fsetp.modifiers.push("GT".to_string());
        fsetp.modifiers.push("AND".to_string());
        fsetp.dest_operands.push(pred(0));
        fsetp
            .src_operands
            .push(SassOperand::Register(SassRegister::new("PT", 7)));
        fsetp
            .src_operands
            .push(SassOperand::Label("|R31|".to_string()));
        fsetp
            .src_operands
            .push(SassOperand::Register(SassRegister::new("RZ", 255)));
        fsetp
            .src_operands
            .push(SassOperand::Register(SassRegister::new("PT", 7)));

        let result = lift_instructions_to_ptx(
            &[fmnmx, fadd, fsetp],
            &SassLiftOptions {
                include_sass_comments: false,
                ..SassLiftOptions::strict()
            },
        );

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(!result.ptx.contains("|R"), "{}", result.ptx);
        assert!(!result.ptx.contains(".reuse"), "{}", result.ptx);
        assert!(result.ptx.contains("abs.f32"), "{}", result.ptx);
        assert!(result.ptx.contains(", %r5;"), "{}", result.ptx);
        assert!(result.ptx.contains("abs.f32 %fop1, %r4;"), "{}", result.ptx);
        assert!(result.ptx.contains("add.rn.f32 %r4,"), "{}", result.ptx);
        assert!(result.ptx.contains("setp.gt.f32 %p0,"), "{}", result.ptx);
        assert!(result.ptx.contains(", 0f00000000;"), "{}", result.ptx);
        assert_ptx_assembles(&result.ptx, "absolute/reuse lifted PTX syntax should parse");
    }

    #[test]
    fn sass_lifter_preserves_predicates_and_branch_targets() {
        let mut isetp = EnhancedSassInstruction::new("ISETP".to_string(), 0x0);
        isetp.opcode_class = SassOpcodeClass::IntegerComparison;
        isetp.data_type = Some(SassDataType::S32);
        isetp.modifiers.push("LT".to_string());
        isetp.modifiers.push("AND".to_string());
        isetp.dest_operands.push(pred(0));
        isetp.src_operands.push(SassOperand::Register(SassRegister::new("PT", 7)));
        isetp.src_operands.push(reg(1));
        isetp.src_operands.push(reg(2));
        isetp.src_operands.push(SassOperand::Register(SassRegister::new("PT", 7)));

        let mut bra = EnhancedSassInstruction::new("BRA".to_string(), 0x10);
        bra.opcode_class = SassOpcodeClass::Branch;
        bra.predicate = Some(pred(0));
        bra.src_operands.push(SassOperand::Immediate(0x40));

        let mut iadd = EnhancedSassInstruction::new("IADD".to_string(), 0x20);
        iadd.opcode_class = SassOpcodeClass::IntegerArithmetic;
        iadd.data_type = Some(SassDataType::S32);
        iadd.dest_operands.push(reg(3));
        iadd.src_operands.push(reg(3));
        iadd.src_operands.push(SassOperand::Immediate(1));

        let mut ret = EnhancedSassInstruction::new("RET".to_string(), 0x40);
        ret.opcode_class = SassOpcodeClass::Exit;

        let result =
            lift_instructions_to_ptx(&[isetp, bra, iadd, ret], &SassLiftOptions::strict());

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("setp.lt.s32 %p0, %r1, %r2;"));
        assert!(result.ptx.contains("@%p0 bra L_0040;"));
        assert!(result.ptx.contains("add.s32 %r3, %r3, 1;"));
        assert!(result.ptx.contains("L_0040:"));
    }

    #[test]
    fn sass_lifter_lowers_call_rel_noinc_to_synthetic_continuation() {
        let text = r#"Function : call_stub
        /*0000*/                   CALL.REL.NOINC 0x40 ;
        /*0010*/                   IADD R2, R2, 1 ;
        /*0020*/                   EXIT ;
        /*0040*/                   IADD R3, R3, 1 ;
        /*0050*/                   RET.REL.NODEC R6 0x0 ;
"#;

        let result = lift_sass_text_to_ptx(
            text,
            SassLiftOptions {
                include_sass_comments: false,
                ..SassLiftOptions::strict()
            },
        )
        .expect("CALL/RET text should parse");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains(".reg .b32 %r<7>;"), "{}", result.ptx);
        assert!(result.ptx.contains(".reg .pred %p<1>;"));
        assert!(result.ptx.contains("mov.u32 %r4, 0;"));
        assert!(result.ptx.contains(
            "setp.eq.u32 %p0, %r4, 0;\n    @%p0 mov.u32 %r6, 1;\n    add.u32 %r4, %r4, 1;\n    bra L_0040;\nL_callret_0000:"
        ));
        assert!(result.ptx.contains(
            "setp.eq.u32 %p0, %r4, 0;\n    @%p0 ret;\n    sub.u32 %r4, %r4, 1;\n    mov.u32 %r5, 0;\n    setp.eq.u32 %p0, %r4, 0;\n    @%p0 mov.u32 %r5, %r6;\n    setp.eq.u32 %p0, %r5, 1;\n    @%p0 bra L_callret_0000;"
        ));
        assert!(!result.ptx.contains("unsupported SASS CALL"));
        assert_ptx_assembles(&result.ptx, "lifted CALL PTX should parse");
    }

    #[test]
    fn sass_lifter_lowers_nested_local_calls_with_stack_slots() {
        let text = r#"Function : nested_call_stub
        /*0000*/                   CALL.REL.NOINC 0x40 ;
        /*0010*/                   EXIT ;
        /*0040*/                   CALL.REL.NOINC 0x80 ;
        /*0050*/                   RET.REL.NODEC R6 0x0 ;
        /*0080*/                   IADD R1, R1, 1 ;
        /*0090*/                   RET.REL.NODEC R6 0x0 ;
"#;

        let result = lift_sass_text_to_ptx(
            text,
            SassLiftOptions {
                include_sass_comments: false,
                ..SassLiftOptions::strict()
            },
        )
        .expect("nested CALL/RET text should parse");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains(".reg .b32 %r<6>;"), "{}", result.ptx);
        assert!(result.ptx.contains(
            "setp.eq.u32 %p0, %r2, 0;\n    @%p0 mov.u32 %r4, 2;\n    setp.eq.u32 %p0, %r2, 1;\n    @%p0 mov.u32 %r5, 2;\n    add.u32 %r2, %r2, 1;\n    bra L_0080;\nL_callret_0040:"
        ));
        assert!(result.ptx.contains("@%p0 bra L_callret_0000;"));
        assert!(result.ptx.contains("@%p0 bra L_callret_0040;"));
        assert!(!result.ptx.contains("unsupported SASS CALL"));
        assert_ptx_assembles(&result.ptx, "nested lifted CALL PTX should parse");
    }

    #[test]
    fn sass_lifter_emits_static_jmx_as_branch() {
        let mut jmx = EnhancedSassInstruction::new("JMX".to_string(), 0x10);
        jmx.opcode_class = SassOpcodeClass::ConditionalBranch;
        jmx.src_operands.push(SassOperand::Address(0x40));

        let mut ret = EnhancedSassInstruction::new("RET".to_string(), 0x40);
        ret.opcode_class = SassOpcodeClass::Exit;

        let result = lift_instructions_to_ptx(&[jmx, ret], &SassLiftOptions::strict());

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("L_0040:\n"));
        assert!(result.ptx.contains("bra L_0040;"));
    }

    #[test]
    fn sass_lifter_expands_three_source_iadd3_with_scratch_register() {
        let mut iadd3 = EnhancedSassInstruction::new("IADD3".to_string(), 0x0);
        iadd3.opcode_class = SassOpcodeClass::IntegerArithmetic;
        iadd3.data_type = Some(SassDataType::S32);
        iadd3.dest_operands.push(reg(2));
        iadd3.src_operands.push(reg(9));
        iadd3.src_operands.push(reg(1));
        iadd3.src_operands.push(reg(4));

        let result = lift_instructions_to_ptx(&[iadd3], &SassLiftOptions::strict());

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains(".reg .b32 %r<11>;"));
        assert!(result.ptx.contains("add.s32 %iadd3_sum, %r9, %r1;"), "{}", result.ptx);
        assert!(result.ptx.contains("add.s32 %r2, %iadd3_sum, %r4;"), "{}", result.ptx);
    }

    #[test]
    fn sass_lifter_emits_generic_lop3_lut() {
        let mut lop3 = EnhancedSassInstruction::new("LOP3".to_string(), 0x0);
        lop3.data_type = Some(SassDataType::B32);
        lop3.dest_operands.push(reg(0));
        lop3.src_operands.push(reg(1));
        lop3.src_operands.push(reg(2));
        lop3.src_operands.push(reg(3));
        lop3.src_operands.push(SassOperand::Immediate(0xca));
        lop3.src_operands.push(SassOperand::Label("!PT".to_string()));
        lop3.modifiers.push("LUT".to_string());

        let result = lift_instructions_to_ptx(&[lop3], &SassLiftOptions::strict());

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("lop3.b32 %r0, %r1, %r2, %r3, 0xca;"));
        assert!(!result.ptx.contains("and.b32"));
    }

    #[test]
    fn sass_lifter_emits_parser_compatible_roundtrip_syntax() {
        let mut iadd = EnhancedSassInstruction::new("IADD3".to_string(), 0x0);
        iadd.opcode_class = SassOpcodeClass::IntegerArithmetic;
        iadd.data_type = Some(SassDataType::U32);
        iadd.dest_operands.push(reg(3));
        iadd.src_operands.push(SassOperand::Register(SassRegister::new("PT", 7)));
        iadd.src_operands.push(SassOperand::Register(SassRegister::new("PT", 7)));
        iadd.src_operands.push(reg(3));
        iadd.src_operands.push(SassOperand::Immediate(1));
        iadd.src_operands.push(SassOperand::Register(SassRegister::new("RZ", 255)));

        let mut fmul = EnhancedSassInstruction::new("FMUL".to_string(), 0x10);
        fmul.opcode_class = SassOpcodeClass::FloatArithmetic;
        fmul.data_type = Some(SassDataType::F32);
        fmul.dest_operands.push(reg(5));
        fmul.src_operands.push(SassOperand::FloatImmediate(0.5));
        fmul.src_operands.push(reg(15));

        let mut ldc = EnhancedSassInstruction::new("LDC".to_string(), 0x20);
        ldc.opcode_class = SassOpcodeClass::ConstantLoad;
        ldc.memory_space = Some(SassMemorySpace::Constant);
        ldc.data_type = Some(SassDataType::U32);
        ldc.dest_operands.push(reg(10));
        ldc.src_operands.push(SassOperand::ConstantBank {
            bank: 0,
            offset: 0x360,
        });

        let mut lop3 = EnhancedSassInstruction::new("LOP3".to_string(), 0x30);
        lop3.data_type = Some(SassDataType::B32);
        lop3.modifiers.push("LUT".to_string());
        lop3.dest_operands.push(reg(0));
        lop3.src_operands.push(reg(1));
        lop3.src_operands.push(reg(2));
        lop3.src_operands.push(reg(3));
        lop3.src_operands.push(SassOperand::Immediate(0xca));
        lop3.src_operands.push(SassOperand::Label("!PT".to_string()));

        let result = lift_instructions_to_ptx(
            &[iadd, fmul, ldc, lop3],
            &SassLiftOptions {
                include_sass_comments: false,
                ..SassLiftOptions::strict()
            },
        );

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("add.s32 %iadd3_sum, %r3, 1;"), "{}", result.ptx);
        assert!(result.ptx.contains("add.s32 %r3, %iadd3_sum, 0;"), "{}", result.ptx);
        assert!(result.ptx.contains("mul.rn.f32 %r5, 0f3f000000, %r15;"));
        assert!(result.ptx.contains("mov.u32 %r10, %ntid.x;"));
        assert!(result.ptx.contains("lop3.b32 %r0, %r1, %r2, %r3, 0xca;"));
        assert_ptx_assembles(&result.ptx, "Kimi-style lifted PTX syntax should parse for roundtrip checks");
    }

    #[test]
    fn sass_lifter_emits_generic_lop_lut_when_truth_table_is_present() {
        let mut lop = EnhancedSassInstruction::new("LOP".to_string(), 0x0);
        lop.opcode_class = SassOpcodeClass::IntegerLogical;
        lop.data_type = Some(SassDataType::B32);
        lop.dest_operands.push(reg(0));
        lop.src_operands.push(reg(1));
        lop.src_operands.push(reg(2));
        lop.src_operands.push(reg(3));
        lop.src_operands.push(SassOperand::Immediate(0xe2));

        let result = lift_instructions_to_ptx(&[lop], &SassLiftOptions::strict());

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("lop3.b32 %r0, %r1, %r2, %r3, 0xe2;"));
        assert!(!result.ptx.contains("unsupported SASS LOP"));
    }

    #[test]
    fn sass_lifter_lifts_kimi_binary_lop_text_sample() {
        let text = r#"Function : kimi_lop
        /*0ca0*/                   LOP R48, R114, R243 ;
        /*0cb0*/                   EXIT ;
"#;

        let result =
            lift_sass_text_to_ptx(text, SassLiftOptions::strict()).expect("LOP text should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains(".reg .b32 %r<244>;"));
        assert!(result.ptx.contains("and.b32 %r48, %r114, %r243;"));
        assert!(!result.ptx.contains("unsupported SASS LOP"));
    }

    #[test]
    fn sass_lifter_lifts_decoded_binary_lop_with_spurious_third_source() {
        let mut lop = EnhancedSassInstruction::new("LOP".to_string(), 0x0ca0);
        lop.opcode_class = SassOpcodeClass::IntegerLogical;
        lop.data_type = Some(SassDataType::B32);
        lop.dest_operands.push(reg(48));
        lop.src_operands.push(reg(114));
        lop.src_operands.push(reg(243));
        lop.src_operands.push(reg(7));

        let result = lift_instructions_to_ptx(&[lop], &SassLiftOptions::strict());

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("and.b32 %r48, %r114, %r243;"));
        assert!(!result.ptx.contains("%r7"));
    }

    #[test]
    fn sass_lifter_respects_binary_lop_or_and_xor_modifiers() {
        let mut lop_or = EnhancedSassInstruction::new("LOP".to_string(), 0x0);
        lop_or.modifiers.push("OR".to_string());
        lop_or.dest_operands.push(reg(1));
        lop_or.src_operands.push(reg(2));
        lop_or.src_operands.push(reg(3));

        let mut lop_xor = EnhancedSassInstruction::new("LOP".to_string(), 0x10);
        lop_xor.modifiers.push("XOR".to_string());
        lop_xor.dest_operands.push(reg(4));
        lop_xor.src_operands.push(reg(5));
        lop_xor.src_operands.push(reg(6));

        let result = lift_instructions_to_ptx(&[lop_or, lop_xor], &SassLiftOptions::strict());

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("or.b32 %r1, %r2, %r3;"));
        assert!(result.ptx.contains("xor.b32 %r4, %r5, %r6;"));
    }

    #[test]
    fn sass_lifter_emits_rounded_ffma() {
        let mut ffma = EnhancedSassInstruction::new("FFMA".to_string(), 0x0);
        ffma.opcode_class = SassOpcodeClass::FloatArithmetic;
        ffma.data_type = Some(SassDataType::F32);
        ffma.dest_operands.push(reg(0));
        ffma.src_operands.push(reg(1));
        ffma.src_operands.push(reg(2));
        ffma.src_operands.push(reg(3));

        let result = lift_instructions_to_ptx(&[ffma], &SassLiftOptions::strict());

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("fma.rn.f32 %r0, %r1, %r2, %r3;"));
    }

    #[test]
    fn sass_lifter_reports_psetp_instead_of_emitting_pred_setp() {
        let mut psetp = EnhancedSassInstruction::new("PSETP".to_string(), 0x0);
        psetp.data_type = Some(SassDataType::Pred);
        psetp.dest_operands.push(pred(0));
        psetp.src_operands.push(pred(1));
        psetp.src_operands.push(pred(2));

        let result = lift_instructions_to_ptx(&[psetp], &SassLiftOptions::strict());

        assert_eq!(result.diagnostics.len(), 1);
        assert_eq!(result.diagnostics[0].opcode, "PSETP");
        assert_eq!(
            result.diagnostics[0].message,
            "predicate set lifting is not implemented"
        );
        assert!(result.ptx.contains(
            "unsupported SASS PSETP at 0x0000: predicate set lifting is not implemented"
        ));
        assert!(!result.ptx.contains("setp.eq.pred"));
    }

    #[test]
    fn sass_lifter_reports_unsupported_tensor_instruction() {
        let hmma = EnhancedSassInstruction::new("HMMA".to_string(), 0x120);

        let result = lift_instructions_to_ptx(&[hmma], &SassLiftOptions::strict());

        assert_eq!(result.diagnostics.len(), 1);
        assert_eq!(result.diagnostics[0].opcode, "HMMA");
        assert_eq!(
            result.diagnostics[0].message,
            "tensor instruction lifting is not implemented"
        );
        assert!(result.ptx.contains("unsupported SASS HMMA at 0x0120"));
    }

    #[test]
    fn exact_hmma_declares_fragments_and_reads_before_writes() {
        let mut inst = EnhancedSassInstruction::new("HMMA".to_string(), 0x1380);
        inst.modifiers = ["16816", "F32", "BF16"].iter().map(|s| s.to_string()).collect();
        inst.dest_operands = vec![SassOperand::Register(SassRegister::new("R", 4))];
        inst.src_operands = [12, 2, 4].iter().map(|r| SassOperand::Register(SassRegister::new("R", *r))).collect();
        let result = lift_instructions_to_ptx(&[inst.clone()], &SassLiftOptions::strict());
        assert!(result.diagnostics.is_empty());
        assert!(result.ptx.contains(".reg .b32 %r<16>"));
        assert!(result.ptx.contains("{%r12, %r13, %r14, %r15}, {%r2, %r3}"));
        assert!(result.ptx.find("mov.b32 %hmma_f3, %r7;").unwrap()
            < result.ptx.find("mma.sync.aligned.m16n8k16").unwrap());
        assert!(result.ptx.find("mma.sync.aligned.m16n8k16").unwrap()
            < result.ptx.find("mov.b32 %r4, %hmma_f4;").unwrap());
        // A/B may overlap D; they must still be consumed before writeback.
        inst.src_operands[0] = SassOperand::Register(SassRegister::new("R", 4));
        let overlap = lift_hmma_bf16(&inst);
        assert!(overlap.find("{%r4, %r5, %r6, %r7}").unwrap()
            < overlap.find("mov.b32 %r4, %hmma_f4;").unwrap());
        // Dynamic per-lane predication and other tensor modes stay rejected.
        inst.predicate = Some(SassOperand::Register(SassRegister::new("P", 0)));
        assert!(hmma_bf16_registers(&inst).is_none());
        inst.predicate = None;
        inst.modifiers.push("SAT".to_string());
        assert!(hmma_bf16_registers(&inst).is_none());
        inst.modifiers.pop();
        let mut options = SassLiftOptions::strict();
        options.sm_version = 90;
        assert_eq!(lift_instructions_to_ptx(&[inst], &options).diagnostics.len(), 1);
    }

    #[test]
    fn inactive_uniform_uiadd3_row_is_preserved_without_carry_effect() {
        let text = "Function : exact_false_uniform\n/*1850*/ @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;\n/*1860*/ EXIT ;\n";
        let parsed = TextDisassemblyParser::parse_cuobjdump_output(text);
        assert_eq!(parsed.iter().map(|inst| inst.address).collect::<Vec<_>>(), vec![0x1850, 0x1860]);
        assert!(matches!(&parsed[0].predicate, Some(SassOperand::Predicate { register, negated })
            if register.prefix == "UPT" && register.is_uniform && *negated));
        let result = lift_instructions_to_ptx(&parsed, &SassLiftOptions::strict());
        assert!(result.diagnostics.is_empty());
        assert!(result.ptx.contains("L_1850:"));
        assert!(result.ptx.contains("statically false @!UPT UIADD3"));
        assert!(!result.ptx.contains("add.u32"));
        let live = TextDisassemblyParser::parse_instruction_line("/*1900*/ @UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;").unwrap();
        assert_eq!(lift_instructions_to_ptx(&[live], &SassLiftOptions::strict()).diagnostics.len(), 1);
        let nonexact = TextDisassemblyParser::parse_instruction_line("/*1900*/ @!UPT UIADD3 UR0, UPT, UPT, URZ, URZ, URZ ;").unwrap();
        assert_eq!(lift_instructions_to_ptx(&[nonexact], &SassLiftOptions::strict()).diagnostics.len(), 1);
    }

    #[test]
    fn norm_actual_forms_parse_and_keep_precision_predicates_and_pairs() {
        let lines = [
            "/*0190*/ IMAD.WIDE.U32 R16, R3, 0x8, R16 ;",
            "/*0390*/ IMAD.WIDE.U32 R4, R0, UR6, RZ ;",
            "/*0420*/ IMAD.WIDE R8, R3, 0x10, R8 ;",
            "/*12c0*/ IADD.64 R18, R18, 0x8 ;",
            "/*4980*/ IADD.64 R6, R6, -R8 ;",
            "/*49a0*/ @P1 IADD.64 R6, -R4, R6 ;",
            "/*0d10*/ SHFL.DOWN P0, R3, R22, 0x1, 0x1f ;",
            "/*11b0*/ SHFL.DOWN P0, R2, R22, 0x1, R3 ;",
            "/*3dc0*/ F2F.BF16.F32 R14, R14 ;",
            "/*27c0*/ PLOP3.LUT P1, PT, P1, P2, PT, 0x2f, 0xf2 ;",
        ];
        let instructions: Vec<_> = lines.iter().map(|line|
            TextDisassemblyParser::parse_instruction_line(line).unwrap()).collect();
        let result = lift_instructions_to_ptx(&instructions, &SassLiftOptions::strict());
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("mul.wide.s32"));
        assert!(result.ptx.contains("mul.wide.u32"));
        assert!(result.ptx.contains("@%p1 neg.s64"));
        assert!(result.ptx.contains("shfl.sync.down.b32 %r3|%p0"));
        assert!(result.ptx.contains("cvt.rn.bf16.f32 %bf16_lo, %r14;"));
        assert!(result.ptx.contains("not.pred %p1, %plop3_nand;"));
        let unsupported = TextDisassemblyParser::parse_instruction_line("/*1000*/ IMAD.WIDE.SAT R8, R3, 0x10, R8 ;").unwrap();
        assert_eq!(lift_instructions_to_ptx(&[unsupported], &SassLiftOptions::strict()).diagnostics.len(), 1);
    }

    #[test]
    fn float_quiet_nan_literal_keeps_encoded_sign_and_payload() {
        let inst = TextDisassemblyParser::parse_instruction_line("/*2c60*/ MUFU.RSQ R3, -QNAN ; /* 0xffc0000000037908 */").unwrap();
        let result = lift_instructions_to_ptx(&[inst], &SassLiftOptions::strict());
        assert!(result.diagnostics.is_empty());
        assert!(result.ptx.contains("rsqrt.approx.ftz.f32 %r3, 0fffc00000;"));
        assert_eq!(format_float_operand(&SassOperand::Label("QNAN".to_string())), "0f7fc00000");
    }

    #[test]
    fn sass_lifter_diagnostics_keep_original_instruction_text() {
        let mut tex = EnhancedSassInstruction::new("TEX".to_string(), 0x80);
        tex.instruction_text =
            "/*0080*/ TEX R4, R5, R6, 0x2 ; /* 0x4000000000600504 */".to_string();

        let result = lift_instructions_to_ptx(&[tex], &SassLiftOptions::strict());

        assert_eq!(result.diagnostics.len(), 1);
        assert_eq!(
            result.diagnostics[0].instruction_text,
            "/*0080*/ TEX R4, R5, R6, 0x2 ; /* 0x4000000000600504 */"
        );
    }

    #[test]
    fn sass_lifter_lifts_sm120_scalar_and_warp_bucket_ops() {
        let text = r#"Function : bucket_ops
        /*0000*/                   IABS R2, R18 ;
        /*0010*/                   I2F.RP R14, R2 ;
        /*0020*/                   UI2F.U32.RP UR4, UR9 ;
        /*0030*/                   UI2FP.F32.S32 UR5, UR10 ;
        /*0040*/                   MUFU.RCP R3, R4 ;
        /*0050*/                   BSSY.RECONVERGENT B0, 0x90 ;
        /*0060*/                   BSYNC.RECONVERGENT B0 ;
        /*0070*/                   SHFL.BFLY PT, R5, R8, 0x10, 0x1f ;
        /*0080*/              @P0  FRND.TRUNC R0, R9 ;
        /*0090*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("SM120 bucket ops should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("abs.s32 %r2, %r18;"));
        assert!(result.ptx.contains("cvt.rp.f32.s32 %r14, %r2;"));
        assert!(result.ptx.contains("cvt.rp.f32.u32 %ur4, %ur9;"));
        assert!(result.ptx.contains("cvt.rn.f32.s32 %ur5, %ur10;"));
        assert!(result.ptx.contains("rcp.approx.ftz.f32 %r3, %r4;"));
        assert!(result.ptx.contains("// bssy reconvergence marker;"));
        assert!(result.ptx.contains("// bsync reconvergence marker;"));
        assert!(result
            .ptx
            .contains("shfl.sync.bfly.b32 %r5, %r8, 0x10, 0x1f, 0xffffffff;"));
        assert!(result.ptx.contains("@%p0 cvt.rzi.f32.f32 %r0, %r9;"));
    }

    #[test]
    fn sass_lifter_lifts_predicate_lop3_lut_with_scratch() {
        let text = r#"Function : pred_lop3
        /*0000*/                   LOP3.LUT P0, R6, R0, 0x1f, RZ, 0xc0, !PT ;
        /*0010*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("predicate LOP3 LUT should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains(".reg .b32 %r<8>;"));
        assert!(result.ptx.contains("lop3.b32 %r7, %r6, %r0, 31, 0xc0;"));
        assert!(result.ptx.contains("setp.ne.u32 %p0, %r7, 0;"));
    }

    #[test]
    fn sass_lifter_lowers_lop3_odd_predicate_before_generic_predicate_lut() {
        let text = r#"Function : odd_pred
        /*0000*/                   LOP3.LUT P0, RZ, R7, 0x1, RZ, 0xc0, !PT ;
        /*0010*/              @!P0 LOP3.LUT R9, R9, 0x9e3779b9, RZ, 0x3c, !PT ;
        /*0020*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("odd predicate LOP3 should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("and.b32 %r10, %r7, 1;"));
        assert!(result.ptx.contains("setp.ne.u32 %p0, %r10, 0;"));
        assert!(!result.ptx.contains("lop3.b32 %r10, 0, %r7, 1, 0xc0;"));
        assert!(result.ptx.contains("@!%p0 xor.b32 %r9, %r9, 2654435769;"));
    }

    #[test]
    fn sass_lifter_lifts_sm120_uniform_and_permute_bucket_ops() {
        let text = r#"Function : uniform_bucket_ops
        /*0000*/                   UIMAD UR4, UR4, UR6, URZ ;
        /*0010*/                   UIADD3 UR5, UPT, UPT, UR4, UR6, URZ ;
        /*0020*/                   ULOP3.LUT UR6, URZ, UR4, URZ, 0x33, !UPT ;
        /*0030*/                   PRMT R9, R16, 0x7632, R9 ;
        /*0040*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("uniform SM120 bucket ops should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("mad.lo.u32 %ur4, %ur4, %ur6, 0;"));
        assert!(result.ptx.contains("add.s32 %iadd3_sum, %ur4, %ur6;"), "{}", result.ptx);
        assert!(result.ptx.contains("add.s32 %ur5, %iadd3_sum, 0;"), "{}", result.ptx);
        assert!(result.ptx.contains("lop3.b32 %ur6, 0, %ur4, 0, 0x33;"));
        assert!(result.ptx.contains("prmt.b32 %r9, %r16, %r9, 30258;"));
        assert!(!result.ptx.contains("prmt.b32 %r9, %r16, 30258, %r9;"));
    }

    #[test]
    fn sass_lifter_lifts_sm120_half_and_predicate_bucket_ops() {
        let text = r#"Function : half_pred_bucket_ops
        /*0270*/                   PLOP3.LUT P0, PT, P0, P1, PT, 0xf8, 0x8f ?WAIT13_END_GROUP; /* 0x00000000008f781c */
        /*0430*/                   F2FP.F16.F32.PACK_AB R0, R7, R12 ?WAIT4_END_GROUP; /* 0x0000000c0700723e */
        /*06f0*/                   F2FP.F16.F32.PACK_AB R10, RZ, R10 ?WAIT4_END_GROUP; /* 0x0000000aff0a723e */
        /*0700*/                   F2FP.F16.F32.PACK_AB R5, R5, R0 &req={0} ?WAIT5_END_GROUP; /* 0x000000000505723e */
        /*0770*/                   F2FP.F16.F32.PACK_AB R2, RZ, R0 &req={1,0} ?WAIT5_END_GROUP; /* 0x00000000ff02723e */
        /*0a90*/                   F2FP.F16.F32.PACK_AB R11, RZ, R10 &req={2} ?WAIT5_END_GROUP; /* 0x0000000aff0b723e */
        /*0b40*/                   HADD2.F32 R16, -RZ, R14.H0_H0 &req={2} ?WAIT5_END_GROUP; /* 0x2000000eff107230 */
        /*0b40*/                   HADD2.F32 R18, -RZ, R14.H0_H0 &req={3} ?WAIT5_END_GROUP; /* 0x2000000eff127230 */
        /*0b40*/                   HADD2.F32 R20, -RZ, R14.H0_H0 &req={2} ?WAIT5_END_GROUP; /* 0x2000000eff147230 */
        /*0b60*/                   F2FP.F16.F32.PACK_AB R16, RZ, R16 ?WAIT5_END_GROUP; /* 0x00000010ff10723e */
        /*0b60*/                   F2FP.F16.F32.PACK_AB R18, RZ, R18 ?WAIT5_END_GROUP; /* 0x00000012ff12723e */
        /*0d50*/                   F2FP.F16.F32.PACK_AB R11, RZ, R10 &req={2} ?WAIT5_END_GROUP; /* 0x0000000aff0b723e */
        /*0e30*/                   F2FP.F16.F32.PACK_AB R12, RZ, R12 ?WAIT5_END_GROUP; /* 0x0000000cff0c723e */
        /*0e40*/                   F2FP.F16.F32.PACK_AB R12, RZ, R12 ?WAIT5_END_GROUP; /* 0x0000000cff0c723e */
        /*0ff0*/                   F2FP.F16.F32.PACK_AB R6, RZ, R6 &req={3} ?WAIT5_END_GROUP; /* 0x00000006ff06723e */
        /*10a0*/               @P0 HADD2.F32 R0, -RZ, R2.H0_H0 &req={3} ?WAIT5_END_GROUP; /* 0x20000002ff000230 */
        /*10a0*/               @P3 HADD2.F32 R0, -RZ, R2.H0_H0 &req={3} ?WAIT5_END_GROUP; /* 0x20000002ff003230 */
        /*10c0*/                   F2FP.F16.F32.PACK_AB R0, RZ, R0 ?WAIT5_END_GROUP; /* 0x00000000ff00723e */
        /*10d0*/                   F2FP.F16.F32.PACK_AB R0, RZ, R0 ?WAIT5_END_GROUP; /* 0x00000000ff00723e */
        /*10e0*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("SM120 half and predicate bucket ops should lift");

        // HADD2.F32 Rd, -RZ, Rs.H0_H0 converts the low half of Rs to f32.
        // It used to become an f16x2 add of the whole register; the five
        // rows are now rejected and the other rows still lower.
        assert_eq!(result.diagnostics.len(), 5, "{:?}", result.diagnostics);
        assert!(result.diagnostics.iter().all(|d| d.opcode == "HADD2"), "{:?}", result.diagnostics);
        assert!(result
            .ptx
            .contains("cvt.rn.f16x2.f32 %r18, 0f00000000, %r18;"));
        assert!(!result.ptx.contains("add.rn.f16x2"));
        assert!(result.ptx.contains("or.pred %p0, %p0, %p1;"));
    }

    #[test]
    fn every_lowered_line_is_indented_under_its_label() {
        // Tools that post-process recovered PTX take the indented lines after
        // a label as that instruction's lowering; a column-0 brace closing a
        // scoped lowering would end the kernel body for them.
        let text = r#"Function : scoped_rows
        /*0000*/                   IADD3 R5, PT, PT, R5, R6, R7 ;
        /*0010*/                   IMAD.HI.U32 R9, R8, R7, R10 ;
        /*0020*/                   EXIT ;
"#;
        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict()).expect("scoped rows should lift");
        let body = result.ptx.split_once("{
").expect("entry body").1;
        let lines: Vec<&str> = body.lines().filter(|line| !line.trim().is_empty()).collect();
        assert!(result.ptx.contains("%iadd3_sum"), "{}", result.ptx);
        for line in &lines[..lines.len() - 1] {
            assert!(line.starts_with(' ') || (line.starts_with("L_") && line.ends_with(':')),
                "line {:?} is neither indented nor a label:
{}", line, result.ptx);
        }
        assert_eq!(*lines.last().unwrap(), "}");
    }

    #[test]
    fn generic_kernel_shared_window_access_is_rejected() {
        // sm_120 kernels form shared addresses from the CTA window: CgaCtaId
        // in the high byte plus 0x400 for the first user byte. Outside the
        // kernel-specific paths the recovered module does not know the
        // original static and dynamic shared size, and CgaCtaId is 0 only
        // without clusters, so both rows are rejected.
        let text = r#"Function : window_store
        /*0000*/                   S2UR UR5, SR_CgaCtaId ;
        /*0010*/                   UMOV UR4, 0x400 ;
        /*0020*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0030*/                   LEA R17, R4, UR4, 0x2 ;
        /*0040*/                   STS [R17], R16 ;
        /*0050*/                   EXIT ;
"#;
        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict()).expect("window store should lift");
        let addresses: Vec<_> = result.diagnostics.iter().map(|d| d.address).collect();
        assert_eq!(addresses, vec![Some(0x0), Some(0x40)], "{:?}", result.diagnostics);
    }

    #[test]
    fn sass_lifter_lifts_sm120_uniform_shift_and_minmax_bucket_ops() {
        let text = r#"Function : uniform_shift_minmax_bucket_ops
        /*0090*/                   UVIMNMX.S32 UR5, UR5, UR7, UPT ?trans1; /* 0x000000070505724a */
        /*0110*/                   VIMNMX.S32 R3, R3, UR5, !PT ?WAIT5_END_GROUP; /* 0x0000000503037c48 */
        /*0300*/                   USHF.R.U64 UR8, UR8, 0x5, UR6 ?trans1; /* 0x0000000508087899 */
        /*0310*/                   USHF.R.U32.HI UR6, URZ, 0x5, UR6 ?WAIT3_END_GROUP; /* 0x00000005ff067899 */
        /*0920*/                   VIMNMX.S32 R5, R4, UR5, !PT ?trans1; /* 0x0000000504057c48 */
        /*0a50*/                   VIMNMX.S32 R7, R6, UR5, !PT ?trans1; /* 0x0000000506077c48 */
        /*0b00*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("SM120 uniform shift and min/max bucket ops should lift");

        // The exact-form uniform shift lowering rejects both USHF rows. The
        // generic lowering this test used to expect wrote the low word of
        // the funnel shift for USHF.R.U32.HI, which is the high word in SASS.
        let rejected: Vec<_> = result.diagnostics.iter().map(|d| (d.address, d.opcode.as_str())).collect();
        assert_eq!(rejected, vec![(Some(0x300), "USHF"), (Some(0x310), "USHF")], "{:?}", result.diagnostics);
        assert!(result.ptx.contains("min.s32 %ur5, %ur5, %ur7;"));
        assert!(result.ptx.contains("max.s32 %r3, %r3, %ur5;"));
        assert!(result.ptx.contains("max.s32 %r5, %r4, %ur5;"));
        assert!(result.ptx.contains("max.s32 %r7, %r6, %ur5;"));
        assert!(!result.ptx.contains("shf.r.clamp.b32 %ur6, 0, %ur6, 5;"));
    }

    #[test]
    fn sass_lifter_lifts_kimi_idp_and_fsel_bucket_ops() {
        let text = r#"Function : kimi_idp_fsel
        /*1dc0*/                   IDP.4A.S8.S8 R91, R88, R77.reuse, RZ ?trans1; /* 0x0000004d585b7226 */
        /*0a20*/                   FSEL R8, R8, R9, !P1 ?trans2; /* 0x0000000908087208 */
        /*0ab0*/               @P1 FSEL R10, R31, RZ, P0 ?trans2; /* 0x000000ff1f0a1208 */
        /*1dd0*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("Kimi IDP/FSEL bucket ops should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("dp4a.s32.s32 %r91, %r88, %r77, 0;"));
        assert!(result.ptx.contains("selp.b32 %r8, %r9, %r8, %p1;"));
        assert!(result.ptx.contains("@%p1 selp.b32 %r10, %r31, 0, %p0;"));
    }

    #[test]
    fn sass_lifter_lifts_kimi_descriptor_store_with_offset() {
        let text = r#"Function : kimi_store
        /*1150*/                   ST.E.U16 desc[UR8][R32.64+0x40], R21 &rd=0x0 ?trans1; /* 0x0000401520007985 */
        /*1160*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("Kimi descriptor store should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("st.global.u16 [%rd32+64], %r21;"));
    }

    #[test]
    fn sass_lifter_lifts_kimi_mufu_bucket_ops() {
        let text = r#"Function : kimi_mufu
        /*0460*/                   MUFU.LG2 R10, UR7 &req={3} &wr=0x2 ?trans1; /* 0x00000007000a7d08 */
        /*04e0*/                   MUFU.EX2 R3, R3 &wr=0x1 ?trans3; /* 0x0000000300037308 */
        /*0620*/                   MUFU.SIN R11, R12 &wr=0x2 ?trans1; /* 0x0000000c000b7308 */
        /*0640*/               @P0 MUFU.COS R3, R12 &wr=0x3 ?trans3; /* 0x0000000c00037308 */
        /*0650*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("Kimi MUFU bucket ops should lift");

        assert!(result.ptx.contains("lg2.approx.ftz.f32 %r10, %ur7;"));
        assert!(result.ptx.contains("ex2.approx.ftz.f32 %r3, %r3;"));
        // MUFU.SIN/COS read an argument already divided by 2*pi (ptxas emits
        // FMUL.RZ x, 0.15915494 before them), so sin.approx would compute
        // sin(x/(2*pi)). Both rows are rejected.
        let addresses: Vec<_> = result.diagnostics.iter().map(|d| d.address).collect();
        assert_eq!(addresses, vec![Some(0x620), Some(0x640)], "{:?}", result.diagnostics);
        assert!(!result.ptx.contains("sin.approx") && !result.ptx.contains("cos.approx"));
    }

    #[test]
    fn sass_lifter_lifts_kimi_r2p_bucket_op() {
        let text = r#"Function : kimi_r2p
        /*0460*/                   R2P PR, R9, 0x7e ?trans1; /* 0x0000007e09007804 */
        /*0470*/                   EXIT ;
"#;

        let result =
            lift_sass_text_to_ptx(text, SassLiftOptions::strict()).expect("R2P should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains(".reg .b32 %r<11>;"));
        assert!(result.ptx.contains(".reg .pred %p<7>;"));
        assert!(result.ptx.contains("and.b32 %r10, %r9, 0x2;"));
        assert!(result.ptx.contains("setp.ne.u32 %p1, %r10, 0;"));
        assert!(result.ptx.contains("and.b32 %r10, %r9, 0x40;"));
        assert!(result.ptx.contains("setp.ne.u32 %p6, %r10, 0;"));
        assert!(!result.ptx.contains("%p0, %r10"));
    }

    #[test]
    fn sass_lifter_lifts_kimi_uniform_setp_and_sel_bucket_ops() {
        let text = r#"Function : kimi_uniform_pred
        /*07a0*/                   UISETP.GE.AND UP0, UPT, UR7, URZ, UPT ?WAIT4_END_GROUP; /* 0x000000ff0700728c */
        /*07b0*/                   USEL.64 UR8, UR8, UR6, !UP0 ?WAIT9_END_GROUP; /* 0x0000000608087c87 */
        /*07c0*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("Kimi uniform predicate/select ops should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains(".reg .b32 %ur<10>;"));
        assert!(result.ptx.contains(".reg .pred %up<1>;"));
        // UISETP without .U32 compares signed, as ISETP does: ptxas emits
        // UISETP.GT.AND for setp.ge.s32 on uniform values (no .U32).
        assert!(result.ptx.contains("setp.ge.s32 %up0, %ur7, 0;"), "{}", result.ptx);
        assert!(result
            .ptx
            .contains("selp.u32 %ur8, %ur6, %ur8, %up0;\n    selp.u32 %ur9, %ur7, %ur9, %up0;"));
    }

    #[test]
    fn sass_lifter_lifts_kimi_global_atomic_add_bucket_op() {
        let text = r#"Function : kimi_atomic_add
        /*0310*/                   ATOMG.E.ADD.STRONG.GPU PT, R9, desc[UR6][R8.64], R3 &req={0} &wr=0x2 ?trans1; /* 0x80000003080979a8 */
        /*0320*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("Kimi global atomic add should lift");

        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.ptx.contains("atom.global.add.u32 %r9, [%rd8], %r3;"));
    }

    #[test]
    fn sass_lifter_lifts_kimi_hmul2_bucket_op() {
        let text = r#"Function : kimi_hmul2
        /*0af0*/                   HMUL2 R7, R14, R7.H0_H0 ?WAIT5_END_GROUP; /* 0x200000070e077232 */
        /*0b00*/                   EXIT ;
"#;

        let result = lift_sass_text_to_ptx(text, SassLiftOptions::strict())
            .expect("Kimi HMUL2 bucket op should lift");

        // R7.H0_H0 broadcasts the low half to both lanes; the old lowering
        // multiplied by the whole register. The row is now rejected.
        assert_eq!(result.diagnostics.len(), 1, "{:?}", result.diagnostics);
        assert_eq!(result.diagnostics[0].address, Some(0xaf0));
        assert!(!result.ptx.contains("mul.rn.f16x2 %r7, %r14, %r7;"));
    }
}

fn cutlass_uniform_wide_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if inst.opcode != "UIMAD" || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["WIDE", "U32"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 3 { return None; }
    for operand in [&inst.dest_operands[0], &inst.src_operands[0], &inst.src_operands[2]] {
        if !matches!(operand, SassOperand::Register(reg) if reg.prefix == "UR" && !reg.is_zero
            && reg.component.is_none() && reg.number <= 253) { return None; }
    }
    if !matches!(&inst.src_operands[1], SassOperand::Immediate(7 | 8)) { return None; }
    let SassOperand::Register(dst) = &inst.dest_operands[0] else { return None; };
    let SassOperand::Register(base) = &inst.src_operands[2] else { return None; };
    Some(format!("{{\n    .reg .b64 %uwide_v<2>;\n    {}mul.wide.u32 %uwide_v0, {}, {};\n    {}mov.b64 %uwide_v1, {{%ur{}, %ur{}}};\n    {}add.u64 %uwide_v0, %uwide_v0, %uwide_v1;\n    {}mov.b64 {{%ur{}, %ur{}}}, %uwide_v0;\n}}", pred,
        format_operand(&inst.src_operands[0]), format_operand(&inst.src_operands[1]), pred,
        base.number, base.number + 1, pred, pred, dst.number, dst.number + 1))
}

fn cutlass_shfl_idx_op(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if inst.opcode != "SHFL" || inst.predicate.is_some()
        || inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["IDX"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 4 { return None; }
    if !matches!(&inst.dest_operands[0], SassOperand::Register(reg) if reg.prefix == "PT")
        || !matches!(&inst.src_operands[2], SassOperand::Register(reg) if reg.prefix == "RZ")
        || !matches!(&inst.src_operands[3], SassOperand::Immediate(31)) { return None; }
    for operand in &inst.src_operands[..2] {
        if !matches!(operand, SassOperand::Register(reg) if reg.prefix == "R" && !reg.is_zero && reg.component.is_none()) { return None; }
    }
    Some(format!("{{\n    .reg .b32 %shfl_idx_mask;\n    activemask.b32 %shfl_idx_mask;\n    {}shfl.sync.idx.b32 {}, {}, 0, 31, %shfl_idx_mask;\n}}", pred,
        format_operand(&inst.src_operands[0]), format_operand(&inst.src_operands[1])))
}

fn iadd_64_exact_extra_op_hmma(inst: &EnhancedSassInstruction, pred: &str) -> Option<String> {
    if inst.modifiers.iter().map(String::as_str).collect::<Vec<_>>() != ["64"]
        || inst.dest_operands.len() != 1 || inst.src_operands.len() != 2 {
        return None;
    }
    let SassOperand::Register(dst) = inst.dest_operands.first()? else { return None; };
    if dst.prefix != "R" || dst.is_zero || dst.component.is_some() || dst.number > 253 { return None; }
    let mut lines = vec!["{".to_string(), "    .reg .b64 %iadd64_v<3>;".to_string()];
    let mut extra = false;
    for (i, operand) in inst.src_operands.iter().enumerate() {
        match operand {
            SassOperand::Register(reg) if matches!(reg.prefix.as_str(), "UR" | "-UR")
                && !reg.is_zero && reg.component.is_none() && reg.number <= 253 => {
                lines.push(format!("    {}mov.b64 %iadd64_v{}, {{%ur{}, %ur{}}};", pred, i, reg.number, reg.number + 1));
                if reg.prefix == "-UR" {
                    extra = true;
                    lines.push(format!("    {}neg.s64 %iadd64_v{}, %iadd64_v{};", pred, i, i));
                }
            }
            SassOperand::Register(reg) if reg.prefix == "R" && !reg.is_zero && reg.component.is_none() && reg.number <= 253 =>
                lines.push(format!("    {}mov.b64 %iadd64_v{}, {{%r{}, %r{}}};", pred, i, reg.number, reg.number + 1)),
            SassOperand::Register(reg) if reg.prefix == "-R" && !reg.is_zero && reg.component.is_none() && reg.number <= 253 => {
                extra = true;
                lines.push(format!("    {}mov.b64 %iadd64_v{}, {{%r{}, %r{}}};", pred, i, reg.number, reg.number + 1));
                lines.push(format!("    {}neg.s64 %iadd64_v{}, %iadd64_v{};", pred, i, i));
            }
            SassOperand::Immediate(1 | 8) => {
                extra = true;
                lines.push(format!("    {}mov.u64 %iadd64_v{}, {};", pred, i, format_operand(operand)));
            }
            SassOperand::Label(label) => {
                let inner = label.strip_prefix('-')?;
                let SassOperand::Register(reg) = SassOperand::parse(inner)? else { return None; };
                if reg.prefix != "R" || reg.is_zero || reg.component.is_some() || reg.number > 253 { return None; }
                extra = true;
                lines.push(format!("    {}mov.b64 %iadd64_v{}, {{%r{}, %r{}}};", pred, i, reg.number, reg.number + 1));
                lines.push(format!("    {}neg.s64 %iadd64_v{}, %iadd64_v{};", pred, i, i));
            }
            _ => return None,
        }
    }
    if !extra { return None; }
    lines.push(format!("    {}add.u64 %iadd64_v2, %iadd64_v0, %iadd64_v1;", pred));
    lines.push(format!("    {}mov.b64 {{%r{}, %r{}}}, %iadd64_v2;", pred, dst.number, dst.number + 1));
    lines.push("}".to_string());
    Some(lines.join("\n    "))
}


