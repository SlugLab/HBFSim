//! Lowerings of the SASS lifter as they were before the exact-or-reject
//! change: sass/lifter/src/sass/lifter.rs of commit 98fa924, copied unchanged
//! except that its unit tests (the test module and two #[cfg(test)] functions)
//! are left out and the bridge at the end of
//! this file is added. The best-effort mode of lifter.rs calls lower_row for a
//! row it cannot lower exactly and records the result as an approximation.
//! Nothing here is used under --strict.
#![allow(dead_code, unused_imports, unused_variables, unused_mut)]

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
}

impl Default for SassLiftOptions {
    fn default() -> Self {
        Self {
            sm_version: 120,
            kernel_name: String::new(),
            include_sass_comments: true,
            emit_unsupported_comments: true,
        }
    }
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
    pub diagnostics: Vec<SassLiftDiagnostic>,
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
    branch_targets: HashSet<u64>,
    scratch_gpr: Option<String>,
    scratch_gpr2: Option<String>,
    scratch_b64: Option<String>,
    call_state: Option<CallLoweringState>,
    cuda_params: Vec<CudaParamDecl>,
    uses_cuda_param_abi: bool,
    uses_shared_memory: bool,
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
            branch_targets: HashSet::new(),
            scratch_gpr: None,
            scratch_gpr2: None,
            scratch_b64: None,
            call_state: None,
            cuda_params: Vec::new(),
            uses_cuda_param_abi: false,
            uses_shared_memory: false,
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
            self.output.push_str("// DOMAIN_RESTRICTED: exact embedding dstDim=srcDim=0; runtime validation required\n");
            // Both audited dimension-zero stride slots are upper words of
            // existing 8-byte parameter groups. Keep the established ABI.
            for param in &mut self.cuda_params {
                if matches!(param.index, 13 | 40) { param.width = CudaParamWidth::U64; }
            }
        }
        self.uses_cuda_param_abi = !self.cuda_params.is_empty();
        self.uses_shared_memory = uses_shared_memory(instructions);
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
        for inst in instructions {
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
            let lifted = scoped_window.or(scoped_division).or(scoped_stride).or(scoped_collective).or_else(|| {
                if scoped_integer {
                    self.unsupported(inst, "unsupported exact CUTLASS integer/predicate form")
                } else {
                    self.lift_instruction(inst)
                }
            });
            if let Some(line) = lifted {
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
            return self.unsupported(inst, "static uniform predicate form outside exact inactive UIADD3 support");
        }
        let pred = predicate_prefix(inst);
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
            "CS2R" if cs2r_reads_srz(inst) && !has_modifier(inst, "32") => self.unsupported(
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
                .or_else(|| self.unsupported(inst, "unsupported 64-bit MOV pair form")),
            "MOV32I" | "UMOV" if is_wide_memory_data(inst) =>
                self.unsupported(inst, "unsupported wide scalar move form"),
            "MOV" | "MOV32I" => Some(unary_op(
                inst,
                &pred,
                "mov",
                &data_type_suffix(inst, SassDataType::U32),
            )),
            "UMOV" => Some(unary_op(inst, &pred, "mov", "u32")),
            "ULEA" | "LEA" => lea_exact_op(inst, &pred)
                .or_else(|| self.unsupported(inst, "unsupported exact LEA form")),
            "IADD" if is_64bit_modifier(inst) => self
                .scratch_b64
                .as_deref()
                .and_then(|scratch| iadd_64_op(inst, &pred, scratch))
                .or_else(|| self.unsupported(inst, "IADD.64 register-pair form is not supported")),
            "IADD" => Some(binary_op(
                inst,
                &pred,
                "add",
                &data_type_suffix(inst, SassDataType::S32),
            )),
            "IADD3" if is_extended_iadd3(inst) => Some(iadd3_extended_op(
                inst,
                &pred,
                &data_type_suffix(inst, SassDataType::U32),
            )),
            "IADD3" if inst.src_operands.len() == 3 => Some(iadd3_op(
                inst,
                &pred,
                &data_type_suffix(inst, SassDataType::S32),
                self.scratch_gpr.as_deref(),
            )),
            "IADD3" if inst.src_operands.len() < 3 => Some(binary_op(
                inst,
                &pred,
                "add",
                &data_type_suffix(inst, SassDataType::S32),
            )),
            "IADD3" => self.unsupported(inst, "IADD3 extended operand lifting is not implemented"),
            "IMUL" => Some(binary_op(
                inst,
                &pred,
                "mul.lo",
                &data_type_suffix(inst, SassDataType::S32),
            )),
            "IMAD" if has_modifier(inst, "HI") && has_modifier(inst, "U32") =>
                imad_hi_u32_pair_op(inst, &pred)
                    .or_else(|| self.unsupported(inst, "Unsupported IMAD.HI.U32 accumulator pair form")),
            "IMAD" if has_modifier(inst, "WIDE") && !supported_imad_wide_pair_form(inst) =>
                self.unsupported(inst, "IMAD.WIDE operand form is not supported by pair repair"),
            "IMAD" if has_modifier(inst, "WIDE") => self
                .scratch_b64
                .as_deref()
                .map(|scratch| imad_wide_op(inst, &pred, scratch))
                .or_else(|| self.unsupported(inst, "IMAD.WIDE pair scratch is unavailable")),
            "IMAD" if has_modifier(inst, "HI") && !has_modifier(inst, "U32") =>
                self.unsupported(inst, "IMAD.HI form other than U32 is not supported"),
            "IMAD" if has_modifier(inst, "HI") => Some(imad_op(inst, &pred, "u32", "hi")),
            "IMAD" => Some(imad_op(
                inst,
                &pred,
                &data_type_suffix(inst, SassDataType::S32),
                "lo",
            )),
            "SHL" => Some(binary_op(inst, &pred, "shl", "b32")),
            "SHR" => Some(binary_op(
                inst,
                &pred,
                "shr",
                &data_type_suffix(inst, SassDataType::U32),
            )),
            "SHF" => Some(shf_op(inst, &pred, self.scratch_gpr.as_deref())),
            "USHF" => ushf_exact_op(inst, &pred)
                .or_else(|| self.unsupported(inst, "unsupported exact uniform shift form")),
            "VIMNMX" | "UVIMNMX" if vimnmx_static_operator(inst).is_some() => {
                Some(vimnmx_op(inst, &pred))
            }
            "VIMNMX" | "UVIMNMX" => self.unsupported(
                inst,
                "integer min/max dynamic selector lifting is not implemented",
            ),
            "LOP" if is_lop_lut(inst) => Some(lop3_lut_op(inst, &pred)),
            "LOP" if lop_binary_operator(inst).is_some() => Some(lop_binary_op(inst, &pred)),
            "LOP" => self.unsupported(inst, "logical operation lifting is not implemented"),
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
            "LOP3" => self.unsupported(inst, "LOP3 truth-table lifting is not implemented"),
            "ULOP3" if is_ulop3_lut(inst) => Some(lop3_lut_op(inst, &pred)),
            "ULOP3" => self.unsupported(inst, "uniform LOP3 lifting is not implemented"),
            "POPC" => Some(unary_op(inst, &pred, "popc", "b32")),
            "PRMT" => prmt_exact_op(inst, &pred)
                .or_else(|| self.unsupported(inst, "unsupported byte permutation operand/modifier form")),
            "FADD" => Some(float_binary_op(
                inst,
                &pred,
                "add",
                &data_type_suffix(inst, SassDataType::F32),
                self.scratch_gpr.as_deref(),
            )),
            "FMUL" => Some(float_binary_op(
                inst,
                &pred,
                "mul",
                &data_type_suffix(inst, SassDataType::F32),
                self.scratch_gpr.as_deref(),
            )),
            "FFMA" => Some(float_ternary_op(
                inst,
                &pred,
                "fma.rn",
                &data_type_suffix(inst, SassDataType::F32),
            )),
            "HFMA2" => hfma2_exact_op(inst, &pred)
                .or_else(|| self.unsupported(inst, "unsupported packed half FMA form")),
            "F2FP" if has_modifier(inst, "PACK_AB") => Some(f2fp_pack_ab_op(inst, &pred)),
            "F2FP" => self.unsupported(inst, "F2FP sub-operation lifting is not implemented"),
            "F2F" if exact_f2f_bf16_form(inst) => Some(f2f_bf16_op(inst, &pred)),
            "HADD2" if has_modifier(inst, "BF16_V2") => packed_bf16_add_op(inst, &pred)
                .or_else(|| self.unsupported(inst, "unsupported packed BF16 add form")),
            "HADD2" => Some(hadd2_op(inst, &pred, self.scratch_gpr.as_deref())),
            "HMUL2" if has_modifier(inst, "BF16_V2") => packed_bf16_mul_op(inst, &pred)
                .or_else(|| self.unsupported(inst, "unsupported packed BF16 multiply form")),
            "HMUL2" => Some(hmul2_op(inst, &pred, self.scratch_gpr.as_deref())),
            "IABS" => Some(unary_op(inst, &pred, "abs", "s32")),
            "I2F" | "I2FP" | "UI2F" | "UI2FP" => Some(i2fp_op(inst, &pred)),
            "UIMAD" if has_modifier(inst, "WIDE") => cutlass_uniform_wide_op(inst, &pred)
                .or_else(|| uniform_imad_wide_op(inst, &pred))
                .or_else(|| self.unsupported(inst, "unsupported uniform wide multiply form")),
            "UIMAD" => Some(ternary_op(inst, &pred, "mad.lo", "u32")),
            "UIADD3" if is_64bit_modifier(inst) => uiadd3_64_exact_op(inst, &pred)
                .or_else(|| self.unsupported(inst, "unsupported exact uniform wide add form")),
            "UIADD3" if is_wide_memory_data(inst) => self.unsupported(inst, "unsupported wide uniform add form"),
            "UIADD3" => Some(uiadd3_op(inst, &pred)),
            "F2I" => Some(f2i_op(inst, &pred)),
            "FRND" if has_modifier(inst, "TRUNC") => Some(frnd_trunc_op(inst, &pred)),
            "FRND" => self.unsupported(inst, "floating round mode lifting is not implemented"),
            "FMNMX" => Some(fmnmx_op(inst, &pred, self.scratch_gpr.as_deref())),
            "FSEL" => fsel_op(inst, &pred).or_else(|| {
                self.unsupported(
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
            "LDG" | "LDS" | "LDL" if is_wide_memory_data(inst) => self.unsupported(inst, "wide memory data load is not supported by pair repair"),
            "LDG" | "LDS" | "LDL" => Some(load_op(inst, &pred)),
            "LDC" | "LDCU" if has_modifier(inst, "128") =>
                cuda_param_quad_exact_op(inst)
                    .or_else(|| self.unsupported(inst, "Unsupported 128-bit constant parameter load form")),
            "LDC" | "LDCU" => Some(ldc_op(inst, &pred)),
            "STG" | "STS" if wide_memory_register_base(inst).is_some() => Some(wide_memory_op(inst, &pred)),
            "ST" | "STG" | "STS" | "STL" if is_wide_memory_data(inst) => self.unsupported(inst, "wide memory data store is not supported by pair repair"),
            "ST" | "STG" | "STS" | "STL" => Some(store_op(inst, &pred)),
            "ATOMG" | "ATOMS" => Some(atomic_op(inst, &pred)),
            "IDP" if is_idp_4a_s8_s8(inst) => Some(idp_4a_s8_s8_op(inst, &pred)),
            "IDP" => self.unsupported(inst, "integer dot-product mode lifting is not implemented"),
            "ISETP" | "FSETP" => Some(setp_op(
                inst,
                &pred,
                self.scratch_gpr.as_deref(),
                self.scratch_gpr2.as_deref(),
            )),
            "UISETP" => Some(uisetp_op(inst, &pred)),
            "SEL" if is_wide_memory_data(inst) => self.unsupported(inst, "unsupported wide select pair form"),
            "SEL" => Some(sel_op(inst, &pred)),
            "USEL" => Some(usel_op(inst, &pred)),
            "PLOP3" if is_plop3_binary_lut(inst) => Some(plop3_binary_lut_op(inst, &pred)),
            "PLOP3" => self.unsupported(inst, "predicate LOP3 lifting is not implemented"),
            "PSETP" => self.unsupported(inst, "predicate set lifting is not implemented"),
            "R2P" if supported_r2p_byte_form(inst) => Some(r2p_op(inst, &pred, self.scratch_gpr.as_deref())),
            "R2P" => self.unsupported(inst, "unsupported predicate byte restore form"),
            "BRA" if inst.modifiers.iter().any(|modifier| modifier == "U")
                && inst.dest_operands.len() + inst.src_operands.len() > 1 =>
            {
                uniform_operand_branch_op(inst)
                    .or_else(|| self.unsupported(inst, "Unsupported BRA.U operand predicate form"))
            }
            "BRA" | "BRX" | "JMP" => Some(branch_op(inst, &pred)),
            "JMX" | "JMXU" if branch_target(inst).is_some() => Some(branch_op(inst, &pred)),
            "JMX" | "JMXU" => self.unsupported(inst, "indirect branch lifting is not implemented"),
            "CALL" | "CAL" | "JCAL" if self.has_local_call_site(inst) => {
                Some(self.local_call_op(inst))
            }
            "CALL" | "CAL" | "JCAL" => {
                self.unsupported(inst, "direct call target lifting is not implemented")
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
            "EXIT" | "RET" => Some(format!("{}ret;", pred)),
            "HMMA" if self.options.sm_version == 120 && hmma_bf16_registers(inst).is_some() => {
                Some(lift_hmma_bf16(inst))
            }
            "HMMA" | "IMMA" | "BMMA" | "DMMA" => {
                self.unsupported(inst, "tensor instruction lifting is not implemented")
            }
            "SHFL" if has_modifier(inst, "BFLY") => Some(shfl_bfly_op(inst, &pred)),
            "SHFL" if cutlass_shfl_idx_op(inst, &pred).is_some() => cutlass_shfl_idx_op(inst, &pred),
            "SHFL" if exact_shfl_down_form(inst) => Some(shfl_down_op(inst, &pred)),
            "MUFU" if has_modifier(inst, "RSQ") => Some(mufu_rsq_op(inst, &pred)),
            "MUFU" if has_modifier(inst, "RCP") => Some(mufu_rcp_op(inst, &pred)),
            "MUFU" if has_modifier(inst, "LG2") => Some(mufu_unary_op(inst, &pred, "lg2")),
            "MUFU" if has_modifier(inst, "EX2") => Some(mufu_unary_op(inst, &pred, "ex2")),
            "MUFU" if has_modifier(inst, "SIN") => Some(mufu_unary_op(inst, &pred, "sin")),
            "MUFU" if has_modifier(inst, "COS") => Some(mufu_unary_op(inst, &pred, "cos")),
            "MUFU" => self.unsupported(inst, "MUFU sub-operation lifting is not implemented"),
            _ => self.unsupported(inst, "instruction lifting is not implemented"),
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
            let inner = absolute_label_inner(label).unwrap_or(label.as_str());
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
    match reg.prefix.as_str() {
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

// The observed extra IADD.64 forms use one small immediate or one negated R
// pair. Keep the original register-pair helper for every previously supported
// form. Local b64 snapshots make source/destination overlap harmless.
fn float_binary_op(
    inst: &EnhancedSassInstruction,
    pred: &str,
    op: &str,
    ty: &str,
    scratch_gpr: Option<&str>,
) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let raw_src0 = inst
        .src_operands
        .first()
        .map(format_float_operand)
        .unwrap_or_else(|| format_f32_literal(0.0));
    let raw_src1 = inst
        .src_operands
        .get(1)
        .map(format_float_operand)
        .unwrap_or_else(|| format_f32_literal(0.0));
    let abs_src0 = inst.src_operands.first().and_then(abs_float_operand);
    let abs_src1 = inst.src_operands.get(1).and_then(abs_float_operand);
    let src0 = abs_src0.clone().unwrap_or(raw_src0);
    let src1 = abs_src1.clone().unwrap_or(raw_src1);
    match (abs_src0, abs_src1) {
        (Some(abs0), Some(abs1)) => {
            let scratch = scratch_gpr.unwrap_or(&dst);
            format!(
                "{}abs.f32 {}, {};\n    {}abs.f32 {}, {};\n    {}{}.{} {}, {}, {};",
                pred, scratch, abs0, pred, dst, abs1, pred, op, ty, dst, scratch, dst
            )
        }
        (Some(abs0), None) => {
            let scratch = scratch_gpr.unwrap_or(&dst);
            format!(
                "{}abs.f32 {}, {};\n    {}{}.{} {}, {}, {};",
                pred, scratch, abs0, pred, op, ty, dst, scratch, src1
            )
        }
        (None, Some(abs1)) => {
            let scratch = scratch_gpr.unwrap_or(&dst);
            format!(
                "{}abs.f32 {}, {};\n    {}{}.{} {}, {}, {};",
                pred, scratch, abs1, pred, op, ty, dst, src0, scratch
            )
        }
        (None, None) => format!("{}{}.{} {}, {}, {};", pred, op, ty, dst, src0, src1),
    }
}

fn iadd3_op(
    inst: &EnhancedSassInstruction,
    pred: &str,
    ty: &str,
    scratch_gpr: Option<&str>,
) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let values: Vec<String> = inst
        .src_operands
        .iter()
        .filter_map(format_integer_data_operand)
        .take(3)
        .collect();
    let src0 = values.first().cloned().unwrap_or_else(|| "0".to_string());
    let src1 = values.get(1).cloned().unwrap_or_else(|| "0".to_string());
    let src2 = values.get(2).cloned().unwrap_or_else(|| "0".to_string());
    let scratch = scratch_gpr.unwrap_or("%r0");
    format!(
        "{}add.{} {}, {}, {};\n    {}add.{} {}, {}, {};",
        pred, ty, scratch, src0, src1, pred, ty, dst, scratch, src2
    )
}

fn imad_op(inst: &EnhancedSassInstruction, pred: &str, ty: &str, mode: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let values: Vec<String> = inst
        .src_operands
        .iter()
        .filter_map(format_integer_data_operand)
        .take(3)
        .collect();
    let src0 = values.first().cloned().unwrap_or_else(|| "0".to_string());
    let src1 = values.get(1).cloned().unwrap_or_else(|| "0".to_string());
    let src2 = values.get(2).cloned().unwrap_or_else(|| "0".to_string());
    format!(
        "{}mad.{}.{} {}, {}, {}, {};",
        pred, mode, ty, dst, src0, src1, src2
    )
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

fn ternary_op(inst: &EnhancedSassInstruction, pred: &str, op: &str, ty: &str) -> String {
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
    format!(
        "{}{}.{} {}, {}, {}, {};",
        pred, op, ty, dst, src0, src1, src2
    )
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

fn uiadd3_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%ur0".to_string());
    let values: Vec<String> = inst
        .src_operands
        .iter()
        .filter_map(format_integer_data_operand)
        .take(3)
        .collect();
    let src0 = values.first().cloned().unwrap_or_else(|| "0".to_string());
    let src1 = values.get(1).cloned().unwrap_or_else(|| "0".to_string());
    let src2 = values.get(2).cloned().unwrap_or_else(|| "0".to_string());
    let values = [src0, src1, src2];
    let first_idx = values.iter().position(|src| src == &dst).unwrap_or(0);
    let second_idx = if first_idx == 0 { 1 } else { 0 };
    let third_idx = (0..3)
        .find(|idx| *idx != first_idx && *idx != second_idx)
        .unwrap_or(2);

    format!(
        "{}add.u32 {}, {}, {};\n    {}add.u32 {}, {}, {};",
        pred, dst, values[first_idx], values[second_idx], pred, dst, dst, values[third_idx]
    )
}

fn float_ternary_op(inst: &EnhancedSassInstruction, pred: &str, op: &str, ty: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src0 = inst
        .src_operands
        .first()
        .map(format_float_operand)
        .unwrap_or_else(|| format_f32_literal(0.0));
    let src1 = inst
        .src_operands
        .get(1)
        .map(format_float_operand)
        .unwrap_or_else(|| format_f32_literal(0.0));
    let src2 = inst
        .src_operands
        .get(2)
        .map(format_float_operand)
        .unwrap_or_else(|| format_f32_literal(0.0));
    format!(
        "{}{}.{} {}, {}, {}, {};",
        pred, op, ty, dst, src0, src1, src2
    )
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

fn i2fp_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let rounding = if has_modifier(inst, "RP") {
        "rp"
    } else if has_modifier(inst, "RM") {
        "rm"
    } else if has_modifier(inst, "RZ") {
        "rz"
    } else {
        "rn"
    };
    let dst_ty = if has_modifier(inst, "F64") {
        "f64"
    } else if has_modifier(inst, "F16") {
        "f16"
    } else {
        "f32"
    };
    let src_ty = if has_modifier(inst, "U64") {
        "u64"
    } else if has_modifier(inst, "S64") {
        "s64"
    } else if has_modifier(inst, "U32") {
        "u32"
    } else {
        "s32"
    };
    let src = inst
        .src_operands
        .first()
        .map(|operand| {
            if matches!(src_ty, "u64" | "s64") {
                match operand {
                    SassOperand::Register(reg) if reg.prefix == "UR" && !reg.is_zero => {
                        format!("%rd{}", reg.number)
                    }
                    _ => format_rd_operand(operand),
                }
            } else {
                format_operand(operand)
            }
        })
        .unwrap_or_else(|| "0".to_string());
    let src_setup = inst
        .src_operands
        .first()
        .and_then(|operand| {
            if !matches!(src_ty, "u64" | "s64") {
                return None;
            }
            match operand {
                SassOperand::Register(reg) if reg.prefix == "UR" && !reg.is_zero => {
                    let (setup, _) =
                        wide_base_operand_setup(&format!("%rd{}", reg.number), operand, pred);
                    Some(setup)
                }
                _ => None,
            }
        })
        .unwrap_or_default();
    if !src_setup.is_empty() {
        return format!(
            "{}\n    {}cvt.{}.{}.{} {}, {};",
            src_setup, pred, rounding, dst_ty, src_ty, dst, src
        );
    }
    format!(
        "{}cvt.{}.{}.{} {}, {};",
        pred, rounding, dst_ty, src_ty, dst, src
    )
}

fn f2i_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    format!("{}cvt.rzi.u32.f32 {}, {};", pred, dst, src)
}

fn frnd_trunc_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    format!("{}cvt.rzi.f32.f32 {}, {};", pred, dst, src)
}

fn mufu_rsq_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src = inst
        .src_operands
        .first()
        .map(format_float_operand)
        .unwrap_or_else(|| "0".to_string());
    format!("{}rsqrt.approx.ftz.f32 {}, {};", pred, dst, src)
}

fn mufu_rcp_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src = inst
        .src_operands
        .first()
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    format!("{}rcp.approx.ftz.f32 {}, {};", pred, dst, src)
}

fn mufu_unary_op(inst: &EnhancedSassInstruction, pred: &str, op: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let src = inst
        .src_operands
        .first()
        .map(format_float_operand)
        .unwrap_or_else(|| format_f32_literal(0.0));
    format!("{}{}.approx.ftz.f32 {}, {};", pred, op, dst, src)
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

fn fmnmx_op(inst: &EnhancedSassInstruction, pred: &str, scratch_gpr: Option<&str>) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let op = fmnmx_operator(inst);
    let raw_src0 = inst
        .src_operands
        .first()
        .map(format_float_operand)
        .unwrap_or_else(|| format_f32_literal(0.0));
    let raw_src1 = inst
        .src_operands
        .get(1)
        .map(format_float_operand)
        .unwrap_or_else(|| format_f32_literal(0.0));
    let abs_src0 = inst.src_operands.first().and_then(abs_float_operand);
    let abs_src1 = inst.src_operands.get(1).and_then(abs_float_operand);
    let src0 = abs_src0.clone().unwrap_or(raw_src0);
    let src1 = abs_src1.clone().unwrap_or(raw_src1);
    match (abs_src0, abs_src1) {
        (Some(abs0), Some(abs1)) => {
            let scratch = scratch_gpr.unwrap_or(&dst);
            format!(
                "{}abs.f32 {}, {};\n    {}abs.f32 {}, {};\n    {}{}.f32 {}, {}, {};",
                pred, scratch, abs0, pred, dst, abs1, pred, op, dst, scratch, dst
            )
        }
        (Some(abs0), None) => {
            let scratch = scratch_gpr.unwrap_or(&dst);
            format!(
                "{}abs.f32 {}, {};\n    {}{}.f32 {}, {}, {};",
                pred, scratch, abs0, pred, op, dst, scratch, src1
            )
        }
        (None, Some(abs1)) => {
            let scratch = scratch_gpr.unwrap_or(&dst);
            format!(
                "{}abs.f32 {}, {};\n    {}{}.f32 {}, {}, {};",
                pred, scratch, abs1, pred, op, dst, src0, scratch
            )
        }
        (None, None) => format!("{}{}.f32 {}, {}, {};", pred, op, dst, src0, src1),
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

fn shf_op(inst: &EnhancedSassInstruction, pred: &str, scratch_gpr: Option<&str>) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let amount = inst
        .src_operands
        .get(1)
        .map(format_operand)
        .unwrap_or_else(|| "0".to_string());
    if has_modifier(inst, "R") {
        let src0 = inst
            .src_operands
            .first()
            .map(format_operand)
            .unwrap_or_else(|| "0".to_string());
        let src1 = inst
            .src_operands
            .get(2)
            .map(format_operand)
            .unwrap_or_else(|| "0".to_string());
        if has_modifier(inst, "U64") || has_modifier(inst, "S64") {
            format!(
                "{}shf.r.clamp.b32 {}, {}, {}, {};",
                pred, dst, src0, src1, amount
            )
        } else {
            format!(
                "{}shr.{} {}, {}, {};",
                pred,
                data_type_suffix(inst, SassDataType::U32),
                dst,
                src1,
                amount
            )
        }
    } else if is_shf_left_rotate(inst) {
        let value = inst
            .src_operands
            .first()
            .map(format_operand)
            .unwrap_or_else(|| "0".to_string());
        let scratch = scratch_gpr.unwrap_or("%r0");
        let right_amount = shift_amount_immediate(inst)
            .map(|amount| 32 - amount)
            .unwrap_or(0);
        format!(
            "{}shl.b32 {}, {}, {};\n    {}shr.u32 {}, {}, {};\n    {}or.b32 {}, {}, {};",
            pred, dst, value, amount, pred, scratch, value, right_amount, pred, dst, dst, scratch
        )
    } else {
        let value = inst
            .src_operands
            .first()
            .map(format_operand)
            .unwrap_or_else(|| "0".to_string());
        format!("{}shl.b32 {}, {}, {};", pred, dst, value, amount)
    }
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
    format!(
        "{}{}ld.{}.{} {}, {};",
        setup,
        pred,
        memory_space_suffix(inst),
        data_type_suffix(inst, SassDataType::U32),
        dst,
        addr
    )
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

    format!(
        "{}atom.{}.{}.{} {}, {}, {};",
        pred,
        memory_space_suffix(inst),
        atomic_operation_suffix(inst),
        data_type_suffix(inst, SassDataType::U32),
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

fn setp_op(
    inst: &EnhancedSassInstruction,
    pred: &str,
    scratch_gpr: Option<&str>,
    scratch_gpr2: Option<&str>,
) -> String {
    if inst.opcode == "FSETP" {
        return fsetp_op(inst, pred, scratch_gpr, scratch_gpr2);
    }

    let dst = dest_operand(inst).unwrap_or_else(|| "%p0".to_string());
    let (src0, src1) = setp_compare_operands(inst);
    let default_ty = match inst.opcode.as_str() {
        "PSETP" => SassDataType::Pred,
        _ => SassDataType::S32,
    };
    format!(
        "{}setp.{}.{} {}, {}, {};",
        pred,
        comparison_suffix(inst),
        setp_data_type_suffix(inst, default_ty, &src0, &src1),
        dst,
        src0,
        src1
    )
}

fn fsetp_op(
    inst: &EnhancedSassInstruction,
    pred: &str,
    scratch_gpr: Option<&str>,
    scratch_gpr2: Option<&str>,
) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%p0".to_string());
    let (src0_operand, src1_operand) = setp_compare_operand_refs(inst);
    let raw_src0 = src0_operand
        .map(format_float_operand)
        .unwrap_or_else(|| format_f32_literal(0.0));
    let raw_src1 = src1_operand
        .map(format_float_operand)
        .unwrap_or_else(|| format_f32_literal(0.0));
    let abs_src0 = src0_operand.and_then(abs_float_operand);
    let abs_src1 = src1_operand.and_then(abs_float_operand);
    // GEU is an unordered floating-point comparison: it is true when either
    // operand is NaN. The generic integer comparison selector does not encode
    // that behavior and otherwise falls back to equality.
    let suffix = if has_modifier(inst, "GEU") {
        "geu".to_string()
    } else {
        comparison_suffix(inst)
    };
    match (abs_src0, abs_src1) {
        (Some(abs0), Some(abs1)) => {
            let scratch0 = scratch_gpr.unwrap_or("%r0");
            let scratch1 = scratch_gpr2.unwrap_or("%r1");
            format!(
                "{}abs.f32 {}, {};\n    {}abs.f32 {}, {};\n    {}setp.{}.f32 {}, {}, {};",
                pred, scratch0, abs0, pred, scratch1, abs1, pred, suffix, dst, scratch0, scratch1
            )
        }
        (Some(abs0), None) => {
            let scratch = scratch_gpr.unwrap_or("%r0");
            format!(
                "{}abs.f32 {}, {};\n    {}setp.{}.f32 {}, {}, {};",
                pred, scratch, abs0, pred, suffix, dst, scratch, raw_src1
            )
        }
        (None, Some(abs1)) => {
            let scratch = scratch_gpr.unwrap_or("%r0");
            format!(
                "{}abs.f32 {}, {};\n    {}setp.{}.f32 {}, {}, {};",
                pred, scratch, abs1, pred, suffix, dst, raw_src0, scratch
            )
        }
        (None, None) => format!(
            "{}setp.{}.f32 {}, {}, {};",
            pred, suffix, dst, raw_src0, raw_src1
        ),
    }
}

fn uisetp_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%up0".to_string());
    let (src0, src1) = uisetp_compare_operands(inst);
    format!(
        "{}setp.{}.{} {}, {}, {};",
        pred,
        comparison_suffix(inst),
        setp_data_type_suffix(inst, SassDataType::U32, &src0, &src1),
        dst,
        src0,
        src1
    )
}

fn setp_data_type_suffix(
    inst: &EnhancedSassInstruction,
    default_ty: SassDataType,
    src0: &str,
    src1: &str,
) -> String {
    let suffix = data_type_suffix(inst, default_ty);
    if matches!(suffix.as_str(), "s64" | "u64")
        && !(src0.starts_with("%rd") && src1.starts_with("%rd"))
    {
        match suffix.as_str() {
            "u64" => "u32".to_string(),
            _ => "s32".to_string(),
        }
    } else {
        suffix
    }
}

fn setp_compare_operands(inst: &EnhancedSassInstruction) -> (String, String) {
    let (src0, src1) = setp_compare_operand_refs(inst);
    (
        src0.map(format_operand).unwrap_or_else(|| "0".to_string()),
        src1.map(format_operand).unwrap_or_else(|| "0".to_string()),
    )
}

fn setp_compare_operand_refs(
    inst: &EnhancedSassInstruction,
) -> (Option<&SassOperand>, Option<&SassOperand>) {
    if inst.src_operands.len() >= 4 && is_pt_register_operand(&inst.src_operands[0]) {
        return (inst.src_operands.get(1), inst.src_operands.get(2));
    }

    (inst.src_operands.first(), inst.src_operands.get(1))
}

fn uisetp_compare_operands(inst: &EnhancedSassInstruction) -> (String, String) {
    if inst.src_operands.len() >= 4 && static_predicate_value(&inst.src_operands[0]).is_some() {
        return (
            format_operand(&inst.src_operands[1]),
            format_operand(&inst.src_operands[2]),
        );
    }

    setp_compare_operands(inst)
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
    }    let load_region = if x2 { (0x10c0..=0x20b0).contains(&inst.address) } else { (0x1340..=0x1810).contains(&inst.address) };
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
    // PTX generic ld consumes a valid cvta.shared pointer. Snapshot the entire
    // pair before writing its destination, including pointer/destination alias.
    Some(format!("{}\n    ld.u32 {}, {};", setup, format_register(dst), address))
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

fn is_extended_iadd3(inst: &EnhancedSassInstruction) -> bool {
    inst.opcode == "IADD3" && inst.src_operands.len() > 3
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

fn fmnmx_operator(inst: &EnhancedSassInstruction) -> &'static str {
    match inst.src_operands.get(2).and_then(static_predicate_value) {
        Some(false) => "max",
        _ => "min",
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

fn label_for_address(address: u64) -> String {
    format!("L_{:04x}", address)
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




// ---------------------------------------------------------------------------
// Bridge used by the best-effort mode of lifter.rs (added after 98fa924).
// ---------------------------------------------------------------------------

/// A lowering for one SASS row that the exact lowerings of lifter.rs reject.
pub(super) struct LegacyRow {
    pub text: String,
    pub source: &'static str,
}

pub(super) const SOURCE_98FA924: &str = "lowering of the lifter before the exact-or-reject change (commit 98fa924)";
pub(super) const SOURCE_FORKS: &str = "lowering of the hmma v19 / norm v23 research lifters";

/// Lowers one row the way the lifter did at 98fa924; for the rows 98fa924
/// itself rejected, applies the generic lowering the hmma v19 and norm v23
/// research lifters used. Err carries the 98fa924 diagnostic when neither has
/// a lowering.
pub(super) fn lower_row(
    sm_version: u32,
    kernel_name: &str,
    scratch_gpr: Option<String>,
    scratch_gpr2: Option<String>,
    scratch_b64: Option<String>,
    inst: &EnhancedSassInstruction,
) -> Result<LegacyRow, String> {
    let options = SassLiftOptions {
        sm_version,
        kernel_name: kernel_name.to_string(),
        include_sass_comments: false,
        emit_unsupported_comments: true,
    };
    let mut ctx = LiftContext::new(&options);
    ctx.scratch_gpr = scratch_gpr;
    ctx.scratch_gpr2 = scratch_gpr2;
    ctx.scratch_b64 = scratch_b64;
    let lowered = ctx.lift_instruction(inst);
    if ctx.diagnostics.is_empty() {
        if let Some(text) = lowered {
            return Ok(LegacyRow { text, source: SOURCE_98FA924 });
        }
    }
    let message = ctx.diagnostics.first().map(|d| d.message.clone())
        .unwrap_or_else(|| "no lowering".to_string());
    let pred = predicate_prefix(inst);
    // hmma v19 / norm v23 dispatch arms that differ from 98fa924 only where
    // 98fa924 rejects (lift_instruction of both forks, read 2026-12-18).
    let fork = match inst.opcode.as_str() {
        // hmma v19 had no SEL.64 arm: the generic SEL arm wrote a 32-bit selp
        // of the low registers (as in its CUTLASS oracle PTX).
        "SEL" => {
            let mut narrow = inst.clone();
            narrow.modifiers.retain(|m| m != "64");
            narrow.data_type = None;
            Some(sel_op(&narrow, &pred))
        }
        "IMAD" if has_modifier(inst, "HI") && has_modifier(inst, "U32") => Some(imad_op(inst, &pred, "u32", "hi")),
        "MOV32I" => Some(unary_op(inst, &pred, "mov", &data_type_suffix(inst, SassDataType::U32))),
        "UMOV" => Some(unary_op(inst, &pred, "mov", "u32")),
        "PRMT" => Some(ternary_op(inst, &pred, "prmt", "b32")),
        "HFMA2" => Some(hfma2_constant_op(inst, &pred)),
        "UIADD3" if !is_64bit_modifier(inst) => Some(uiadd3_op(inst, &pred)),
        "LDC" | "LDCU" if has_modifier(inst, "128") => Some(ldc_op(inst, &pred)),
        "R2P" => Some(r2p_op(inst, &pred, ctx.scratch_gpr.as_deref())),
        _ => None,
    };
    fork.map(|text| LegacyRow { text, source: SOURCE_FORKS }).ok_or(message)
}

/// hmma v19 lifter: HFMA2 written as a move of the packed constant held in
/// the upper half of the instruction encoding.
fn hfma2_constant_op(inst: &EnhancedSassInstruction, pred: &str) -> String {
    let dst = dest_operand(inst).unwrap_or_else(|| "%r0".to_string());
    let bits = extract_sass_encoding(inst)
        .map(|encoding| (encoding >> 32) as u32)
        .unwrap_or(0);
    format!("{}mov.b32 {}, 0x{:08x};", pred, dst, bits)
}
