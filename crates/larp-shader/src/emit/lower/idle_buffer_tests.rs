// Tests for the byte-0 address of buffer loads in lanes outside their guard
// (`with_idle_buffer_reads`, `Lower::idle_zero`): synthetic compute programs, lowered on
// the CPU; how many selects the lowering made is counted per thread.

use super::take_idle_zeros;
use super::with_idle_buffer_reads;
use crate::emit::bitcode::{Bin, Finished, Op, V, take_finished};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOPC `v_cmp_eq_u32 vcc_lo, k, v0` (k an inline constant 0..=64).
const fn v_cmp_eq_v0(k: u32) -> u32 {
    0x7C00_0000 | 0xC2 << 17 | (128 + k)
}

const fn s_and_saveexec_vcc32(sdst: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x3C << 8 | 106
}

const fn s_or_exec32(s: u32) -> u32 {
    0x8000_0000 | 0x10 << 23 | 126 << 16 | s << 8 | 126
}


const fn s_cmp_eq_u32(src0: u8, src1: u8) -> u32 {
    0xBF00_0000 | 0x06 << 16 | (src1 as u32) << 8 | src0 as u32
}

const fn s_cbranch_scc0(rel: i16) -> u32 {
    0xBF80_0000 | 0x04 << 16 | (rel as u16) as u32
}

/// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:byte_off`
/// (soffset the inline constant 0).
const fn mubuf(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | (op as u32 >> 7 & 1) << 25 | (op as u32 & 0x7F) << 18 | (idxen as u32) << 13 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
    [
        0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
        0x80 << 24 | (op as u32 >> 3 & 1) << 21 | (srsrc as u32 >> 2 & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// A one-thread compute program: root constants in `s0..s3`, a table's descriptor in
/// `s[8:11]` from user data 4; `body` runs, then `s_endpgm`. `force_guard` marks its buffer
/// instructions guarded in `structure`, so the test sees the load paths and their selects;
/// the real shaders' guards come from their own code.
fn lower_cs(body: &[u32], kind: ResourceType, stride: u32, force_guard: bool) -> Result<Vec<u8>, String> {
    let mut words = vec![s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend_from_slice(&s_load_dwordx4(12, 6));
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 12, 0));
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            },
        ],
        used: vec![UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }, UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 6,
            slot: 2,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 8 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).map_err(|e| e.to_string())?;
    let mut st = structure::structure(&p).map_err(|e| e.to_string())?;
    if force_guard {
        let varying = st
            .guards
            .iter()
            .flatten()
            .find_map(|g| *g)
            .ok_or("no varying guard in the program")?;
        for (bi, block) in p.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                if inst.name().starts_with("buffer_") || inst.name().starts_with("tbuffer_") {
                    st.guards[bi][ii] = Some(varying);
                }
            }
        }
    }
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).map_err(|e| e.to_string())?;
    let stage_io = io::raise(&p, &native).map_err(|e| e.to_string())?;
    super::lower(&super::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &stage_io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .map(|l| l.dxil)
    .map_err(|e| e.to_string())
}

/// Lower `body` with `idle` on: how many idle-lane zero selects it made, and its DXIL.
fn lower_with_count(
    body: &[u32],
    kind: ResourceType,
    stride: u32,
    idle: bool,
    force_guard: bool,
) -> (usize, Vec<u8>) {
    let _ = take_idle_zeros();
    let dxil = with_idle_buffer_reads(idle, || lower_cs(body, kind, stride, force_guard)).expect("lower");
    (take_idle_zeros(), dxil)
}


/// The defining instruction of each `%N` in a disassembly.
fn defs(text: &str) -> std::collections::HashMap<&str, &str> {
    text.lines()
        .filter_map(|l| l.trim().split_once(" = "))
        .filter(|(a, _)| a.starts_with('%'))
        .collect()
}

/// The `%` tokens an instruction reads.
fn tokens(inst: &str) -> impl Iterator<Item = &str> {
    inst.split(|c: char| !(c == '%' || c.is_ascii_alphanumeric()))
        .filter(|t| t.len() > 1 && t.starts_with('%'))
}


/// A `select i1 %guard, i32 %active, i32 0` in the final DXIL.
struct SelectZero {
    result: String,
    guard: String,
    active: String,
}

fn selects_zero(text: &str) -> Vec<SelectZero> {
    text.lines()
        .filter_map(|l| {
            let (result, rest) = l.trim().split_once(" = ")?;
            if !result.starts_with('%') {
                return None;
            }
            let rest = rest.strip_prefix("select i1 ")?;
            let (guard, rest) = rest.split_once(", i32 ")?;
            let (active, zero) = rest.rsplit_once(", i32 ")?;
            (zero == "0").then(|| SelectZero {
                result: result.into(),
                guard: guard.into(),
                active: active.into(),
            })
        })
        .collect()
}

/// The index of a `dx.op` buffer load line, if it is one.
fn load_index<'a>(line: &'a str, op: &str) -> Option<&'a str> {
    if line.trim_start().starts_with("declare") || !line.contains(op) {
        return None;
    }
    line.split("Handle ").nth(1)?.split(", i32 ").nth(1)?.split(',').next().map(str::trim)
}

/// The `select(guard, active, 0)` a load's immediate index reaches through only
/// zero-preserving wrappers (`UMin`, `and` with a constant, `lshr 2`). `None` for an `add`,
/// a `sub`, or any other arithmetic outside the select.
fn immediate_select<'a>(defs: &std::collections::HashMap<&'a str, &'a str>, mut v: &'a str) -> Option<(String, String)> {
    for _ in 0..8 {
        let d = *defs.get(v)?;
        if let Some(rest) = d.strip_prefix("select i1 ") {
            let (guard, rest) = rest.split_once(", i32 ")?;
            let (active, zero) = rest.rsplit_once(", i32 ")?;
            return (zero == "0").then(|| (guard.into(), active.into()));
        }
        if d.contains("@dx.op.binary.i32(i32 40,") {
            let rest = d.split_once("(i32 40, ")?.1;
            v = rest.split(',').next()?.trim().strip_prefix("i32 ")?;
        } else if let Some(rest) = d.strip_prefix("and i32 ") {
            v = rest.split(',').next()?.trim();
        } else if let Some(rest) = d.strip_prefix("lshr i32 ") {
            v = rest.split(',').next()?.trim();
        } else {
            return None;
        }
    }
    None
}

/// A negative self-test of the matcher: arithmetic after the select is rejected.
#[test]
fn dxil_matcher_rejects_arithmetic_after_the_select() {
    let text = "  %1 = select i1 %2, i32 %3, i32 0\n  %4 = add i32 %1, 12\n  %5 = call %dx.types.ResRet.f32 @dx.op.rawBufferLoad.f32(i32 139, %dx.types.Handle %h, i32 %4, i32 undef, i8 1, i32 4)";
    let defs = defs(text);
    assert!(immediate_select(&defs, "%4").is_none(), "add after select must be rejected");
}

/// A guarded raw load: lane 0 active, unaligned byte offset 1 in `v5` through the
/// descriptor in `s[8:11]`, then EXEC restored.
fn guarded_raw(load: [u32; 2]) -> Vec<u32> {
    let mut body = vec![
        vop1(0x001, 5, 129),
        v_cmp_eq_v0(0),
        s_and_saveexec_vcc32(20),
        s_cmp_eq_u32(0, 128),
        s_cbranch_scc0(2),
    ];
    body.extend(load);
    body.push(s_or_exec32(20));
    body
}

/// `dxc -dumpbin` of `dxil`: the test fails on a missing or failing dxc, not silently.
fn disasm(dxil: &[u8]) -> String {
    use std::sync::atomic::{AtomicU32, Ordering};
    static N: AtomicU32 = AtomicU32::new(0);
    let dxc = std::env::var_os("DXC")
        .or_else(|| {
            std::env::var_os("PATH").and_then(|p| {
                std::env::split_paths(&p)
                    .map(|d| d.join("dxc"))
                    .find(|p| p.is_file())
                    .map(Into::into)
            })
        })
        .expect("dxc is needed by this test: set DXC or install dxc");
    let path = std::env::temp_dir().join(format!(
        "larp-idle-buffer-{}-{}.dxil",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, dxil).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    let out = std::process::Command::new(&dxc)
        .arg("-dumpbin")
        .arg(&path)
        .output()
        .unwrap_or_else(|e| panic!("run {}: {e}", dxc.to_string_lossy()));
    let _ = std::fs::remove_file(&path);
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    assert!(
        out.status.success(),
        "{} -dumpbin failed:\n{text}",
        dxc.to_string_lossy()
    );
    assert!(!text.is_empty(), "{} -dumpbin wrote nothing", dxc.to_string_lossy());
    text
}

/// The final DXIL of `body` with the synthetic program's varying guard, disassembled.
fn final_text(body: &[u32], kind: ResourceType, stride: u32, force_guard: bool) -> String {
    let (_, dxil) = lower_with_count(body, kind, stride, true, force_guard);
    disasm(&dxil)
}

fn final_disasm(body: &[u32], kind: ResourceType, stride: u32) -> String {
    let text = final_text(body, kind, stride, true);
    assert!(text.contains("dx.op.threadIdInGroup"), "the guard is per lane");
    assert!(!selects_zero(&text).is_empty(), "no select(..., 0) in:\n{text}");
    text
}

/// Whether `guard`'s def-use chain reaches the per-lane `threadIdInGroup` (or a branch exec).
fn guard_is_lane(defs: &std::collections::HashMap<&str, &str>, guard: &str, depth: u32) -> bool {
    if depth > 8 {
        return false;
    }
    if guard.starts_with("%true") || guard.starts_with("%false") {
        return false;
    }
    defs.get(guard).is_some_and(|d| {
        d.contains("threadIdInGroup") || tokens(d).any(|t| guard_is_lane(defs, t, depth + 1))
    })
}

fn guarded_loads(body: &[u32], kind: ResourceType, stride: u32, op: &str, count: usize) {
    let text = final_disasm(body, kind, stride);
    let defs = defs(&text);
    let sels: Vec<_> = selects_zero(&text)
        .into_iter()
        .filter(|s| guard_is_lane(&defs, &s.guard, 0))
        .collect();
    assert!(
        sels.len() >= count,
        "expected {count} lane-guarded selects, got {:?}:\n{text}",
        sels.iter().map(|s| &s.result).collect::<Vec<_>>()
    );
    let parsed: Vec<(String, String)> = text
        .lines()
        .filter_map(|l| load_index(l, op))
        .filter_map(|idx| immediate_select(&defs, idx))
        .collect();
    for s in sels.iter().take(count) {
        assert_ne!(s.active, "0", "the active lane keeps its address");
        assert!(
            parsed.iter().any(|(guard, active)| guard == &s.guard && active == &s.active),
            "no {op} immediate index is select({}, {}, 0) in:\n{text}",
            s.guard,
            s.active
        );
    }
}

#[test]
#[ignore = "needs DXC"]
fn final_raw_load_uses_the_guarded_offset() {
    let mut raw = mubuf(0x0C, 0, 5, 8, false, 0);
    raw[0] |= 1 << 12;
    guarded_loads(&guarded_raw(raw), ResourceType::Srv, 0, "dx.op.rawBufferLoad.f32", 1);
}

#[test]
#[ignore = "needs DXC"]
fn final_narrow_b8_load_uses_the_guarded_offset() {
    let mut byte = mubuf(0x08, 0, 5, 8, false, 0);
    byte[0] |= 1 << 12;
    guarded_loads(&guarded_raw(byte), ResourceType::Srv, 0, "dx.op.rawBufferLoad.f32", 1);
}

#[test]
#[ignore = "needs DXC"]
fn final_narrow_b16_loads_use_the_guarded_offsets() {
    let mut word = mubuf(0x0A, 0, 5, 8, false, 0);
    word[0] |= 1 << 12;
    guarded_loads(&guarded_raw(word), ResourceType::Srv, 0, "dx.op.rawBufferLoad.f32", 2);
}

#[test]
#[ignore = "needs DXC"]
fn final_format_load_uses_the_guarded_offset() {
    guarded_loads(&guarded_raw(mtbuf(0, 0, 8, 1)), ResourceType::Srv, 0, "dx.op.rawBufferLoad.f32", 1);
}

#[test]
#[ignore = "needs DXC"]
fn final_typed_load_uses_the_guarded_index() {
    guarded_loads(&guarded_raw(mubuf(0x03, 0, 5, 8, true, 0)), ResourceType::Srv, 0, "dx.op.bufferLoad.f32", 1);
}

fn const_int(f: &Finished, v: V) -> Option<i64> {
    match v {
        V::Const(i) => f.ints.get(i as usize).copied().flatten(),
        _ => None,
    }
}

fn finished(body: &[u32], kind: ResourceType, stride: u32, idle: bool, force_guard: bool) -> Finished {
    let _ = lower_with_count(body, kind, stride, idle, force_guard);
    take_finished().expect("Shader::finish recorded its module")
}


fn fkey(f: &Finished, v: V, depth: u32) -> Result<String, String> {
    if depth > 64 {
        return Err(format!("expression deeper than 64 at {v:?}"));
    }
    let kid = |v: V| fkey(f, v, depth + 1);
    match v {
        V::Const(i) => Ok(format!("c{:?}", f.ints.get(i as usize).copied().flatten())),
        V::Inst(i) => {
            if !f.live.get(i as usize).copied().unwrap_or(false) {
                return Err(format!("dead instruction at {v:?}"));
            }
            match f.ops.get(i as usize).map(|(op, _)| op) {
                Some(Op::Select(c, a, b)) => Ok(format!("select({},{},{})", kid(*c)?, kid(*a)?, kid(*b)?)),
                Some(Op::Bin(bin, a, b)) => Ok(format!("{bin:?}({},{})", kid(*a)?, kid(*b)?)),
                Some(Op::Cast(c, a)) => Ok(format!("{c:?}({})", kid(*a)?)),
                Some(Op::Cmp(p, a, b)) => Ok(format!("cmp{p}({},{})", kid(*a)?, kid(*b)?)),
                Some(Op::Extract(a, k)) => Ok(format!("extract({},{k})", kid(*a)?)),
                Some(Op::Call(fid, args)) => {
                    let name = f.funcs.get(*fid as usize).ok_or_else(|| format!("stale function {fid} at {v:?}"))?;
                    Ok(format!(
                        "call{name}({})",
                        args.iter().map(|&a| kid(a)).collect::<Result<Vec<_>, _>>()?.join(",")
                    ))
                }
                Some(Op::Phi(args)) => Ok(format!(
                    "phi({})",
                    args.iter().map(|&(a, _)| kid(a)).collect::<Result<Vec<_>, _>>()?.join(",")
                )),
                Some(Op::Gep(_, p, args)) => Ok(format!(
                    "gep({})({})",
                    kid(*p)?,
                    args.iter().map(|&a| kid(a)).collect::<Result<Vec<_>, _>>()?.join(",")
                )),
                Some(Op::Load(p)) => Ok(format!("load({})", kid(*p)?)),
                Some(Op::Store(p, a)) => Ok(format!("store({},{})", kid(*p)?, kid(*a)?)),
                Some(Op::AtomicRmw(r, p, a)) => Ok(format!("rmw{r:?}({},{})", kid(*p)?, kid(*a)?)),
                Some(Op::CmpXchg(p, a, b)) => Ok(format!("cx({},{},{})", kid(*p)?, kid(*a)?, kid(*b)?)),
                None => Err(format!("no instruction at {v:?}")),
            }
        }
        _ => Ok(format!("{v:?}")),
    }
}

/// The immediate operand of a load, through the zero-preserving wrappers only: `UMin(v, MAX)`,
/// `v & mask`, and `v >> 2`. An `Add`/`Sub` outside the select is rejected: its zero lane
/// would read the addend, not 0.
fn load_select(f: &Finished, mut v: V) -> Option<(V, V)> {
    for _ in 0..8 {
        let V::Inst(i) = v else { return None };
        assert!(f.live.get(i as usize).copied().unwrap_or(false), "a live load's operand {v:?} is dead");
        match f.ops.get(i as usize).map(|(op, _)| op)? {
            Op::Select(c, a, b) if const_int(f, *b) == Some(0) => return Some((*c, *a)),
            Op::Call(_, args)
                if args.first().is_some_and(|&a| const_int(f, a) == Some(40))
                    && matches!(args.get(2).and_then(|&a| const_int(f, a)), Some(0x7fff_ffc0 | 0x07ff_ffff)) =>
            {
                v = *args.get(1)?;
            }
            Op::Bin(Bin::And, a, b) if const_int(f, *b).is_some() => v = *a,
            Op::Bin(Bin::LShr, a, b) if const_int(f, *b) == Some(2) => v = *a,
            _ => return None,
        }
    }
    None
}

/// The OFF baseline address before `UMin`, masks and shifts.
fn base_operand(f: &Finished, mut v: V) -> V {
    for _ in 0..4 {
        let V::Inst(i) = v else { break };
        assert!(f.live.get(i as usize).copied().unwrap_or(false), "OFF baseline {v:?} is dead");
        let Some((op, _)) = f.ops.get(i as usize) else { break };
        match op {
            Op::Call(_, args)
                if args.first().is_some_and(|&a| const_int(f, a) == Some(40))
                    && matches!(args.get(2).and_then(|&a| const_int(f, a)), Some(0x7fff_ffc0 | 0x07ff_ffff)) =>
            {
                v = *args.get(1).expect("UMin has an argument");
            }
            Op::Bin(Bin::And, a, _) => v = *a,
            Op::Bin(Bin::LShr, a, b) if const_int(f, *b) == Some(2) => v = *a,
            _ => break,
        }
    }
    v
}

fn idle_selects(f: &Finished) -> Vec<(V, V)> {
    f.live_insts
        .iter()
        .filter_map(|&i| match &f.ops.get(i)?.0 {
            Op::Select(_, a, b) if const_int(f, *b) == Some(0) => Some((*a, *b)),
            _ => None,
        })
        .collect()
}

fn ir_case(body: &[u32], kind: ResourceType, stride: u32, opcode: u32, expected: usize) {
    let on = finished(body, kind, stride, true, true);
    let off = finished(body, kind, stride, false, true);
    let on_sel = idle_selects(&on).len();
    let off_sel = idle_selects(&off).len();
    assert!(on_sel >= expected, "ON selects {on_sel}, expected {expected}");
    assert!(on_sel > off_sel, "ON selects {on_sel}, OFF {off_sel}");
    let load = |f: &Finished| -> Vec<V> {
        f.live_insts
            .iter()
            .filter_map(|&i| match &f.ops.get(i)?.0 {
                Op::Call(fid, args)
                    if f.funcs.get(*fid as usize).is_some_and(|name| {
                        name.starts_with(if opcode == 139 { "dx.op.rawBufferLoad" } else if opcode == 68 { "dx.op.bufferLoad" } else { "dx.op.cbufferLoadLegacy" })
                    }) =>
                {
                    args.get(2).copied()
                }
                _ => None,
            })
            .collect()
    };
    let on_loads = load(&on);
    let off_loads = load(&off);
    let mut matched = 0;
    for idx in on_loads {
        let Some((guard, active)) = load_select(&on, idx) else { continue };
        let guard_key = fkey(&on, guard, 0).expect("guard expression");
        assert!(guard_key.contains("threadIdInGroup"), "guard {guard_key} is not the lane mask");
        let key = fkey(&on, active, 0).expect("active expression");
        assert!(
            off_loads.iter().any(|&o| fkey(&off, base_operand(&off, o), 0).expect("OFF baseline") == key),
            "opcode {opcode}: active {key} has no OFF baseline"
        );
        matched += 1;
    }
    assert_eq!(matched, expected, "opcode {opcode}: guarded loads");
}

#[test]
fn ir_raw_select_and_off_baseline() {
    let mut raw = mubuf(0x0C, 0, 5, 8, false, 0);
    raw[0] |= 1 << 12;
    ir_case(&guarded_raw(raw), ResourceType::Srv, 0, 139, 1);
}

#[test]
fn ir_narrow_b8_select_and_off_baseline() {
    let mut byte = mubuf(0x08, 0, 5, 8, false, 0);
    byte[0] |= 1 << 12;
    ir_case(&guarded_raw(byte), ResourceType::Srv, 0, 139, 1);
}

#[test]
fn ir_narrow_b16_selects_and_off_baseline() {
    let mut word = mubuf(0x0A, 0, 5, 8, false, 0);
    word[0] |= 1 << 12;
    ir_case(&guarded_raw(word), ResourceType::Srv, 0, 139, 2);
}

#[test]
fn ir_format_select_and_off_baseline() {
    ir_case(&guarded_raw(mtbuf(0, 0, 8, 1)), ResourceType::Srv, 0, 139, 1);
}

#[test]
fn ir_typed_select_and_off_baseline() {
    ir_case(&guarded_raw(mubuf(0x03, 0, 5, 8, true, 0)), ResourceType::Srv, 0, 68, 1);
}

#[test]
fn ir_cbv_select_and_off_baseline() {
    let cbv = guarded_raw(mubuf(0x0C, 0, 5, 8, false, 0));
    let on = finished(&cbv, ResourceType::Cbv, 16, true, true);
    let off = finished(&cbv, ResourceType::Cbv, 16, false, true);
    let sels = idle_selects(&on);
    assert!(!sels.is_empty(), "CBV selects");
    let mut checked = 0;
    for (active, _) in sels {
        let key = fkey(&on, active, 0).expect("CBV active");
        if key == "cSome(0)" {
            continue;
        }
        assert!(
            off.live_insts
                .iter()
                .any(|&i| fkey(&off, V::Inst(i as u32), 0).expect("OFF value") == key),
            "CBV active {key} has no live OFF baseline"
        );
        checked += 1;
    }
    assert!(checked > 0, "no non-zero live CBV active select");
}

#[test]
fn ir_raw_active_keeps_the_view_shift() {
    let mut raw = mubuf(0x0C, 0, 5, 8, false, 0);
    raw[0] |= 1 << 12;
    let on = finished(&guarded_raw(raw), ResourceType::Srv, 0, true, true);
    let active = on
        .live_insts
        .iter()
        .filter_map(|&i| load_select(&on, V::Inst(i as u32)))
        .map(|(_, active)| active)
        .find(|&v| fkey(&on, v, 0).expect("active").contains("253"))
        .expect("a load active address through the view-shift table");
    let key = fkey(&on, active, 0).expect("active");
    assert!(key.contains("253"), "the shift handle is in the active address: {key}");
    assert!(key.contains("Add("), "the shift add is in the active address: {key}");
}

#[test]
fn ir_store_atomic_and_none_have_no_idle_select() {
    let mut store = mubuf(0x1C, 1, 5, 8, false, 0);
    store[0] |= 1 << 12;
    let on = finished(&guarded_raw(store), ResourceType::Uav, 0, true, false);
    assert!(idle_selects(&on).is_empty(), "store select");
    let mut atomic = mubuf(0x32, 1, 5, 8, false, 0);
    atomic[0] |= 1 << 12;
    let on = finished(&guarded_raw(atomic), ResourceType::Uav, 0, true, false);
    assert!(idle_selects(&on).is_empty(), "atomic select");
    let load = mubuf(0x0C, 0, 5, 8, false, 0);
    let on = finished(&load, ResourceType::Srv, 0, true, false);
    assert!(idle_selects(&on).is_empty(), "unguarded load select");
}

#[test]
#[ignore = "needs DXC"]
fn final_store_atomic_and_none_have_no_lane_select() {
    let mut store = mubuf(0x1C, 1, 5, 8, false, 0);
    store[0] |= 1 << 12;
    let mut atomic = mubuf(0x32, 1, 5, 8, false, 0);
    atomic[0] |= 1 << 12;
    for (name, body, force) in [
        ("store", guarded_raw(store), true),
        ("atomic", guarded_raw(atomic), true),
        ("none", mubuf(0x0C, 0, 5, 8, false, 0).to_vec(), false),
    ] {
        let text = final_text(&body, ResourceType::Uav, 0, force);
        let defs = defs(&text);
        assert!(
            selects_zero(&text).iter().all(|s| !guard_is_lane(&defs, &s.guard, 0)),
            "{name} got an idle select:\n{text}"
        );
    }
}

#[test]
fn idle_buffer_reads_raii_restores_on_nesting_error_and_panic() {
    use super::{idle_buffer_reads_on, with_idle_buffer_reads};
    assert!(!idle_buffer_reads_on());
    with_idle_buffer_reads(true, || {
        assert!(idle_buffer_reads_on());
        with_idle_buffer_reads(false, || assert!(!idle_buffer_reads_on()));
        assert!(idle_buffer_reads_on());
        let r: Result<(), ()> = with_idle_buffer_reads(false, || Err(()));
        assert!(r.is_err());
        assert!(idle_buffer_reads_on());
        let panicked = std::panic::catch_unwind(|| with_idle_buffer_reads(false, || panic!("test")));
        assert!(panicked.is_err());
        assert!(idle_buffer_reads_on());
    });
    assert!(!idle_buffer_reads_on());
}
