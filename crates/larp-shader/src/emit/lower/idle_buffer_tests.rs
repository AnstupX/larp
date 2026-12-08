// Tests for the byte-0 address of buffer loads in lanes outside their guard
// (`with_idle_buffer_reads`, `Lower::idle_zero`): synthetic compute programs, lowered on
// the CPU; how many selects the lowering made is counted per thread.

use super::take_idle_zeros;
use super::with_idle_buffer_reads;
use crate::emit::bitcode::{Bin, Finished, Op, Term, V, take_finished};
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

// ---- `LARP_GUARD_LEFT_LOADS`: a real per-lane branch around left-out reads ----

const fn s_cbranch_execz(skip: u32) -> u32 {
    0xBF80_0000 | 8 << 16 | skip
}

const fn s_and_saveexec_vcc64(sdst: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x24 << 8 | 106
}

const fn s_or_exec64(s: u32) -> u32 {
    0x8000_0000 | 0x11 << 23 | 126 << 16 | s << 8 | 126
}

/// DS `ds_read2_b32 vdst, vaddr` at offsets 0/4.
const fn ds_read2_b32(vdst: u8, vaddr: u8) -> [u32; 2] {
    [0xD8DC_0000, (vdst as u32) << 24 | vaddr as u32]
}

/// DS `ds_read_b32 vdst, vaddr` at offset 0, as `defrag_scan` words it.
const fn ds_read_b32(vdst: u8, vaddr: u8) -> [u32; 2] {
    [0xD8D8_0000, (vdst as u32) << 24 | vaddr as u32]
}

/// SOPP `s_branch` and `s_cbranch_scc1`, relative in dwords.
const fn s_branch(rel: i16) -> u32 {
    0xBF82_0000 | (rel as u16) as u32
}

const fn s_cbranch_scc1(rel: i16) -> u32 {
    0xBF85_0000 | (rel as u16) as u32
}

/// Like [`guarded_exec_skip`], but the descriptor in `s[8:11]` is joined from two
/// tables by a uniform if/else before the load.
fn guarded_desc_phi(load: [u32; 2]) -> Vec<u32> {
    let mut body = vec![
        vop1(0x001, 5, 129),
        v_cmp_eq_v0(0),
        s_and_saveexec_vcc64(20),
        s_cbranch_execz(9),
        s_cmp_eq_u32(0, 1),
        s_cbranch_scc1(3),
    ];
    body.extend_from_slice(&s_load_dwordx4(8, 4));
    body.push(s_branch(2));
    body.extend_from_slice(&s_load_dwordx4(8, 6));
    body.extend_from_slice(&load);
    body.push(s_or_exec64(20));
    body
}

/// A wave64 compute program with a per-lane EXECZ skip and a raw buffer load in the
/// region the skip guards. Lowered from the `without_skips` form, as `emit` does.
fn guarded_exec_skip(load: impl AsRef<[u32]>) -> Vec<u32> {
    guarded_exec_skip_parts(&[], load)
}

/// [`guarded_exec_skip`] with instructions before the skip (outside the left region).
fn guarded_exec_skip_parts(before: &[u32], load: impl AsRef<[u32]>) -> Vec<u32> {
    let load = load.as_ref();
    let mut body = before.to_vec();
    body.extend_from_slice(&[
        vop1(0x001, 5, 129),
        v_cmp_eq_v0(0),
        s_and_saveexec_vcc64(20),
        s_cbranch_execz(load.len() as u32),
    ]);
    body.extend_from_slice(load);
    body.push(s_or_exec64(20));
    body
}

const fn s_add_u32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
}

/// [`guarded_exec_skip`] that writes `load`'s result to `dst`, keeps `42` in `dst` where the
/// guard is false, and stores `dst` (through `v0`) at the end of the program.
fn guarded_old_value(load: impl AsRef<[u32]>, dst: u8) -> Vec<u32> {
    let load = load.as_ref();
    let mut body = vec![
        vop1(0x001, dst.into(), 128 + 42),
        vop1(0x001, 5, 129),
        v_cmp_eq_v0(0),
        s_and_saveexec_vcc64(20),
        s_cbranch_execz(load.len() as u32),
    ];
    body.extend_from_slice(load);
    body.push(s_or_exec64(20));
    body.push(vop1(0x001, 0, 256 + u16::from(dst)));
    body
}

/// A data load found by [`guarded_load`]: the guard's true edge dominates its block, its
/// result joins zero, and a select keeps `old` where the guard is false.
#[derive(Debug, Clone, Copy)]
struct GuardedLoad {
    load: usize,
    load_block: usize,
    then_block: usize,
    guard: V,
    select: usize,
    phi_zero: bool,
}

fn const_int_of(f: &Finished, v: V) -> Option<i64> {
    let V::Const(c) = v else { return None };
    f.ints.get(c as usize).copied().flatten()
}

fn op_values(op: &Op) -> Vec<V> {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Select(_, a, b) => vec![*a, *b],
        Op::Cast(_, a) | Op::Extract(a, _) | Op::Load(a) => vec![*a],
        Op::Call(_, args) => args.clone(),
        Op::Phi(args) => args.iter().map(|&(v, _)| v).collect(),
        Op::Gep(_, base, index) => {
            let mut v = vec![*base];
            v.extend(index);
            v
        }
        Op::Store(p, x) | Op::AtomicRmw(_, p, x) => vec![*p, *x],
        Op::CmpXchg(p, a, b) => vec![*p, *a, *b],
    }
}

/// Every instruction reachable through `value`'s operands.
fn value_cone(f: &Finished, value: V) -> Vec<usize> {
    let mut seen = vec![false; f.ops.len()];
    let mut out = Vec::new();
    let mut work = vec![value];
    while let Some(v) = work.pop() {
        let V::Inst(i) = v else { continue };
        let i = i as usize;
        if i >= seen.len() || seen[i] {
            continue;
        }
        seen[i] = true;
        out.push(i);
        work.extend(op_values(&f.ops[i].0));
    }
    out
}

/// Whether `v` depends on the thread's lane (`threadIdInGroup`/`flattenedThreadIdInGroup`).
fn traces_to_thread_id(f: &Finished, v: V) -> bool {
    fn go(f: &Finished, v: V, seen: &mut [bool], depth: u32) -> bool {
        if depth > 16 {
            return false;
        }
        let V::Inst(i) = v else { return false };
        let i = i as usize;
        if i >= seen.len() || seen[i] {
            return false;
        }
        seen[i] = true;
        match &f.ops[i].0 {
            Op::Call(fid, _) => f.funcs.get(*fid as usize).is_some_and(|n| {
                n.contains("threadIdInGroup") || n.contains("flattenedThreadIdInGroup")
            }),
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                go(f, *a, seen, depth + 1) || go(f, *b, seen, depth + 1)
            }
            Op::Cast(_, a) | Op::Extract(a, _) => go(f, *a, seen, depth + 1),
            Op::Select(c, a, b) => {
                go(f, *c, seen, depth + 1)
                    || go(f, *a, seen, depth + 1)
                    || go(f, *b, seen, depth + 1)
            }
            Op::Phi(args) => args.iter().any(|&(v, _)| go(f, v, seen, depth + 1)),
            _ => false,
        }
    }
    go(f, v, &mut vec![false; f.ops.len()], 0)
}

fn block_reaches(f: &Finished, from: usize, to: usize) -> bool {
    let mut seen = vec![false; f.blocks.len()];
    let mut work = vec![from];
    while let Some(b) = work.pop() {
        if b == to {
            return true;
        }
        if seen[b] {
            continue;
        }
        seen[b] = true;
        match f.blocks[b].term {
            Some(Term::Br(x)) => work.push(x),
            Some(Term::CondBr(_, x, y)) => {
                work.push(x);
                work.push(y);
            }
            _ => {}
        }
    }
    false
}

/// `dom[b]`: the blocks that dominate `b` (entry `0`).
fn dominators(f: &Finished) -> Vec<Vec<bool>> {
    let n = f.blocks.len();
    let mut preds = vec![Vec::new(); n];
    for (b, block) in f.blocks.iter().enumerate() {
        match block.term {
            Some(Term::Br(t)) => preds[t].push(b),
            Some(Term::CondBr(_, t, e)) => {
                preds[t].push(b);
                preds[e].push(b);
            }
            _ => {}
        }
    }
    let mut dom = vec![vec![true; n]; n];
    dom[0] = vec![false; n];
    dom[0][0] = true;
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            if preds[b].is_empty() {
                continue;
            }
            let mut new = vec![true; n];
            for &p in &preds[b] {
                for k in 0..n {
                    new[k] &= dom[p][k];
                }
            }
            new[b] = true;
            if new != dom[b] {
                dom[b] = new;
                changed = true;
            }
        }
    }
    dom
}

fn is_lds_ptr(f: &Finished, v: V, seen: &mut [bool]) -> bool {
    match v {
        V::Global(g) => f.globals.get(g as usize).is_some_and(|(_, space)| *space == 3),
        V::Inst(i) => {
            let i = i as usize;
            if i >= seen.len() || seen[i] {
                return false;
            }
            seen[i] = true;
            match &f.ops[i].0 {
                Op::Gep(_, base, _) => is_lds_ptr(f, *base, seen),
                Op::Phi(args) => args.iter().any(|&(v, _)| is_lds_ptr(f, v, seen)),
                Op::Select(_, a, b) => is_lds_ptr(f, *a, seen) || is_lds_ptr(f, *b, seen),
                _ => false,
            }
        }
        _ => false,
    }
}

fn is_data_load(f: &Finished, i: usize) -> bool {
    match &f.ops[i].0 {
        Op::Call(fid, _) => f.funcs.get(*fid as usize).is_some_and(|n| {
            n.starts_with("dx.op.rawBufferLoad") || n.starts_with("dx.op.bufferLoad")
        }),
        Op::Load(p) => is_lds_ptr(f, *p, &mut vec![false; f.ops.len()]),
        _ => false,
    }
}

/// The data loads `v` is made of (through extracts, casts and joins), not every load its
/// guard or address might share.
fn loads_of(f: &Finished, v: V, seen: &mut [bool], out: &mut Vec<usize>) {
    let V::Inst(i) = v else { return };
    let i = i as usize;
    if i >= seen.len() || seen[i] {
        return;
    }
    seen[i] = true;
    if is_data_load(f, i) {
        out.push(i);
        return;
    }
    match &f.ops[i].0 {
        Op::Extract(a, _) | Op::Cast(_, a) => loads_of(f, *a, seen, out),
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Select(_, a, b) => {
            loads_of(f, *a, seen, out);
            loads_of(f, *b, seen, out);
        }
        Op::Phi(args) => {
            for &(v, _) in args {
                loads_of(f, v, seen, out);
            }
        }
        _ => {}
    }
}

/// The load `value` carries under `if (guard) { load } else { 0 }`, with `old` kept where the
/// guard is false: the select's false value is the constant `old`, the guard traces to the
/// thread id, and the `CondBr` on that guard has a true edge that dominates the load's block.
fn guarded_load(f: &Finished, value: V, old: i64) -> Result<GuardedLoad, String> {
    let dom = dominators(f);
    let cone = value_cone(f, value);
    for &select in &cone {
        let Op::Select(guard, yes, no) = &f.ops[select].0 else { continue };
        if const_int_of(f, *no) != Some(old) || !traces_to_thread_id(f, *guard) {
            continue;
        }
        let yes_cone = value_cone(f, *yes);
        let phi_zero = yes_cone.iter().any(|&i| match &f.ops[i].0 {
            Op::Phi(args) => args.iter().any(|&(v, _)| const_int_of(f, v) == Some(0)),
            _ => false,
        });
        if !phi_zero {
            continue;
        }
        let mut loads = Vec::new();
        let mut seen = vec![false; f.ops.len()];
        for &i in &yes_cone {
            if let Op::Phi(args) = &f.ops[i].0 {
                for &(v, _) in args {
                    if const_int_of(f, v) != Some(0) {
                        loads_of(f, v, &mut seen, &mut loads);
                    }
                }
            }
        }
        if loads.is_empty() {
            loads_of(f, *yes, &mut seen, &mut loads);
        }
        for &load in &loads {
            let Some(load_block) = f.block_of[load] else { continue };
            for block in &f.blocks {
                let Some(Term::CondBr(cond, then, otherwise)) = block.term else { continue };
                if cond != *guard
                    || load_block == 0
                    || !dom[load_block][then]
                    || block_reaches(f, otherwise, load_block)
                {
                    continue;
                }
                return Ok(GuardedLoad {
                    load,
                    load_block,
                    then_block: then,
                    guard: *guard,
                    select,
                    phi_zero,
                });
            }
        }
    }
    Err("no select/phi/load dominated by its thread-id guard".into())
}

/// The last store's data value and the [`guarded_load`] it carries, with `old` kept.
fn guarded_store(f: &Finished, old: i64) -> Result<(V, GuardedLoad), String> {
    for &i in &f.live_insts {
        let Op::Call(fid, args) = &f.ops[i].0 else { continue };
        let Some(name) = f.funcs.get(*fid as usize) else { continue };
        if !(name.starts_with("dx.op.rawBufferStore") || name.starts_with("dx.op.bufferStore")) {
            continue;
        }
        for &arg in args {
            if let Ok(found) = guarded_load(f, arg, old) {
                return Ok((arg, found));
            }
        }
    }
    Err("no guarded store".into())
}

/// [`lower_cs`] for a console wave64 program on a 32-lane host, from the `without_skips`
/// form, with `LARP_GUARD_LEFT_LOADS` on or off.
fn lower_wave64_left(body: &[u32], kind: ResourceType, on: bool) -> Result<super::Lowered, String> {
    let mut words = vec![s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend_from_slice(&s_load_dwordx4(12, 6));
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 12, 0));
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 },
        ],
        used: vec![
            UsedResource { kind, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 6, slot: 2 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: (8 << 1) | (1 << 15), threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).map_err(|e| e.to_string())?;
    let q = crate::ir::with_gone(true, || crate::ir::without_skips(&p, false))
        .ok_or("no without_skips form")?;
    let mut st = structure::structure(&q).map_err(|e| e.to_string())?;
    assert!(!st.left.is_empty(), "the form has a branch left out");
    let res = resource::track(&q, &native.layout, native.stage, Some(&st)).map_err(|e| e.to_string())?;
    let stage_io = io::raise(&q, &native).map_err(|e| e.to_string())?;
    let was = super::TEST_HOST_WAVE32.replace(Some(true));
    let r = crate::emit::with_guard_left_loads(on, || {
        super::lower(&super::Parts {
            native: &native,
            p: &q,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
    });
    super::TEST_HOST_WAVE32.set(was);
    r.map_err(|e| e.to_string())
}

#[test]
fn guard_left_loads_wraps_a_left_out_buffer_read_in_a_branch() {
    let mut raw = mubuf(0x0C, 6, 5, 8, false, 0);
    raw[0] |= 1 << 12;
    let lowered =
        lower_wave64_left(&guarded_old_value(&raw, 6), ResourceType::Srv, true).expect("lower");
    assert!(lowered.guard_left_loads.protected >= 1, "{:?}", lowered.guard_left_loads);
    let f = take_finished().expect("Shader::finish recorded its module");
    let (_, found) = guarded_store(&f, 42).expect("a store carries the guarded load");
    assert!(
        matches!(&f.ops[found.load].0, Op::Call(fid, _)
            if f.funcs.get(*fid as usize).is_some_and(|n| n.starts_with("dx.op.rawBufferLoad"))),
        "the guarded load is the raw buffer load, not a descriptor lookup"
    );
    assert!(found.phi_zero, "the join has a zero phi");
    assert_ne!(found.load_block, 0, "the load is not in the entry block");
    assert!(block_reaches(&f, found.then_block, found.load_block), "the true edge leads to the load");
    let Op::Select(guard, _, no) = &f.ops[found.select].0 else { panic!("a select") };
    assert!(traces_to_thread_id(&f, *guard), "the guard is the lane's");
    assert_eq!(found.guard, *guard);
    assert_eq!(const_int_of(&f, *no), Some(42), "an inactive lane keeps its old VGPR");

    // A load moved before the branch (the entry block) must be rejected by the checker.
    let mut moved = f.clone();
    moved.blocks[found.load_block].body.retain(|&i| i != found.load);
    moved.blocks[0].body.push(found.load);
    moved.block_of[found.load] = Some(0);
    assert!(guarded_store(&moved, 42).is_err(), "a load before its guard passes");

    // A select whose predicate is not the guarded branch's lane test must be rejected too.
    let zero = f.ints.iter().position(|v| *v == Some(0)).expect("a zero constant") as u32;
    let mut unrelated = f.clone();
    let (yes, no) = match &unrelated.ops[found.select].0 {
        Op::Select(_, a, b) => (*a, *b),
        _ => unreachable!(),
    };
    unrelated.ops[found.select].0 = Op::Select(V::Const(zero), yes, no);
    assert!(guarded_store(&unrelated, 42).is_err(), "an unrelated predicate passes");
}

#[test]
fn guard_left_loads_off_keeps_the_old_read() {
    let mut raw = mubuf(0x0C, 0, 5, 8, false, 0);
    raw[0] |= 1 << 12;
    let off = lower_wave64_left(&guarded_exec_skip(&raw), ResourceType::Srv, false).expect("lower");
    let on = lower_wave64_left(&guarded_exec_skip(&raw), ResourceType::Srv, true).expect("lower");
    assert_eq!(off.guard_left_loads.protected, 0);
    assert!(on.guard_left_loads.protected >= 1);
    assert_ne!(on.dxil, off.dxil, "the mode changes the emitted DXIL");
}

/// Asserts the mode puts `body`'s buffer read behind a branch and changes the DXIL.
fn assert_guard_left_buffer(body: &[u32], kind: ResourceType) {
    let on = lower_wave64_left(body, kind, true).expect("lower");
    assert!(on.guard_left_loads.protected >= 1, "{:?}", on.guard_left_loads);
    let off = lower_wave64_left(body, kind, false).expect("lower");
    assert_eq!(off.guard_left_loads.protected, 0);
    assert_ne!(on.dxil, off.dxil);
}

#[test]
fn guard_left_loads_wraps_narrow_b8_and_b16_reads() {
    let mut b8 = mubuf(0x08, 0, 5, 8, false, 0);
    b8[0] |= 1 << 12;
    assert_guard_left_buffer(&guarded_exec_skip(&b8), ResourceType::Srv);
    let mut b16 = mubuf(0x0A, 0, 5, 8, false, 0);
    b16[0] |= 1 << 12;
    assert_guard_left_buffer(&guarded_exec_skip(&b16), ResourceType::Srv);
}

#[test]
fn guard_left_loads_wraps_format_and_typed_reads() {
    assert_guard_left_buffer(&guarded_exec_skip(mtbuf(0, 0, 8, 1)), ResourceType::Srv);
    assert_guard_left_buffer(
        &guarded_exec_skip(mubuf(0x03, 0, 5, 8, true, 0)),
        ResourceType::Srv,
    );
}

#[test]
fn guard_left_loads_wraps_a_vector_cbv_read() {
    let mut raw = mubuf(0x0C, 0, 5, 8, false, 0);
    raw[0] |= 1 << 12;
    assert_guard_left_buffer(&guarded_exec_skip(&raw), ResourceType::Cbv);
}

#[test]
fn guard_left_loads_leaves_atomics_and_swizzles_alone() {
    let atomic = mubuf(0x32, 0, 5, 8, false, 0);
    let a = lower_wave64_left(&guarded_exec_skip(&atomic), ResourceType::Uav, true).expect("lower");
    assert_eq!(a.guard_left_loads.protected, 0, "{:?}", a.guard_left_loads);
    let swizzle = [0xD8D4_0000, 1];
    let s = lower_wave64_left(&guarded_exec_skip(&swizzle), ResourceType::Srv, true).expect("lower");
    assert_eq!(s.guard_left_loads.protected, 0, "{:?}", s.guard_left_loads);
}

#[test]
fn guard_left_loads_leaves_stores_alone() {
    let mut store = mubuf(0x1C, 1, 5, 8, false, 0);
    store[0] |= 1 << 12;
    let s = lower_wave64_left(&guarded_exec_skip(&store), ResourceType::Uav, true).expect("lower");
    assert_eq!(s.guard_left_loads.protected, 0, "{:?}", s.guard_left_loads);
}

#[test]
fn guard_left_loads_wraps_a_left_out_lds_read() {
    let off = lower_wave64_left(&guarded_old_value(ds_read_b32(6, 1), 6), ResourceType::Srv, false)
        .expect("lower");
    assert_eq!(off.guard_left_loads.protected, 0);
    let lowered = lower_wave64_left(&guarded_old_value(ds_read_b32(6, 1), 6), ResourceType::Srv, true)
        .expect("lower");
    assert!(lowered.guard_left_loads.protected >= 1, "{:?}", lowered.guard_left_loads);
    assert_ne!(lowered.dxil, off.dxil, "the mode changes the emitted DXIL");

    let f = take_finished().expect("Shader::finish recorded its module");
    let (_, found) = guarded_store(&f, 42).expect("a store carries the guarded LDS read");
    let Op::Load(ptr) = &f.ops[found.load].0 else { panic!("an LDS load") };
    assert!(is_lds_ptr(&f, *ptr, &mut vec![false; f.ops.len()]), "the load is from group memory");
    assert!(found.phi_zero, "the join has a zero phi");
    let Op::Select(guard, _, no) = &f.ops[found.select].0 else { panic!("a select") };
    assert!(traces_to_thread_id(&f, *guard));
    assert_eq!(const_int_of(&f, *no), Some(42), "an inactive lane keeps its old VGPR");
}

#[test]
fn guard_left_loads_wraps_a_left_out_lds_read2() {
    let lowered =
        lower_wave64_left(&guarded_old_value(ds_read2_b32(6, 1), 6), ResourceType::Srv, true)
            .expect("lower");
    assert!(lowered.guard_left_loads.protected >= 1, "{:?}", lowered.guard_left_loads);
    let f = take_finished().expect("Shader::finish recorded its module");
    let (_, found) = guarded_store(&f, 42).expect("a store carries the guarded LDS pair");
    let Op::Load(ptr) = &f.ops[found.load].0 else { panic!("an LDS load") };
    assert!(is_lds_ptr(&f, *ptr, &mut vec![false; f.ops.len()]));
    assert!(found.phi_zero);
    let Op::Select(guard, _, no) = &f.ops[found.select].0 else { panic!("a select") };
    assert!(traces_to_thread_id(&f, *guard));
    assert_eq!(const_int_of(&f, *no), Some(42));
}

#[test]
#[ignore = "needs DXC"]
fn final_guard_left_buffer_keeps_the_old_vgpr() {
    let mut raw = mubuf(0x0C, 6, 5, 8, false, 0);
    raw[0] |= 1 << 12;
    let lowered = lower_wave64_left(&guarded_old_value(&raw, 6), ResourceType::Srv, true).expect("lower");
    let text = disasm(&lowered.dxil);
    assert!(text.contains("threadIdInGroup"), "the guard is per lane:\n{text}");
    assert!(text.contains(", i32 42"), "the inactive lane keeps 42:\n{text}");
    assert!(text.contains("rawBufferStore") || text.contains("bufferStore"), "the store:\n{text}");
    assert!(text.contains("br i1"), "the load's branch:\n{text}");
}

#[test]
#[ignore = "needs DXC"]
fn final_guard_left_lds_keeps_the_old_vgpr() {
    for body in [guarded_old_value(ds_read_b32(6, 1), 6), guarded_old_value(ds_read2_b32(6, 1), 6)] {
        let lowered = lower_wave64_left(&body, ResourceType::Srv, true).expect("lower");
        let text = disasm(&lowered.dxil);
        assert!(text.contains("addrspace(3)"), "group memory:\n{text}");
        assert!(text.contains(", i32 42"), "the inactive lane keeps 42:\n{text}");
        assert!(text.contains("br i1"), "the load's branch:\n{text}");
    }
}

#[test]
fn guard_left_loads_leaves_a_descriptor_phi_unprotected() {
    let mut raw = mubuf(0x0C, 0, 5, 8, false, 0);
    raw[0] |= 1 << 12;
    let lowered = lower_wave64_left(&guarded_desc_phi(raw), ResourceType::Srv, true).expect("lower");
    assert_eq!(lowered.guard_left_loads.protected, 0, "{:?}", lowered.guard_left_loads);
    assert_eq!(lowered.guard_left_loads.descriptor_phi, 1, "{:?}", lowered.guard_left_loads);
}

#[test]
fn guard_left_loads_leaves_uncovered_loads_alone() {
    let mut outside = mubuf(0x0C, 6, 5, 8, false, 0);
    outside[0] |= 1 << 12;
    let mut inside = mubuf(0x0C, 0, 5, 8, false, 0);
    inside[0] |= 1 << 12;
    let lowered = lower_wave64_left(
        &guarded_exec_skip_parts(&outside, &inside),
        ResourceType::Srv,
        true,
    )
    .expect("lower");
    assert!(lowered.guard_left_loads.guard_none >= 1, "{:?}", lowered.guard_left_loads);
    assert!(lowered.guard_left_loads.protected >= 1, "{:?}", lowered.guard_left_loads);
}

#[test]
fn guard_left_loads_protects_a_read_in_a_loop() {
    let mut raw = mubuf(0x0C, 6, 5, 8, false, 0);
    raw[0] |= 1 << 12;
    let mut body = vec![s_mov_b32(5, 0)];
    let start = body.len();
    body.extend(guarded_old_value(&raw, 6));
    body.push(s_add_u32(5, 5, 129));
    body.push(s_cmp_eq_u32(5, 130));
    let rel = -((body.len() - start + 1) as i16);
    body.push(s_cbranch_scc0(rel));
    let lowered = lower_wave64_left(&body, ResourceType::Srv, true).expect("lower");
    assert!(lowered.guard_left_loads.protected >= 1, "{:?}", lowered.guard_left_loads);
}

#[test]
fn guard_left_loads_protects_repeated_reads_of_one_handle() {
    let mut first = mubuf(0x0C, 6, 5, 8, false, 0);
    first[0] |= 1 << 12;
    let mut second = mubuf(0x0C, 6, 5, 8, false, 4);
    second[0] |= 1 << 12;
    let mut load = Vec::new();
    load.extend_from_slice(&first);
    load.extend_from_slice(&second);
    let lowered = lower_wave64_left(&guarded_old_value(&load, 6), ResourceType::Srv, true)
        .expect("lower");
    assert!(lowered.guard_left_loads.protected >= 2, "{:?}", lowered.guard_left_loads);
}
