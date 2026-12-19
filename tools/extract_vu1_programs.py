#!/usr/bin/env python3
"""Extract all 22 God Hand VU1 microprograms from SLUS_215.03.

Parses the 39 contiguous VIF_MPG chunks at file offsets 0x2fd9f4..0x30b3d0 in
SLUS_215.03, assembles the 22 standalone 16,384-byte VU1 microcode images
(20 low-slot programs at 0x0000 + 2 high-slot programs at 0x2000; 55,080 bytes
total), verifies zero escape branches and zero prefix collisions per bank,
verifies all 9 Stage 1-3 overlapped image hashes from Vu1NeonOverrides.cpp,
and emits standalone .bin images plus optional vu1_programs.cpp registration.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ELF = (
    Path(__file__).resolve().parents[1]
    / "upstream"
    / "godhand-recomp"
    / "build"
    / "SLUS_215.03"
)

MPG_REGION_START = 0x2FD9F4
MPG_REGION_END = 0x30B3D0
VU1_CODE_SIZE = 16384
VU1_HIGH_BANK_START = 0x2000

FNV_OFFSET_BASIS = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = 0xFFFFFFFFFFFFFFFF

# All 9 Stage 1-3 overlapped VU1 image hashes observed in God Hand (Vu1NeonOverrides.cpp).
KNOWN_STAGE1_3_HASHES = {
    0x2CFD7F04D22A4C7F,
    0x390AE9C7C1A68D47,
    0x4DFEF01657B65F6A,
    0x4F59FB0134013B11,
    0x5DCE334B68799D95,
    0x91BDADA47852CA4D,
    0x9C4949B07AC11841,
    0xA44F3EB0C047F82C,
    0xCD8F1FC2068BD71D,
}


@dataclass
class Vu1Program:
    index: int
    bank: int
    start_pc: int
    file_offset: int
    code: bytes
    image: bytes
    active_hash: int
    image_hash: int
    escape_branches: list[tuple[int, int]]
    dynamic_branches: int


def fnv1a64(data: bytes, basis: int = FNV_OFFSET_BASIS) -> int:
    h = basis
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & MASK64
    return h


def build_zero_pow_table(max_len: int = VU1_CODE_SIZE) -> list[int]:
    table = [1] * (max_len + 1)
    for i in range(1, max_len + 1):
        table[i] = (table[i - 1] * FNV_PRIME) & MASK64
    return table


def analyze_branches(start_pc: int, code: bytes) -> tuple[list[tuple[int, int]], int]:
    """Return (escape_branches, dynamic_branch_count) for a VU1 program."""
    escapes: list[tuple[int, int]] = []
    dyn_count = 0
    end_pc = start_pc + len(code)
    for off in range(0, len(code), 8):
        lower, upper = struct.unpack_from("<II", code, off)
        pc = start_pc + off
        if (upper & 0x80000000) != 0:  # I-bit: lower word is float immediate
            continue
        op_hi = (lower >> 25) & 0x7F
        if op_hi in (0x20, 0x21, 0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x2F):
            imm11 = lower & 0x7FF
            if imm11 & 0x400:
                imm11 -= 0x800
            target = (pc + 8 + imm11 * 8) & 0x3FFF
            if not (start_pc <= target < end_pc):
                escapes.append((pc, target))
        elif op_hi in (0x24, 0x25):  # JR / JALR
            dyn_count += 1
    return escapes, dyn_count


def extract_programs(elf_bytes: bytes) -> tuple[list[Vu1Program], int]:
    """Parse the 39 VIF_MPG chunks in SLUS_215.03 into 22 standalone VU1 images."""
    if len(elf_bytes) < MPG_REGION_END:
        raise ValueError(
            f"ELF too small ({len(elf_bytes)} bytes < 0x{MPG_REGION_END:x})"
        )

    pos = MPG_REGION_START
    chunk_count = 0
    raw_programs: list[tuple[int, int, bytearray]] = []
    cur_start = -1
    cur_file_off = -1
    cur_code: bytearray | None = None

    while pos < MPG_REGION_END:
        word = struct.unpack_from("<I", elf_bytes, pos)[0]
        cmd = (word >> 24) & 0x7F
        num = (word >> 16) & 0xFF
        imm = word & 0xFFFF
        if cmd == 0x4A:  # VIF_MPG
            qwords = 256 if num == 0 else num
            nbytes = qwords * 8
            vu_addr = imm * 8
            payload = elf_bytes[pos + 4 : pos + 4 + nbytes]
            if len(payload) != nbytes:
                raise ValueError(f"Truncated VIF_MPG chunk at 0x{pos:x}")
            chunk_count += 1
            if cur_code is None or vu_addr != cur_start + len(cur_code):
                if cur_code is not None:
                    raw_programs.append((cur_start, cur_file_off, cur_code))
                cur_start = vu_addr
                cur_file_off = pos
                cur_code = bytearray(payload)
            else:
                cur_code.extend(payload)
            pos += 4 + nbytes
        else:
            pos += 4

    if cur_code is not None:
        raw_programs.append((cur_start, cur_file_off, cur_code))

    if pos != MPG_REGION_END:
        raise ValueError(
            f"VIF_MPG scan ended at 0x{pos:x}, expected 0x{MPG_REGION_END:x}"
        )

    programs: list[Vu1Program] = []
    for idx, (start_pc, file_off, code_ba) in enumerate(raw_programs):
        code = bytes(code_ba)
        if start_pc not in (0x0000, VU1_HIGH_BANK_START):
            raise ValueError(
                f"Program {idx} starts at unexpected VU1 PC 0x{start_pc:04x}"
            )
        if start_pc + len(code) > VU1_CODE_SIZE:
            raise ValueError(
                f"Program {idx} overflows 16 KiB VU1 code memory "
                f"(0x{start_pc:04x} + 0x{len(code):x})"
            )
        bank = 0 if start_pc < VU1_HIGH_BANK_START else 1
        img = bytearray(VU1_CODE_SIZE)
        img[start_pc : start_pc + len(code)] = code
        img_bytes = bytes(img)
        escapes, dyn = analyze_branches(start_pc, code)
        programs.append(
            Vu1Program(
                index=idx,
                bank=bank,
                start_pc=start_pc,
                file_offset=file_off,
                code=code,
                image=img_bytes,
                active_hash=fnv1a64(code),
                image_hash=fnv1a64(img_bytes),
                escape_branches=escapes,
                dynamic_branches=dyn,
            )
        )

    return programs, chunk_count


def verify_programs(programs: list[Vu1Program], chunk_count: int) -> dict[int, str]:
    """Verify counts, zero escapes, zero prefix collisions, and all 9 Stage 1-3 hashes."""
    if chunk_count != 39:
        raise RuntimeError(f"Expected 39 VIF_MPG chunks, found {chunk_count}")
    if len(programs) != 22:
        raise RuntimeError(f"Expected 22 standalone programs, found {len(programs)}")

    total_bytes = sum(len(p.code) for p in programs)
    if total_bytes != 55080:
        raise RuntimeError(f"Expected 55080 total microcode bytes, got {total_bytes}")

    low_progs = [p for p in programs if p.bank == 0]
    hi_progs = [p for p in programs if p.bank == 1]
    if len(low_progs) != 20 or len(hi_progs) != 2:
        raise RuntimeError(
            f"Expected 20 low-slot + 2 high-slot programs, "
            f"got {len(low_progs)} + {len(hi_progs)}"
        )

    for p in programs:
        if p.escape_branches:
            raise RuntimeError(
                f"Program P{p.index:02d} has escape branches: {p.escape_branches}"
            )

    if len({p.image_hash for p in programs}) != len(programs):
        raise RuntimeError("Duplicate standalone image FNV-1a-64 hash detected")
    if len({p.active_hash for p in programs}) != len(programs):
        raise RuntimeError("Duplicate active-code FNV-1a-64 hash detected")

    for bank, bank_progs in ((0, low_progs), (1, hi_progs)):
        for a in bank_progs:
            for b in bank_progs:
                if a.index == b.index:
                    continue
                if len(a.code) <= len(b.code) and b.code[: len(a.code)] == a.code:
                    raise RuntimeError(
                        f"Bank {bank} prefix collision: P{a.index:02d} is a prefix of P{b.index:02d}"
                    )

    # Verify all 9 known Stage 1-3 overlapped VU1 hashes using zero-tail FNV-1a-64.
    zero_pow = build_zero_pow_table(VU1_CODE_SIZE)
    hi_variants: list[tuple[int | None, bytes]] = [(None, b"")] + [
        (p.index, p.code) for p in hi_progs
    ]
    low_sorted = sorted(low_progs, key=lambda p: -len(p.code))
    matched: dict[int, str] = {}

    def check_low(low_buf: bytes, desc: str) -> None:
        h_low = fnv1a64(low_buf)
        h_2000 = (h_low * zero_pow[VU1_HIGH_BANK_START - len(low_buf)]) & MASK64
        for hi_idx, hi_code in hi_variants:
            if hi_code:
                h = (
                    fnv1a64(hi_code, h_2000)
                    * zero_pow[VU1_HIGH_BANK_START - len(hi_code)]
                ) & MASK64
            else:
                h = (h_2000 * zero_pow[VU1_HIGH_BANK_START]) & MASK64
            if h in KNOWN_STAGE1_3_HASHES and h not in matched:
                hi_label = f"+hi:P{hi_idx:02d}" if hi_idx is not None else "+hi:none"
                matched[h] = f"{desc} {hi_label}"

    # Depth 1..4 strictly shrinking low-slot overlay chains (matches VIF_MPG overwrite semantics)
    for p1 in low_sorted:
        check_low(p1.code, f"P{p1.index:02d}")
    for p1 in low_sorted:
        for p2 in low_sorted:
            if len(p2.code) < len(p1.code):
                b2 = p2.code + p1.code[len(p2.code) :]
                check_low(b2, f"P{p1.index:02d}->P{p2.index:02d}")
    for p1 in low_sorted:
        if len(matched) == len(KNOWN_STAGE1_3_HASHES):
            break
        for p2 in low_sorted:
            if len(p2.code) >= len(p1.code):
                continue
            b2 = p2.code + p1.code[len(p2.code) :]
            for p3 in low_sorted:
                if len(p3.code) >= len(p2.code):
                    continue
                b3 = p3.code + b2[len(p3.code) :]
                check_low(b3, f"P{p1.index:02d}->P{p2.index:02d}->P{p3.index:02d}")
    if len(matched) < len(KNOWN_STAGE1_3_HASHES):
        for p1 in low_sorted:
            if len(matched) == len(KNOWN_STAGE1_3_HASHES):
                break
            if len(p1.code) < 4000:
                continue
            for p2 in low_sorted:
                if len(p2.code) >= len(p1.code):
                    continue
                b2 = p2.code + p1.code[len(p2.code) :]
                for p3 in low_sorted:
                    if len(p3.code) >= len(p2.code):
                        continue
                    b3 = p3.code + b2[len(p3.code) :]
                    for p4 in low_sorted:
                        if len(p4.code) >= len(p3.code):
                            continue
                        b4 = p4.code + b3[len(p4.code) :]
                        check_low(
                            b4,
                            f"P{p1.index:02d}->P{p2.index:02d}->P{p3.index:02d}->P{p4.index:02d}",
                        )

    missing = KNOWN_STAGE1_3_HASHES - set(matched.keys())
    if missing:
        missing_str = ", ".join(f"{h:016x}" for h in sorted(missing))
        raise RuntimeError(
            f"Failed to reproduce {len(missing)}/9 Stage 1-3 hashes: {missing_str}"
        )
    return matched


def emit_vu1_programs_cpp(programs: list[Vu1Program], out_path: Path) -> None:
    """Emit generated/vu1/vu1_programs.cpp registering both full-image and bank-aware descriptors."""
    ordered = sorted(programs, key=lambda p: p.image_hash)
    lines: list[str] = [
        "// Auto-generated by ps3-port/tools/extract_vu1_programs.py — DO NOT EDIT.",
        "// Registers all 22 standalone God Hand VU1 microprograms (20 low-bank @ 0x0000,",
        "// 2 high-bank @ 0x2000) for both exact full-image and bank-aware AOT lookup.",
        '#include "ps2_vu1_impl.inl"',
        "",
    ]
    for p in ordered:
        lines.append("template <>")
        lines.append(
            f"VU1InterpreterAccess::StepResult VU1InterpreterAccess::runImage<0x{p.image_hash:016X}ull>"
            "(VU1Interpreter &, const Vu1RunArgs &);"
        )
    lines.append("")
    lines.append("struct Vu1StandaloneDescriptor")
    lines.append("{")
    lines.append("    uint32_t bankStart;")
    lines.append("    uint32_t byteLen;")
    lines.append("    uint64_t activeHash;")
    lines.append("    uint64_t imageHash;")
    lines.append("    VU1InterpreterAccess::CompiledProgram program;")
    lines.append("};")
    lines.append("")
    lines.append("void registerGeneratedVu1Programs()")
    lines.append("{")
    lines.append("    static constexpr Vu1StandaloneDescriptor kPrograms[] = {")
    for p in sorted(programs, key=lambda item: (item.bank, len(item.code), item.index)):
        lines.append(
            f"        {{0x{p.start_pc:04X}u, {len(p.code):4d}u, "
            f"0x{p.active_hash:016X}ull, 0x{p.image_hash:016X}ull, "
            f"&VU1InterpreterAccess::runImage<0x{p.image_hash:016X}ull>}}, // P{p.index:02d}"
        )
    lines.append("    };")
    lines.append("    for (const Vu1StandaloneDescriptor &desc : kPrograms)")
    lines.append("    {")
    lines.append("        registerVu1CompiledProgram(desc.imageHash, desc.program);")
    lines.append(
        "        registerVu1CompiledBankProgram(desc.bankStart, desc.byteLen, desc.activeHash, desc.program);"
    )
    lines.append("    }")
    lines.append("}")
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract all 22 God Hand VU1 microprograms from SLUS_215.03."
    )
    parser.add_argument(
        "--elf",
        type=Path,
        default=DEFAULT_ELF,
        help=f"Path to SLUS_215.03 ELF (default: {DEFAULT_ELF})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write the 22 standalone vu1_<hash>.bin images (16,384 bytes each)",
    )
    parser.add_argument(
        "--emit-programs-cpp",
        type=Path,
        default=None,
        help="Optional path to write vu1_programs.cpp with full-image + bank-aware registration",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to write JSON descriptor manifest",
    )
    args = parser.parse_args()

    elf_bytes = args.elf.read_bytes()
    programs, chunk_count = extract_programs(elf_bytes)
    matched_stage1_3 = verify_programs(programs, chunk_count)

    print(
        f"Extracted {len(programs)} standalone VU1 microprograms from {chunk_count} VIF_MPG chunks "
        f"({sum(len(p.code) for p in programs)} bytes total):"
    )
    print(
        f"{'Idx':>3}  {'Bank':>4}  {'StartPC':>7}  {'Bytes':>6}  {'ActiveFNV1a64':>16}  "
        f"{'ImageFNV1a64':>16}  {'DynBr':>5}  {'Esc':>3}"
    )
    print("-" * 78)
    for p in programs:
        print(
            f"P{p.index:02d}  {p.bank:>4d}  0x{p.start_pc:04X}  {len(p.code):>6d}  "
            f"{p.active_hash:016x}  {p.image_hash:016x}  {p.dynamic_branches:>5d}  "
            f"{len(p.escape_branches):>3d}"
        )

    print(
        f"\nVerified 9/9 Stage 1-3 overlapped Vu1NeonOverrides.cpp hashes "
        f"(0 escape branches, 0 bank prefix collisions):"
    )
    for h in sorted(KNOWN_STAGE1_3_HASHES):
        print(f"  {h:016x} <= {matched_stage1_3[h]}")

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for existing in args.out_dir.glob("vu1_*.bin"):
            existing.unlink()
        for p in programs:
            bin_path = args.out_dir / f"vu1_{p.image_hash:016x}.bin"
            bin_path.write_bytes(p.image)
        print(f"\nWrote {len(programs)} standalone 16,384-byte .bin images to {args.out_dir}")

    if args.emit_programs_cpp is not None:
        emit_vu1_programs_cpp(programs, args.emit_programs_cpp)
        print(f"Wrote {args.emit_programs_cpp}")

    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest = [
            {
                "index": p.index,
                "bank": p.bank,
                "start_pc": p.start_pc,
                "byte_len": len(p.code),
                "file_offset": p.file_offset,
                "active_fnv1a64": f"{p.active_hash:016x}",
                "image_fnv1a64": f"{p.image_hash:016x}",
                "dynamic_branches": p.dynamic_branches,
                "escape_branches": p.escape_branches,
            }
            for p in programs
        ]
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote manifest {args.manifest}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
