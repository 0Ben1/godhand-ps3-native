#!/usr/bin/env python3
"""Generate compact PS3 function registration tables for God Hand (SLUS-21503).

Replaces ps3-port/generated/register_functions.cpp (150,828 individual
assignments inside a giant static constructor that bloats .text and chokes
ppu-g++) with a two-level indexed run-length-encoded static table:

  - kBaseFunctions[N_unique]  : 8 B per unique function pointer (~85 KiB)
  - kBaseSlotRuns[N_runs]     : 8 B per contiguous (slot, count, fnIndex) run
                                (~395 KiB pure .rodata, zero relocations)
  - Total ELF table footprint : ~480 KiB (0.47 MiB) vs ~2.30 MiB flat or
                                >10 MiB init .text in original ctor.

Also optionally generates module_index.cpp for either the bring-up subset
(mcport, event, r000) or all 81 SNR2 overlay packs.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

RE_BASE = re.compile(
    r"g_ps2RecompiledFunctionTableBase\s*=\s*(0x[0-9a-fA-F]+|\d+)u?"
)
RE_END = re.compile(
    r"g_ps2RecompiledFunctionTableEnd\s*=\s*(0x[0-9a-fA-F]+|\d+)u?"
)
RE_COUNT = re.compile(
    r"g_ps2RecompiledFunctionTableSlotCount\s*=\s*(0x[0-9a-fA-F]+|\d+)u?"
)
RE_ASSIGN = re.compile(
    r"g_ps2RecompiledFunctionTable\[(\d+)\]\s*=\s*([A-Za-z0-9_:]+)\s*;\s*(?://\s*(0x[0-9a-fA-F]+))?"
)

BRINGUP_MODULES = ("event", "mcport", "r000")


def parse_register_functions(
    src_path: Path,
) -> Tuple[int, int, int, List[Tuple[int, str]]]:
    base = None
    end = None
    slot_count = None
    entries: List[Tuple[int, str]] = []
    unmatched: List[Tuple[int, str]] = []

    with src_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            m = RE_ASSIGN.search(line)
            if m:
                slot = int(m.group(1))
                fn = m.group(2)
                if m.group(3) is not None and base is not None:
                    addr = int(m.group(3), 16)
                    expected = base + slot * 4
                    if addr != expected:
                        raise ValueError(
                            f"{src_path}:{lineno}: address comment 0x{addr:x} != expected 0x{expected:x}"
                        )
                entries.append((slot, fn))
                continue

            if base is None and (mb := RE_BASE.search(line)):
                base = int(mb.group(1), 0)
                continue
            if end is None and (me := RE_END.search(line)):
                end = int(me.group(1), 0)
                continue
            if slot_count is None and (mc := RE_COUNT.search(line)):
                slot_count = int(mc.group(1), 0)
                continue

            if "g_ps2RecompiledFunctionTable[" in line and "RecompiledFunction" not in line:
                unmatched.append((lineno, line.strip()))

    if base is None or end is None or slot_count is None:
        raise ValueError(f"Failed to parse table bounds from {src_path}")
    if unmatched:
        sample = "; ".join(f"L{n}: {t}" for n, t in unmatched[:5])
        raise ValueError(
            f"Unparsed g_ps2RecompiledFunctionTable assignments ({len(unmatched)}): {sample}"
        )
    if not entries:
        raise ValueError(f"No function assignments found in {src_path}")

    return base, end, slot_count, entries


def compress_entries(
    entries: Sequence[Tuple[int, str]],
) -> Tuple[List[str], List[Tuple[int, int, int]]]:
    """Build unique function list and contiguous (slot, count, fn_idx) runs."""
    fn_to_idx: Dict[str, int] = {}
    unique_fns: List[str] = []
    runs: List[Tuple[int, int, int]] = []

    for slot, fn in entries:
        fn_idx = fn_to_idx.get(fn)
        if fn_idx is None:
            fn_idx = len(unique_fns)
            fn_to_idx[fn] = fn_idx
            unique_fns.append(fn)

        if (
            runs
            and runs[-1][2] == fn_idx
            and runs[-1][0] + runs[-1][1] == slot
            and runs[-1][1] < 0xFFFF
        ):
            prev_slot, prev_count, prev_idx = runs[-1]
            runs[-1] = (prev_slot, prev_count + 1, prev_idx)
        else:
            runs.append((slot, 1, fn_idx))

    if len(unique_fns) > 0xFFFF:
        raise ValueError(
            f"Unique function count {len(unique_fns)} exceeds uint16_t index range"
        )
    return unique_fns, runs


def verify_roundtrip(
    entries: Sequence[Tuple[int, str]],
    unique_fns: Sequence[str],
    runs: Sequence[Tuple[int, int, int]],
    slot_count: int,
) -> None:
    expected: Dict[int, str] = {}
    for slot, fn in entries:
        if slot < 0 or slot >= slot_count:
            raise ValueError(f"Slot {slot} out of bounds [0, {slot_count})")
        expected[slot] = fn

    reconstructed: Dict[int, str] = {}
    for slot, count, fn_idx in runs:
        fn = unique_fns[fn_idx]
        for i in range(count):
            reconstructed[slot + i] = fn

    if reconstructed != expected:
        raise AssertionError(
            f"Round-trip verification failed: {len(reconstructed)} vs {len(expected)} slots"
        )


def emit_compact_register_cpp(
    out_path: Path,
    base: int,
    end: int,
    slot_count: int,
    unique_fns: Sequence[str],
    runs: Sequence[Tuple[int, int, int]],
    total_assignments: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    fn_table_bytes = len(unique_fns) * 8
    run_table_bytes = len(runs) * 8
    total_ro_bytes = fn_table_bytes + run_table_bytes
    bss_bytes = slot_count * 8

    with tmp_path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(
            "// Auto-generated by ps3-port/tools/compact_register.py — DO NOT EDIT.\n"
            f"// Source assignments : {total_assignments}\n"
            f"// Unique functions   : {len(unique_fns)} ({fn_table_bytes / 1024.0:.1f} KiB in .data.rel.ro)\n"
            f"// Contiguous runs    : {len(runs)} ({run_table_bytes / 1024.0:.1f} KiB in .rodata, 0 relocs)\n"
            f"// Total table data   : {total_ro_bytes / 1024.0:.1f} KiB ({total_ro_bytes / (1024.0 * 1024.0):.2f} MiB)\n"
            f"// Runtime dense .bss : {slot_count} slots ({bss_bytes / (1024.0 * 1024.0):.2f} MiB)\n\n"
            '#include "ps2_runtime.h"\n'
            "#include <ps2_recompiled_functions.h>\n"
            '#include "ps2_stubs.h"\n'
            "#include <ps2_recompiled_stubs.h>\n"
            '#include "ps2_syscalls.h"\n\n'
            "#include <cstddef>\n"
            "#include <cstdint>\n\n"
            f"extern const uint32_t g_ps2RecompiledFunctionTableBase = 0x{base:08x}u;\n"
            f"extern const uint32_t g_ps2RecompiledFunctionTableEnd = 0x{end:08x}u;\n"
            f"extern const uint32_t g_ps2RecompiledFunctionTableSlotCount = {slot_count}u;\n"
            f"PS2Runtime::RecompiledFunction g_ps2RecompiledFunctionTable[{slot_count}u] = {{}};\n\n"
            "namespace {\n\n"
            "struct CompactSlotRun {\n"
            "    uint32_t slot;\n"
            "    uint16_t count;\n"
            "    uint16_t fnIndex;\n"
            "};\n"
            "static_assert(sizeof(CompactSlotRun) == 8u, \"CompactSlotRun must remain 8 bytes\");\n\n"
            f"static const PS2Runtime::RecompiledFunction kBaseFunctions[{len(unique_fns)}u] = {{\n"
        )

        for fn in unique_fns:
            out.write(f"    {fn},\n")

        out.write(
            "};\n\n"
            f"static const CompactSlotRun kBaseSlotRuns[{len(runs)}u] = {{\n"
        )

        # Emit 4 runs per line to keep file compact and fast for ppu-g++ to lex.
        line_items: List[str] = []
        for slot, count, fn_idx in runs:
            line_items.append(f"{{{slot}u,{count}u,{fn_idx}u}}")
            if len(line_items) == 4:
                out.write("    " + ", ".join(line_items) + ",\n")
                line_items.clear()
        if line_items:
            out.write("    " + ", ".join(line_items) + ",\n")

        out.write(
            "};\n\n"
            "bool g_baseFunctionsRegistered = false;\n\n"
            "} // namespace\n\n"
            "void registerAllFunctions() {\n"
            "    if (g_baseFunctionsRegistered) {\n"
            "        return;\n"
            "    }\n"
            "    g_baseFunctionsRegistered = true;\n"
            "    for (const CompactSlotRun &run : kBaseSlotRuns) {\n"
            "        const PS2Runtime::RecompiledFunction fn = kBaseFunctions[run.fnIndex];\n"
            "        PS2Runtime::RecompiledFunction *dst = g_ps2RecompiledFunctionTable + run.slot;\n"
            "        for (uint32_t i = 0u; i < run.count; ++i) {\n"
            "            dst[i] = fn;\n"
            "        }\n"
            "    }\n"
            "}\n\n"
            "void registerAllFunctions(PS2Runtime &runtime) {\n"
            "    (void)runtime;\n"
            "    registerAllFunctions();\n"
            "}\n\n"
            "#if !defined(GH_PS3_NO_STATIC_TABLE_INIT)\n"
            "namespace {\n"
            "struct CompactFunctionTableAutoInit {\n"
            "    CompactFunctionTableAutoInit() { registerAllFunctions(); }\n"
            "};\n"
            "static const CompactFunctionTableAutoInit g_compactFunctionTableAutoInit;\n"
            "} // namespace\n"
            "#endif\n"
        )

    # Atomic replace only if content changed (avoids pointless Ninja rebuilds).
    if out_path.exists() and out_path.read_bytes() == tmp_path.read_bytes():
        tmp_path.unlink()
    else:
        os.replace(tmp_path, out_path)


def emit_module_index_cpp(
    out_path: Path,
    modules_dir: Path,
    all_modules: bool,
    subset: Sequence[str],
) -> List[str]:
    available: List[str] = []
    for entry in sorted(modules_dir.iterdir()):
        if not entry.is_dir():
            continue
        mod_name = entry.name
        pack_file = entry / f"{mod_name}_pack.cpp"
        if pack_file.is_file():
            available.append(mod_name)

    if all_modules:
        selected = available
    else:
        wanted = set(subset)
        selected = [m for m in available if m in wanted]
        missing = sorted(wanted - set(selected))
        if missing:
            raise ValueError(f"Requested bring-up modules not found: {missing}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    with tmp_path.open("w", encoding="utf-8", newline="\n") as out:
        mode = "all" if all_modules else f"subset({','.join(selected)})"
        out.write(
            f"// Auto-generated by ps3-port/tools/compact_register.py ({mode}). DO NOT EDIT.\n"
            '#include "godhand/module_registry.h"\n\n'
            "namespace godhand\n"
            "{\n"
        )
        for mod in selected:
            out.write(f"    extern const ModulePack kModulePack_{mod};\n")
        out.write(
            "\n"
            "    const ModulePack *const *modulePacks(size_t &count)\n"
            "    {\n"
            "        static const ModulePack *const packs[] = {\n"
        )
        for mod in selected:
            out.write(f"            &kModulePack_{mod},\n")
        out.write(
            "            nullptr\n"
            "        };\n"
            f"        count = {len(selected)}u;\n"
            "        return packs;\n"
            "    }\n"
            "}\n"
        )

    if out_path.exists() and out_path.read_bytes() == tmp_path.read_bytes():
        tmp_path.unlink()
    else:
        os.replace(tmp_path, out_path)

    return selected


def main(argv: Sequence[str] | None = None) -> int:
    default_ps3_port = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Generate compact PS3 function registration table and optional module index."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_ps3_port / "generated" / "register_functions.cpp",
        help="Input generated register_functions.cpp",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_ps3_port / "platform" / "compact_register_functions.cpp",
        help="Output compact C++ registration file",
    )
    parser.add_argument(
        "--module-index-output",
        type=Path,
        default=None,
        help="Optional output path for generated module_index.cpp",
    )
    parser.add_argument(
        "--modules-dir",
        type=Path,
        default=default_ps3_port / "generated" / "modules",
        help="Directory containing generated SNR2 overlay modules",
    )
    parser.add_argument(
        "--all-modules",
        action="store_true",
        help="Include all 81 overlays in module_index.cpp (default: bring-up subset mcport,event,r000)",
    )
    parser.add_argument(
        "--subset",
        default=",".join(BRINGUP_MODULES),
        help="Comma-separated bring-up module list when --all-modules is not set",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip round-trip slot verification",
    )
    args = parser.parse_args(argv)

    base, end, slot_count, entries = parse_register_functions(args.input)
    unique_fns, runs = compress_entries(entries)
    if not args.no_verify:
        verify_roundtrip(entries, unique_fns, runs, slot_count)

    emit_compact_register_cpp(
        args.output, base, end, slot_count, unique_fns, runs, len(entries)
    )

    in_bytes = args.input.stat().st_size
    out_bytes = args.output.stat().st_size
    table_bytes = len(unique_fns) * 8 + len(runs) * 8
    print(
        f"[compact_register] {args.input.name} ({in_bytes / 1024 / 1024:.2f} MiB, {len(entries)} slots) "
        f"-> {args.output} ({out_bytes / 1024 / 1024:.2f} MiB source)"
    )
    print(
        f"[compact_register] unique_fns={len(unique_fns)} ({len(unique_fns)*8/1024:.1f} KiB), "
        f"runs={len(runs)} ({len(runs)*8/1024:.1f} KiB), "
        f"ELF_table={table_bytes/1024:.1f} KiB ({table_bytes/1024/1024:.2f} MiB), "
        f"table_bss={slot_count*8/1024/1024:.2f} MiB, verified={not args.no_verify}"
    )

    if args.module_index_output is not None:
        subset = [s.strip() for s in args.subset.split(",") if s.strip()]
        selected = emit_module_index_cpp(
            args.module_index_output, args.modules_dir, args.all_modules, subset
        )
        print(
            f"[compact_register] module_index: {len(selected)} pack(s) -> {args.module_index_output}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
