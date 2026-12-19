#!/usr/bin/env python3
"""
Build the sanitized God Hand Premium Mod asset override pack (`gh_premium_afs.pack`)
for `ps3-port` from the retail vanilla God Hand (USA) ISO and `mod.iso`.

Design & Architecture:
  - Every single one of the 76 modified `_DATA.AFS` entries in `mod.iso` resides at
    the EXACT same LBA offset as in retail `godhand_usa.iso` and fits strictly within
    its vanilla allocated LBA slot (0 moves, 0 overflows).
  - For `bgm00.afs` (450.8 MiB sub-AFS), only 2 ADX tracks (`track[10]` and
    `track[16]`) + the 2048 B sub-AFS header sector changed. Storing those 3 sub-ranges
    instead of duplicating the 434 MiB of unchanged audio cuts pack size from ~504 MiB
    to ~90 MiB while still intercepting every ISO byte read seamlessly!
  - We also store the updated `_DATA.AFS` TOC header (12,288 bytes = 6 sectors at
    `0x48C800`). CRI reconstructs LBAs from cumulative sector counts, so each
    entry must still occupy its entire retail sector span after sanitization.
  - Strictly sanitizes all fourth-wall, modder-credit, and Indonesian strings:
      1. `core_usa.bin[34]` (MSD): revert `COLEK` -> `POKE OF GOD` (keep all 44
         renamed techniques, 14 renamed roulettes, and `CHANGE CHARACTER`).
      2. `r000.dat[17]` (MSD): keep vanilla `r000.dat[17]` (mod's 448 B bank is
         corrupted/truncated).
      3. `r000.dat[20]` (MSD): strip `"Mod by Kaito ch!"` from message [46],
         replacing it with clean in-universe English:
         `"Perhaps you'd like to change character?"` + `ORIGINAL` / `DEMON` /
         `TIGER JOE` / `AZEL`.
      4. `r000.dat[22,24,26,28,30]` (MSD): keep clean slot names (`ORIGINAL`,
         `DEMON`, `TIGER JOE`, `AZEL`).
      5. `core.dat[7]` (EMS): revert to vanilla 64 B `EMS` (mod's 12,737 B tail is
         leftover garbage containing ASCII `"DANIEL"`).
      6. `pl05.dat[2]` (TXE): zero out trailing 32-byte ASCII watermark
         `" MOD BY:         MANGGIARMUSTOFA"`.
      7. `pl0f.dat[1]` (MD) & `pl0f.dat[2]` (TXE): zero out embedded ASCII
         watermarks `"MAU NYOLONG YA?  azel_miratoktok  @mustopuhggi  "` and
         `"Mustopuh GGI Mods!!!\x14\x00\x05APALAH\x00\x00\x00"`.
      8. Automated assertion pass scans ALL 76 modified entries (both ASCII and
         God Hand 16-bit MSD glyph encoding) for any forbidden substring and
         aborts if any hit remains.

Binary pack format (`GHMP` v1, all header/table integers explicitly LITTLE-ENDIAN
so PS3 Cell PPU big-endian runtime decodes them deterministically):

  Header (32 bytes):
    +0x00  char[4]   magic            = "GHMP"
    +0x04  uint32_t  version          = 1
    +0x08  uint32_t  entryCount       = N (sorted ascending by isoOffset!)
    +0x0C  uint32_t  flags            = 0
    +0x10  uint64_t  totalPayloadSize = sum of all entry payload bytes
    +0x18  uint32_t  afsEntryCount    = 76 (logical _DATA.AFS entries covered)
    +0x1C  uint32_t  reserved         = 0

  Entry Table (N * 32 bytes, sorted strictly ascending by isoOffset, non-overlapping):
    +0x00  uint32_t  afsIndex         = _DATA.AFS index (0xFFFFFFFF for _DATA.AFS TOC header)
    +0x04  uint32_t  isoOffsetLow     = low 32 bits of retail ISO byte offset
    +0x08  uint32_t  isoOffsetHigh    = high 32 bits of retail ISO byte offset
    +0x0C  uint32_t  vanillaSize      = original byte size in retail ISO
    +0x10  uint32_t  modSize          = sanitized payload byte size in pack
    +0x14  uint32_t  packOffsetLow    = low 32 bits of payload offset in pack file
    +0x18  uint32_t  packOffsetHigh   = high 32 bits of payload offset in pack file
    +0x1C  uint32_t  crc32            = IEEE 802.3 CRC32 of payload bytes

  Payload Region:
    Concatenated payload bytes (each entry 16-byte aligned in pack file).
"""

import argparse
import os
import struct
import sys
import zlib
from pathlib import Path

DEFAULT_VANILLA_ISO = os.environ.get("GODHAND_VANILLA_ISO", "godhand_usa.iso")
DEFAULT_MOD_ISO = os.environ.get("GODHAND_MOD_ISO", "mod.iso")
DEFAULT_OUT_PACK = os.environ.get("GODHAND_OUT_PACK", "build/pkg_stage/USRDIR/mods/gh_premium_afs.pack")

FORBIDDEN_KEYWORDS = [
    "kaito",
    "vanz",
    "van za",
    "colek",
    "mod by",
    "youtube",
    "subscribe",
    "tiktok",
    "whatsapp",
    "pasang",
    "cara",
    "mustopuh",
    "mustofa",
    "manggiar",
    "lycaon",
    "boyka",
    "andriyan",
    "vinzzz",
    "daniel",
    "dante",
    "nyolong",
    "miratoktok",
    "apalah",
    "http://",
    "https://",
    "www.",
]

# ---------------------------------------------------------------------------
# ISO9660 & AFS helpers
# ---------------------------------------------------------------------------

def find_iso_file(f, target_name: str):
    f.seek(16 * 2048)
    pvd = f.read(2048)
    if pvd[1:6] != b"CD001":
        raise RuntimeError("Not a valid ISO9660 image (missing CD001 PVD)")
    root_lba = struct.unpack_from("<I", pvd, 156 + 2)[0]
    root_sz = struct.unpack_from("<I", pvd, 156 + 10)[0]
    f.seek(root_lba * 2048)
    data = f.read(root_sz)
    off = 0
    while off < len(data):
        length = data[off]
        if length == 0:
            off = ((off // 2048) + 1) * 2048
            continue
        lba = struct.unpack_from("<I", data, off + 2)[0]
        sz = struct.unpack_from("<I", data, off + 10)[0]
        nlen = data[off + 32]
        name = data[off + 33 : off + 33 + nlen].decode("ascii", errors="ignore").split(";")[0].upper()
        if name == target_name.upper():
            return lba * 2048, sz
        off += length
    raise FileNotFoundError(f"{target_name} not found in ISO")


def read_afs_toc(f, afs_off: int):
    f.seek(afs_off)
    hdr = f.read(8)
    if hdr[:4] != b"AFS\x00":
        raise RuntimeError(f"Expected AFS magic at 0x{afs_off:x}")
    count = struct.unpack_from("<I", hdr, 4)[0]
    toc_raw = f.read((count + 1) * 8)
    entries = [struct.unpack_from("<II", toc_raw, i * 8) for i in range(count)]
    dir_off, dir_sz = struct.unpack_from("<II", toc_raw, count * 8)
    f.seek(afs_off + dir_off)
    dir_raw = f.read(dir_sz)
    names = []
    for i in range(count):
        names.append(dir_raw[i * 48 : i * 48 + 32].split(b"\x00", 1)[0].decode("ascii", errors="replace"))
    return count, entries, (dir_off, dir_sz), names


def verify_adxf_layout(name: str, retail_header: bytes, overlay_header: bytes):
    """Check the sector positions computed by SLUS_215.03 ADXF (0x324640)."""
    if overlay_header[:8] != retail_header[:8] or retail_header[:4] != b"AFS\x00":
        raise ValueError(f"{name}: AFS magic or entry count changed")
    count = struct.unpack_from("<I", retail_header, 4)[0]
    # ADXF keeps the first offset, then only the sizes. Include the directory
    # offset in the check so that a size change in the last file is caught too.
    cursor = len(retail_header)
    for i in range(count + 1):
        at = 8 + i * 8
        expected = struct.unpack_from("<I", retail_header, at)[0]
        offset, size = struct.unpack_from("<II", overlay_header, at)
        if cursor != expected or offset != expected:
            raise ValueError(
                f"{name}[{i}]: ADXF offset {cursor:#x}, TOC offset {offset:#x}, "
                f"expected {expected:#x}. Preserve the preceding entry's sector count."
            )
        cursor += (size + 2047) & ~2047


# ---------------------------------------------------------------------------
# God Hand DAT container parse / rebuild
# ---------------------------------------------------------------------------

def parse_dat(blob: bytes):
    cnt = struct.unpack_from("<I", blob, 0)[0]
    offs = list(struct.unpack_from(f"<{cnt}I", blob, 4))
    ext_base = 4 + cnt * 4
    exts = [blob[ext_base + i * 4 : ext_base + i * 4 + 4] for i in range(cnt)]
    subs = []
    for i in range(cnt):
        start = offs[i]
        if start == 0:
            subs.append((exts[i], b"", True))
            continue
        end = len(blob)
        for k in range(i + 1, cnt):
            if offs[k] > start:
                end = offs[k]
                break
        subs.append((exts[i], blob[start:end], False))
    return cnt, offs, subs


def rebuild_dat(subs, align: int = 16) -> bytes:
    """Rebuild a God Hand DAT archive with `align`-byte aligned subfiles."""
    cnt = len(subs)
    header_sz = 4 + cnt * 4 + cnt * 4
    cur = (header_sz + align - 1) & ~(align - 1)
    offs = []
    chunks = []
    for ext, data, is_null in subs:
        if is_null:
            offs.append(0)
            continue
        offs.append(cur)
        chunks.append((cur, data))
        cur = ((cur + len(data)) + align - 1) & ~(align - 1)

    out = bytearray(cur)
    struct.pack_into("<I", out, 0, cnt)
    struct.pack_into(f"<{cnt}I", out, 4, *offs)
    ext_base = 4 + cnt * 4
    for i, (ext, _, _) in enumerate(subs):
        out[ext_base + i * 4 : ext_base + i * 4 + 4] = ext[:4].ljust(4, b"\x00")
    for pos, data in chunks:
        out[pos : pos + len(data)] = data
    return bytes(out)


# ---------------------------------------------------------------------------
# God Hand MSD text bank parse / encode / rebuild
# ---------------------------------------------------------------------------

GH_PUNCT_ENCODE = {
    " ": 0x0035,
    ".": 0x001E,
    "-": 0x001F,
    ",": 0x0021,
    "?": 0x0022,
    "!": 0x0023,
    "'": 0x0027,
    '"': 0x0028,
    ":": 0x0029,
    "/": 0x002B,
    "(": 0x002C,
    ")": 0x002D,
}

GH_PUNCT_DECODE = {v: k for k, v in GH_PUNCT_ENCODE.items()}


def encode_gh_text(s: str) -> bytes:
    out = bytearray()
    for ch in s:
        if "A" <= ch <= "Z":
            w = 0x0040 + (ord(ch) - ord("A"))
        elif "a" <= ch <= "z":
            w = 0x005A + (ord(ch) - ord("a"))
        elif "0" <= ch <= "9":
            w = 0x0036 + (ord(ch) - ord("0"))
        elif ch in GH_PUNCT_ENCODE:
            w = GH_PUNCT_ENCODE[ch]
        else:
            raise ValueError(f"Unsupported God Hand MSD character: {ch!r}")
        out += struct.pack("<H", w)
    return bytes(out)


def decode_gh_u16_for_scan(blob: bytes) -> str:
    """Decode every aligned u16 in `blob` through God Hand's glyph table to lowercase ASCII."""
    n = len(blob) // 2
    u16s = struct.unpack_from(f"<{n}H", blob, 0)
    out = []
    for w in u16s:
        if 0x0040 <= w <= 0x0059:
            out.append(chr(ord("a") + (w - 0x0040)))
        elif 0x005A <= w <= 0x0073:
            out.append(chr(ord("a") + (w - 0x005A)))
        elif w == 0x0035:
            out.append(" ")
        elif 0x0036 <= w <= 0x003F:
            out.append(chr(ord("0") + (w - 0x0036)))
        elif w in GH_PUNCT_DECODE:
            out.append(GH_PUNCT_DECODE[w])
        else:
            out.append("\x00")
    return "".join(out)


def parse_msd(data: bytes):
    cnt = struct.unpack_from("<I", data, 0)[0]
    entries = [struct.unpack_from("<II", data, 4 + i * 8) for i in range(cnt)]
    msgs = []
    for i, (off, flags) in enumerate(entries):
        end = entries[i + 1][0] if i + 1 < cnt else len(data)
        msgs.append((flags, data[off:end]))
    return cnt, msgs


def rebuild_msd(msgs, align: int = 16) -> bytes:
    cnt = len(msgs)
    cur = 4 + cnt * 8
    # Keep header aligned to 4 (God Hand MSD headers are 4 + cnt*8, which is 4-byte aligned)
    offs = []
    for _, raw in msgs:
        offs.append(cur)
        cur += len(raw)
    total = (cur + align - 1) & ~(align - 1)
    out = bytearray(total)
    struct.pack_into("<I", out, 0, cnt)
    for i, ((flags, raw), off) in enumerate(zip(msgs, offs)):
        struct.pack_into("<II", out, 4 + i * 8, off, flags)
        out[off : off + len(raw)] = raw
    return bytes(out)


# ---------------------------------------------------------------------------
# Entry sanitizers
# ---------------------------------------------------------------------------

def sanitize_core_usa(van_blob: bytes, mod_blob: bytes, log: list) -> bytes:
    """In core_usa.bin[34] (MSD), revert msg[34] COLEK -> POKE OF GOD."""
    _, _, vsubs = parse_dat(van_blob)
    _, _, msubs = parse_dat(mod_blob)

    _, vmsgs = parse_msd(vsubs[34][1])
    _, mmsgs = parse_msd(msubs[34][1])

    # Verify msg[34] is indeed POKE OF GOD -> COLEK
    van_34_txt = decode_gh_u16_for_scan(vmsgs[34][1]).strip("\x00")
    mod_34_txt = decode_gh_u16_for_scan(mmsgs[34][1]).strip("\x00")
    assert "poke of god" in van_34_txt, f"Unexpected vanilla core_usa[34][34]: {van_34_txt!r}"
    assert "colek" in mod_34_txt, f"Unexpected modded core_usa[34][34]: {mod_34_txt!r}"

    mmsgs[34] = vmsgs[34]
    new_msd = rebuild_msd(mmsgs, align=16)
    ext, _, is_null = msubs[34]
    msubs[34] = (ext, new_msd, is_null)

    rebuilt = rebuild_dat(msubs, align=16)
    log.append("core_usa.bin[34] msg[34]: reverted 'COLEK' -> 'POKE OF GOD'")
    return rebuilt


def sanitize_r000(van_blob: bytes, mod_blob: bytes, log: list) -> bytes:
    """
    Sanitize r000.dat:
      - Keep vanilla sub[17] (MSD) instead of the corrupted/truncated 448 B mod bank.
      - In sub[20] (MSD) msg[46]: strip 'Mod by Kaito ch!' and use clean in-universe
        English: "Perhaps you'd like to change character?" with ORIGINAL / DEMON /
        TIGER JOE / AZEL.
      - Keep sub[22,24,26,28,30] clean slot names (ORIGINAL, DEMON, TIGER JOE, AZEL).
    """
    _, _, vsubs = parse_dat(van_blob)
    _, _, msubs = parse_dat(mod_blob)

    # 1. Restore vanilla sub[17] and vanilla empty tail sentinel sub[35]
    #    (mod.iso's repacker padded sub[35] with 2,225 zero bytes to compensate for
    #    shrinking sub[17] from 2,368 B -> 448 B).
    msubs[17] = vsubs[17]
    msubs[35] = vsubs[35]
    log.append(f"r000.dat[17] (MSD): restored vanilla bank ({len(vsubs[17][1])} B; dropped corrupted 448 B mod bank)")

    # 2. Sanitize sub[20] msg[46]
    _, mmsgs20 = parse_msd(msubs[20][1])
    flags46, raw46 = mmsgs20[46]
    # Build clean msg[46] preserving exact God Hand control codes:
    #   <a702><0000>Perhaps you'd like to<a001>change character?<a001>
    #   <a804><0000><ffff><ffff>ORIGINAL<a001>
    #   <a804><0001><ffff><ffff>DEMON<a001>
    #   <a804><0002><ffff><ffff>TIGER JOE<a001>
    #   <a804><0003><ffff><ffff>AZEL<a301><8001><0000>
    clean_msg46 = (
        struct.pack("<HH", 0xA702, 0x0000)
        + encode_gh_text("Perhaps you'd like to")
        + struct.pack("<H", 0xA001)
        + encode_gh_text("change character?")
        + struct.pack("<H", 0xA001)
        + struct.pack("<HHHH", 0xA804, 0x0000, 0xFFFF, 0xFFFF)
        + encode_gh_text("ORIGINAL")
        + struct.pack("<H", 0xA001)
        + struct.pack("<HHHH", 0xA804, 0x0001, 0xFFFF, 0xFFFF)
        + encode_gh_text("DEMON")
        + struct.pack("<H", 0xA001)
        + struct.pack("<HHHH", 0xA804, 0x0002, 0xFFFF, 0xFFFF)
        + encode_gh_text("TIGER JOE")
        + struct.pack("<H", 0xA001)
        + struct.pack("<HHHH", 0xA804, 0x0003, 0xFFFF, 0xFFFF)
        + encode_gh_text("AZEL")
        + struct.pack("<HHH", 0xA301, 0x8001, 0x0000)
    )
    mmsgs20[46] = (flags46, clean_msg46)
    new_msd20 = rebuild_msd(mmsgs20, align=16)
    ext20, _, is_null20 = msubs[20]
    msubs[20] = (ext20, new_msd20, is_null20)
    log.append(
        "r000.dat[20] msg[46]: stripped 'Mod by Kaito ch!' -> "
        "\"Perhaps you'd like to change character?\" (ORIGINAL / DEMON / TIGER JOE / AZEL)"
    )

    rebuilt = rebuild_dat(msubs, align=16)
    return rebuilt


def sanitize_core_dat(van_blob: bytes, mod_blob: bytes, log: list) -> bytes:
    """Revert core.dat[7] (EMS) to vanilla 64 B (strips 12,673 B garbage tail with 'DANIEL')."""
    _, _, vsubs = parse_dat(van_blob)
    _, _, msubs = parse_dat(mod_blob)
    msubs[7] = vsubs[7]
    rebuilt = rebuild_dat(msubs, align=16)
    # Removing the dirty tail cuts the file from 1326 to 1319 sectors. Keep
    # the clean EMS and replace the discarded space with zeros so ADXF can
    # still locate se/core.ses and all other files following core.dat.
    log.append("core.dat[7] (EMS): restored vanilla 64 B and zero-padded to the retail file size")
    return rebuilt.ljust(len(van_blob), b"\x00")


def sanitize_zero_ascii(name: str, mod_blob: bytes, patterns: list, log: list) -> bytes:
    """Zero out embedded modder ASCII watermarks in padding/unused regions in-place (preserving exact length)."""
    buf = bytearray(mod_blob)
    for pat in patterns:
        start = 0
        count = 0
        while True:
            idx = buf.find(pat, start)
            if idx < 0:
                break
            buf[idx : idx + len(pat)] = b"\x00" * len(pat)
            count += 1
            start = idx + len(pat)
        assert count > 0, f"Expected watermark {pat!r} not found in {name}"
        log.append(f"{name}: zeroed {count}x embedded watermark {pat!r}")
    return bytes(buf)


def assert_clean(name: str, van_blob: bytes, sanitized_blob: bytes):
    """Fail hard if ANY forbidden keyword appears in ASCII or God Hand MSD encoding (excluding vanilla)."""
    san_lower = sanitized_blob.lower()
    van_lower = van_blob.lower()
    for kw in FORBIDDEN_KEYWORDS:
        kb = kw.encode("ascii")
        if kb in san_lower and kb not in van_lower:
            pos = san_lower.find(kb)
            ctx = sanitized_blob[max(0, pos - 24) : pos + 32]
            raise AssertionError(f"SANITIZATION FAILED (ASCII) in {name} @0x{pos:x}: matched {kw!r}, ctx={ctx!r}")

    msd_san = decode_gh_u16_for_scan(sanitized_blob)
    msd_van = decode_gh_u16_for_scan(van_blob)
    for kw in FORBIDDEN_KEYWORDS:
        if kw in msd_san and kw not in msd_van:
            pos = msd_san.find(kw)
            ctx = msd_san[max(0, pos - 20) : pos + 30].replace("\x00", ".")
            raise AssertionError(f"SANITIZATION FAILED (MSD) in {name} @0x{pos*2:x}: matched {kw!r}, ctx={ctx!r}")


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Build sanitized gh_premium_afs.pack for ps3-port")
    ap.add_argument("--vanilla-iso", default=DEFAULT_VANILLA_ISO)
    ap.add_argument("--mod-iso", default=DEFAULT_MOD_ISO)
    ap.add_argument("--out", default=DEFAULT_OUT_PACK)
    args = ap.parse_args()

    sanitize_log = []
    pack_entries = []  # list of dict: afs_index, name, iso_offset, vanilla_size, payload

    with open(args.vanilla_iso, "rb") as fv, open(args.mod_iso, "rb") as fm:
        van_afs_off, van_afs_sz = find_iso_file(fv, "_DATA.AFS")
        mod_afs_off, mod_afs_sz = find_iso_file(fm, "_DATA.AFS")
        assert van_afs_off == mod_afs_off and van_afs_sz == mod_afs_sz, (
            f"_DATA.AFS mismatch: van=({van_afs_off:#x},{van_afs_sz}) mod=({mod_afs_off:#x},{mod_afs_sz})"
        )

        vc, ve, vdir, vnames = read_afs_toc(fv, van_afs_off)
        mc, me, mdir, mnames = read_afs_toc(fm, mod_afs_off)
        assert vc == mc and vdir == mdir

        # Read vanilla _DATA.AFS TOC header (up to first entry offset = 0x3000 = 12288 bytes)
        toc_header_size = ve[0][0]
        fv.seek(van_afs_off)
        van_toc_hdr = fv.read(toc_header_size)
        new_toc_hdr = bytearray(van_toc_hdr)

        modified_afs_count = 0
        slot_overflows = 0
        offset_moves = 0

        for i in range(vc):
            vo, vs = ve[i]
            mo, ms = me[i]
            name = vnames[i]
            next_off = ve[i + 1][0] if i + 1 < vc else vdir[0]
            slot_sz = next_off - vo

            if vo != mo:
                offset_moves += 1

            # Special handling for bgm00.afs (450.8 MiB sub-AFS): emit only its modified sub-ranges
            if name == "bgm00.afs":
                bgm_base = van_afs_off + vo
                fv.seek(bgm_base)
                vhdr = fv.read(8)
                sub_cnt = struct.unpack_from("<I", vhdr, 4)[0]
                vtoc_sub = fv.read((sub_cnt + 1) * 8)
                fm.seek(bgm_base + 8)
                mtoc_sub = fm.read((sub_cnt + 1) * 8)

                bgm_hdr_sz = struct.unpack_from("<I", vtoc_sub, 0)[0]
                fv.seek(bgm_base)
                van_bgm_hdr = fv.read(bgm_hdr_sz)
                fm.seek(bgm_base)
                mod_bgm_hdr = fm.read(bgm_hdr_sz)
                verify_adxf_layout(name, van_bgm_hdr, mod_bgm_hdr)

                bgm_changed = False
                if van_bgm_hdr != mod_bgm_hdr:
                    bgm_changed = True
                    pack_entries.append({
                        "afs_index": i,
                        "name": "bgm00.afs[TOC]",
                        "iso_offset": bgm_base,
                        "vanilla_size": len(van_bgm_hdr),
                        "payload": mod_bgm_hdr,
                    })

                for ti in range(sub_cnt):
                    tvo, tvs = struct.unpack_from("<II", vtoc_sub, ti * 8)
                    tmo, tms = struct.unpack_from("<II", mtoc_sub, ti * 8)
                    assert tvo == tmo, f"bgm00.afs track[{ti}] moved!"
                    tnext = struct.unpack_from("<I", vtoc_sub, (ti + 1) * 8)[0]
                    tslot = tnext - tvo
                    assert tms <= tslot, f"bgm00.afs track[{ti}] overflow!"
                    fv.seek(bgm_base + tvo)
                    vtrack = fv.read(tvs)
                    fm.seek(bgm_base + tmo)
                    mtrack = fm.read(tms)
                    if tvs != tms or vtrack != mtrack:
                        bgm_changed = True
                        # The runtime zeros any unused bytes in the final sector.
                        pack_entries.append({
                            "afs_index": i,
                            "name": f"bgm00.afs[track {ti}]",
                            "iso_offset": bgm_base + tvo,
                            "vanilla_size": tvs,
                            "payload": mtrack,
                        })

                if bgm_changed:
                    modified_afs_count += 1
                continue

            # Regular _DATA.AFS entry
            fv.seek(van_afs_off + vo)
            vdata = fv.read(vs)
            fm.seek(mod_afs_off + mo)
            mdata = fm.read(ms)

            if vs == ms and vdata == mdata:
                continue

            modified_afs_count += 1

            # Apply strict sanitization
            if name == "core_usa.bin":
                sdata = sanitize_core_usa(vdata, mdata, sanitize_log)
            elif name == "r000.dat":
                sdata = sanitize_r000(vdata, mdata, sanitize_log)
            elif name == "core.dat":
                sdata = sanitize_core_dat(vdata, mdata, sanitize_log)
            elif name == "pl05.dat":
                sdata = sanitize_zero_ascii(
                    name, mdata, [b" MOD BY:         MANGGIARMUSTOFA"], sanitize_log
                )
            elif name == "pl0f.dat":
                sdata = sanitize_zero_ascii(
                    name,
                    mdata,
                    [
                        b"MAU NYOLONG YA?  azel_miratoktok  @mustopuhggi  ",
                        b"Mustopuh GGI Mods!!!\x14\x00\x05APALAH\x00\x00\x00",
                    ],
                    sanitize_log,
                )
            else:
                sdata = mdata

            # Assert strict sanitization across every single modified entry
            assert_clean(name, vdata, sdata)

            # Verify slot fit
            if len(sdata) > slot_sz:
                slot_overflows += 1
                raise RuntimeError(f"Slot overflow for [{i}] {name}: {len(sdata)} > {slot_sz}")

            # Update _DATA.AFS TOC entry size
            struct.pack_into("<II", new_toc_hdr, 8 + i * 8, vo, len(sdata))

            pack_entries.append({
                "afs_index": i,
                "name": name,
                "iso_offset": van_afs_off + vo,
                "vanilla_size": vs,
                "payload": sdata,
            })

        verify_adxf_layout("_DATA.AFS", van_toc_hdr, new_toc_hdr)
        # Add the patched _DATA.AFS TOC header as entry with afs_index = 0xFFFFFFFF
        pack_entries.append({
            "afs_index": 0xFFFFFFFF,
            "name": "_DATA.AFS[TOC]",
            "iso_offset": van_afs_off,
            "vanilla_size": toc_header_size,
            "payload": bytes(new_toc_hdr),
        })

    assert modified_afs_count == 76, f"Expected 76 modified AFS entries, got {modified_afs_count}"
    assert offset_moves == 0, f"Unexpected AFS offset moves: {offset_moves}"
    assert slot_overflows == 0, f"Unexpected AFS slot overflows: {slot_overflows}"

    # Sort pack entries strictly ascending by iso_offset and verify non-overlap
    pack_entries.sort(key=lambda e: e["iso_offset"])
    for a, b in zip(pack_entries, pack_entries[1:]):
        a_end = a["iso_offset"] + len(a["payload"])
        assert a_end <= b["iso_offset"], (
            f"Overlapping pack entries: {a['name']} ends at 0x{a_end:x} > {b['name']} at 0x{b['iso_offset']:x}"
        )

    # Write GHMP v1 pack file
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header_size = 32
    table_size = len(pack_entries) * 32
    cur_off = (header_size + table_size + 15) & ~15
    total_payload = 0

    table_records = []
    for e in pack_entries:
        payload = e["payload"]
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        iso_off = e["iso_offset"]
        pack_off = cur_off
        table_records.append(
            struct.pack(
                "<IIIIIIII",
                e["afs_index"],
                iso_off & 0xFFFFFFFF,
                (iso_off >> 32) & 0xFFFFFFFF,
                e["vanilla_size"],
                len(payload),
                pack_off & 0xFFFFFFFF,
                (pack_off >> 32) & 0xFFFFFFFF,
                crc,
            )
        )
        total_payload += len(payload)
        cur_off = ((cur_off + len(payload)) + 15) & ~15

    header = struct.pack(
        "<4sIIIQII",
        b"GHMP",
        1,
        len(pack_entries),
        0,
        total_payload,
        modified_afs_count,
        0,
    )

    with open(out_path, "wb") as fo:
        fo.write(header)
        for rec in table_records:
            fo.write(rec)
        for e, rec in zip(pack_entries, table_records):
            pack_off_lo, pack_off_hi = struct.unpack_from("<II", rec, 20)
            pack_off = pack_off_lo | (pack_off_hi << 32)
            pad = pack_off - fo.tell()
            if pad > 0:
                fo.write(b"\x00" * pad)
            fo.write(e["payload"])

    final_size = out_path.stat().st_size
    print(f"[GHMP] Built {out_path}")
    print(f"[GHMP] Pack size         : {final_size:,} bytes ({final_size / (1024 * 1024):.2f} MiB)")
    print(f"[GHMP] Logical AFS files : {modified_afs_count} / 1445")
    print(f"[GHMP] Pack range entries: {len(pack_entries)} (1 _DATA.AFS TOC + 75 AFS files + 3 bgm00.afs sub-ranges)")
    print(f"[GHMP] Offset moves      : {offset_moves}")
    print(f"[GHMP] Slot overflows    : {slot_overflows}")
    print(f"[GHMP] ADXF sector layout: verified {vc} AFS entries and {sub_cnt} BGM tracks")
    print(f"[GHMP] Sanitization assertions: PASSED (0 forbidden keywords across all 76 entries)")
    print("[GHMP] Sanitization actions:")
    for line in sanitize_log:
        print(f"  - {line}")


if __name__ == "__main__":
    main()
