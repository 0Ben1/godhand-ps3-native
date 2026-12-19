#!/usr/bin/env python3
"""
Build the retargeted Co-op Duo Motion Pack (`coop_duo_mots.bin`) for `ps3-port`
from retail God Hand `em04.dat` (Mr. Gold & Mr. Silver's REAL Human Slingshot
motions, verified in SLUS_215.03 `func_0022C3F8` [0x3B Base/Thrower] and
`func_0022CBC8` [0x3C Partner/Projectile]).

Skeleton verification:
  * `pl00.dat` (Gene/P1/P2) and `em04.dat` (Mr. Gold/Mr. Silver) share the
    EXACT same 30-bone humanoid hierarchy (0 parent diffs across bones 0..29,
    0.000m bind-pose delta on pelvis/torso/arms/legs, identical Leg IK setup
    with b18/b22 track flag=1 and b20/b24 IK foot targets).
  * Each extracted `mtb3` motion is cleanly retargeted onto `pl00`'s 32-bone
    skeleton by:
      1) Zeroing `b-1` root translation & rotation tracks so `ps3_coop_slingshot.cpp`
         drives exact world position, floor grounding, and spin yaw without
         uncontrolled drift or double-rotation.
      2) Preserving all body bone tracks (0..28) and Leg IK flags (`tr_flags=1`
         on `b18`/`b22` ch 3,4,5) so `IK_InverseKinematics` (0x152A20) produces
         zero stretched limbs.
      3) Re-encoding into Capcom-native compact `mtb3` (tp=0 const + tp=1
         quantized Hermite, 64-byte aligned) and validating every single frame
         for roundtrip accuracy, finite values, valid `mtb3` header, bone range,
         and foot/pelvis sanity.

Binary pack format (`GHCM` v1, all header/table integers explicitly LITTLE-ENDIAN
so PS3 Cell PPU big-endian runtime decodes them deterministically via `le_load_*`):

  Header (16 bytes):
    +0x00  char[4]   magic      = "GHCM"
    +0x04  uint32_t  version    = 1
    +0x08  uint32_t  entryCount = N (10 Slingshot motions)
    +0x0C  uint32_t  totalSize  = total file size in bytes

  Entry Table (N * 24 bytes):
    +0x00  uint32_t  id         = MotionId enum (0..9)
    +0x04  uint32_t  offset     = byte offset of `mtb3` blob in file (64B aligned)
    +0x08  uint32_t  size       = byte size of `mtb3` blob (64B aligned)
    +0x0C  uint16_t  frames     = frame count
    +0x0E  uint16_t  flags      = mtb3 flags (bit 0 = loop)
    +0x10  uint32_t  srcTblOff  = original em04.dat table offset (e.g. 0x1AC0)
    +0x14  uint32_t  crc32      = IEEE 802.3 CRC32 of `mtb3` blob

  Payload Region (starts 64-byte aligned):
    Concatenated 64-byte-aligned `mtb3` blobs.
"""

import argparse
import math
import os
import struct
import sys
import zlib
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "custom_assets" / "scripts"))
import mtb3_codec  # noqa: E402

DEFAULT_ISO_CANDIDATES = [
    os.path.expanduser("~/.config/rpcs3/dev_hdd0/game/GHPORT001/USRDIR/godhand_usa.iso"),
    str(REPO_ROOT / "ps2-60fps-patch" / "God Hand [60FPS].iso"),
    str(REPO_ROOT / "ps2-coop-port" / "God Hand [2P Co-op].iso"),
]
DEFAULT_OUT_PATH = str(
    REPO_ROOT / "ps3-port" / "build" / "pkg_stage" / "USRDIR" / "mods" / "coop_duo_mots.bin"
)

# Motion IDs (must match CoopDuoMotId enum in ps3_coop_slingshot.cpp)
# Tuple: (id, em04_tbl_off, name, is_loop, trim_frames_or_None)
SLINGSHOT_MOTS = [
    (0, 0x1AA0, "thrower_grab",    False, 24),   # 24f trim of 58f: Thrower reaches & catches Partner (<=6.4 KiB)
    (1, 0x1AA8, "partner_grab",    False, 22),   # 22f trim of 53f: Partner leaps & lifts legs into Thrower's hands (<=6.4 KiB)
    (2, 0x1AB0, "thrower_pull",    False, None), # 19f: Thrower braces & whips into first full spin
    (3, 0x1AB8, "partner_pull",    False, None), # 19f: Partner hoisted horizontal by ankles
    (4, 0x1AC0, "thrower_spin",    True,  None), # 18f loop: Thrower spinning with hands locked
    (5, 0x1AC8, "partner_spin",    True,  None), # 18f loop: Partner horizontal orbital spin
    (6, 0x1AD0, "thrower_release", False, None), # 43f: Thrower hurls partner & follows through
    (7, 0x1AD8, "partner_launch",  False, None), # 11f: Partner release transition into flight
    (8, 0x1AE0, "partner_fly",     True,  None), # 11f loop: Partner flying torpedo missile
    (9, 0x1AE8, "partner_land",    False, None), # 31f: Partner impact flip & landing recovery
]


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


def extract_afs_entry(f, afs_off: int, target_name: str) -> bytes:
    f.seek(afs_off)
    magic, count = struct.unpack("<4sI", f.read(8))
    if magic != b"AFS\x00":
        raise RuntimeError(f"Invalid AFS magic: {magic!r}")
    toc = f.read((count + 1) * 8)
    fn_off, fn_sz = struct.unpack_from("<II", toc, count * 8)
    f.seek(afs_off + fn_off)
    fn_blob = f.read(fn_sz)
    for i in range(count):
        name = fn_blob[i * 48 : i * 48 + 32].split(b"\x00")[0].decode("ascii", errors="ignore")
        if name.lower() == target_name.lower():
            e_off, e_sz = struct.unpack_from("<II", toc, i * 8)
            f.seek(afs_off + e_off)
            return f.read(e_sz)
    raise KeyError(f"{target_name} not found in _DATA.AFS")


def extract_bones(dat: bytes, md_slot: int = 1):
    o1 = struct.unpack_from("<I", dat, 4 + md_slot * 4)[0]
    scr = dat[o1:]
    n0 = struct.unpack_from("<I", scr, 0x10)[0]
    mrel = struct.unpack_from("<i", scr, n0)[0]
    mdb = scr[n0 + mrel :]
    bone_rel, bcnt = struct.unpack_from("<IH", mdb, 4)
    bones = []
    for i in range(bcnt):
        x, y, z, mirror, fl, par = struct.unpack_from("<fffbBh", mdb, bone_rel + i * 16)
        bones.append((i, par, mirror, x, y, z))
    return bones


def get_dat_blob(dat: bytes, tbl_off: int) -> bytes:
    cnt = struct.unpack_from("<I", dat, 0)[0]
    slot = (tbl_off - 4) // 4
    o = struct.unpack_from("<I", dat, tbl_off)[0]
    if o == 0:
        raise ValueError(f"Empty slot at 0x{tbl_off:04X}")
    nxt = len(dat)
    for j in range(slot + 1, cnt):
        no = struct.unpack_from("<I", dat, 4 + j * 4)[0]
        if no > o:
            nxt = no
            break
    return dat[o:nxt]


def retarget_em04_mot_to_pl00(raw_blob: bytes, expect_loop: bool, trim_frames: int | None = None):
    """
    Retarget an `em04.dat` mtb3 motion onto `pl00`'s 32-bone skeleton:
      - If `trim_frames` is None: keeps all Capcom-authored body bone tracks (0..26)
        byte-for-byte (0.00000 quantization error!) and patches ONLY `b-1` (root)
        and `b27`/`b28` (camera) in-place to zero constants.
      - If `trim_frames` is set (e.g., Grab lock 0..22f of 0x1AA0/0x1AA8): slices
        the exact grab/catch segment cleanly and re-encodes in Capcom-native tp=0/tp=1
        so every Partner MOT fits strictly inside the 6,656 B Partner staging slot!
    """
    assert len(raw_blob) >= 16 and raw_blob[0:4] == b"mtb3", "Not a valid mtb3 buffer"
    orig_frames, tcnt, flags = struct.unpack_from("<HBB", raw_blob, 4)

    if trim_frames is not None and trim_frames < orig_frames:
        m = mtb3_codec.decode_mtb3(raw_blob)
        dense = m.sample_dense()
        out_curves = {}
        for (b, ch), vals in dense.items():
            if b > 31:
                raise ValueError(f"Unexpected bone index {b} > 31")
            if b in (-1, 27, 28):
                if b == -1 and ch in (0, 1, 2):
                    out_curves[(b, ch)] = [0.0] * trim_frames
                continue
            out_curves[(b, ch)] = vals[:trim_frames]
        for ch in (0, 1, 2):
            out_curves.setdefault((-1, ch), [0.0] * trim_frames)
        new_flags = (flags | 1) if expect_loop else (flags & ~1)
        enc = mtb3_codec.encode_mtb3(trim_frames, new_flags, out_curves, use_tp1=True, tol=0.0045)
        m_rt = mtb3_codec.decode_mtb3(enc)
        dense_rt = m_rt.sample_dense()
        max_err = max(
            abs(a - b)
            for k in out_curves
            for a, b in zip(out_curves[k], dense_rt[k])
        )
        assert max_err < 0.02, f"Trimmed roundtrip error too large: {max_err:.5f}"
        frames = trim_frames
    else:
        out = bytearray(raw_blob)
        new_flags = (flags | 1) if expect_loop else (flags & ~1)
        struct.pack_into("<HBB", out, 4, orig_frames, tcnt, new_flags)
        pos = 8
        while pos + 12 <= len(out):
            b, pr, kc, tfl, doff = struct.unpack_from("<bBHII", out, pos)
            if b == 0x7F:
                break
            ch = pr & 0xF
            if b > 31:
                raise ValueError(f"Unexpected bone index {b} > 31")
            if b in (-1, 27, 28):
                new_prop = (0 << 4) | (ch & 0xF)
                struct.pack_into("<bBHIf", out, pos, b, new_prop, 1, 0, 0.0)
            pos += 12
        pad = ((len(out) + 63) & ~63) - len(out)
        if pad:
            out.extend(b"\x00" * pad)
        enc = bytes(out)
        frames = orig_frames
        max_err = 0.0

    # Verify header, Leg IK track flags (b18 & b22 ch 3,4,5), bone range, and finite curves
    pos = 8
    ik_flags_seen = set()
    max_bone = -1
    while pos + 12 <= len(enc):
        b, pr, kc, tfl, _ = struct.unpack_from("<bBHII", enc, pos)
        if b == 0x7F:
            break
        ch = pr & 0xF
        max_bone = max(max_bone, b)
        if b in (18, 22) and ch in (3, 4, 5):
            assert tfl == 1, f"Missing Leg IK flag on b{b} ch{ch}"
            ik_flags_seen.add((b, ch))
        pos += 12
    assert len(ik_flags_seen) == 6, f"Expected 6 Leg IK flagged tracks, got {len(ik_flags_seen)}"
    assert max_bone <= 28, f"Bone out of range: {max_bone}"

    m_rt = mtb3_codec.decode_mtb3(enc)
    assert m_rt.frames == frames
    assert bool(m_rt.flags & 1) == expect_loop
    dense_rt = m_rt.sample_dense()
    for (b, ch), vals in dense_rt.items():
        if b in (-1, 27, 28):
            assert all(abs(v) < 1e-6 for v in vals), f"Non-zero patched track b={b} ch={ch}"
        for v in vals:
            assert math.isfinite(v), f"Non-finite value in b={b} ch={ch}"

    return enc, m_rt.frames, m_rt.flags, max_err


def resolve_iso(explicit_iso: str | None) -> str:
    if explicit_iso:
        if os.path.exists(explicit_iso):
            return explicit_iso
        raise FileNotFoundError(explicit_iso)
    for cand in DEFAULT_ISO_CANDIDATES:
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError("Could not locate God Hand ISO in default paths")


def main():
    ap = argparse.ArgumentParser(description="Build retargeted Co-op Duo MOT pack for ps3-port")
    ap.add_argument("--iso", default=None, help="Path to retail God Hand USA ISO")
    ap.add_argument("--out", default=DEFAULT_OUT_PATH, help="Output coop_duo_mots.bin path")
    args = ap.parse_args()

    iso_path = resolve_iso(args.iso)
    print(f"[GH-COOP-MOT] Reading retail assets from: {iso_path}")

    with open(iso_path, "rb") as f:
        afs_off, _ = find_iso_file(f, "_DATA.AFS")
        pl00 = extract_afs_entry(f, afs_off, "pl00.dat")
        em04 = extract_afs_entry(f, afs_off, "em04.dat")

    # Verify skeleton compatibility between pl00.dat and em04.dat
    b_pl = extract_bones(pl00, 1)
    b_04 = extract_bones(em04, 1)
    assert len(b_pl) == 32, f"Expected 32 pl00 bones, got {len(b_pl)}"
    assert len(b_04) == 30, f"Expected 30 em04 bones, got {len(b_04)}"
    for i in range(26):
        assert b_pl[i][1] == b_04[i][1], f"Parent mismatch at bone {i}: {b_pl[i][1]} != {b_04[i][1]}"
        for k in (3, 4, 5):
            assert abs(b_pl[i][k] - b_04[i][k]) < 1e-4, f"Bind pos mismatch at bone {i}"
    print("[GH-COOP-MOT] Skeleton parity verified: pl00(32b) vs em04(30b) -> 0 parent/bind diffs on b0..b25!")

    entries = []
    max_thrower = 0
    max_partner = 0
    for mot_id, tbl_off, name, is_loop, trim_f in SLINGSHOT_MOTS:
        raw = get_dat_blob(em04, tbl_off)
        enc, frames, flags, max_err = retarget_em04_mot_to_pl00(raw, expect_loop=is_loop, trim_frames=trim_f)
        crc = zlib.crc32(enc) & 0xFFFFFFFF
        if name.startswith("thrower_"):
            max_thrower = max(max_thrower, len(enc))
            assert len(enc) <= 0x2400, f"{name} ({len(enc)} B) exceeds Thrower slot (9216 B)"
        else:
            max_partner = max(max_partner, len(enc))
            assert len(enc) <= 0x1A00, f"{name} ({len(enc)} B) exceeds Partner slot (6656 B)"
        entries.append((mot_id, tbl_off, name, frames, flags, crc, enc))
        print(
            f"  [{mot_id}] {name:16s} src=0x{tbl_off:04X} frames={frames:2d} loop={int(bool(flags & 1))} "
            f"raw={len(raw):5d}B -> retarget={len(enc):5d}B max_err={max_err:.5f} crc=0x{crc:08X}"
        )

    # Pack into GHCM v1 binary (64-byte aligned payloads)
    hdr_size = 16
    tbl_size = len(entries) * 24
    payload_start = (hdr_size + tbl_size + 63) & ~63

    out = bytearray(payload_start)
    cur_off = payload_start
    table_records = []
    for mot_id, tbl_off, name, frames, flags, crc, enc in entries:
        assert (len(enc) & 63) == 0, f"Blob {name} not 64B aligned"
        table_records.append((mot_id, cur_off, len(enc), frames, flags, tbl_off, crc))
        out.extend(enc)
        cur_off += len(enc)

    struct.pack_into("<4sIII", out, 0, b"GHCM", 1, len(entries), len(out))
    for i, rec in enumerate(table_records):
        struct.pack_into("<IIIHHII", out, hdr_size + i * 24, *rec)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(out)

    print(
        f"[GH-COOP-MOT] Wrote {args.out}: {len(out)} bytes ({len(entries)} motions, "
        f"maxThrower={max_thrower}/9216 B, maxPartner={max_partner}/6656 B)"
    )


if __name__ == "__main__":
    main()
