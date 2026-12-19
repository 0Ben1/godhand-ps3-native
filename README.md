# godhand-ps3-native

Native PlayStation 3 static-recompilation port of **God Hand (`SLUS_215.03`)** with 2-player split-screen co-op, 60 FPS support, Cell SPE 0/1 offload, and an RSX graphics backend.

![2P Split-Screen Co-op on PS3](docs/screenshots/coop_splitscreen.png)

## Features

- **Native PS3 PPU + SPE + RSX port** built on top of `LasVola/godhand-recomp`.
- **2P Split-Screen Co-op** — verified on real PS3 hardware (~29.4 FPS in 2P split-screen).
- **60 FPS timing parity** — 37 gameplay hooks and speed-rate scaling.
- **SPE 0/1 offload** — offloads heavy per-frame work onto Cell SPUs.
- **Retail vanilla by default** — runs clean retail `SLUS_215.03` out of the box. If you supply your own `gh_premium_afs.pack` overlay, `ps3_premium_mod.cpp` mounts it automatically; otherwise it cleanly falls back to retail vanilla.

## Build Prerequisites

- `ps3toolchain` (PS3 Cell PPU/SPU SDK + PSL1GHT)
- [`LasVola/godhand-recomp`](https://github.com/LasVola/godhand-recomp) for generating the recompiled PS2 function sources
- Your own clean retail USA God Hand ISO (`SLUS_215.03`)

See `CMakeLists.txt` for layout and build targets.

## License & Status

Licensed under **GPL-3.0** (matching upstream `LasVola/godhand-recomp`).

Shared **as-is / not maintained**. No game assets, ISOs, or copyrighted binaries are included.
