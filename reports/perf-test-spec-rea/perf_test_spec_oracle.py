#!/usr/bin/env python3
"""Offline oracle: what stock 580.178.04 returns for RM control 0x2080a034 for a given VBIOS image.

Runs the stock instructions under Unicorn (nvdriver's harness, tools/check_gpu_graphics_load_binary.py):
  _nv050473rm (thunk) -> _nv000248rm(gpu, perf + 0x88198)   the reader, as perf init calls it
  _nv058407rm(obj, params)                                 the 0x2080a034 handler
with an OBJVBIOS built the way tools/check_gpu_graphics_level_binary.py builds it (image at +0x2e8, size +0x2f0,
expansion offsets +0x124c/+0x1250) and BIT 'P' dword 17 at +0x418 (what _nv037435rm stores there).
This is emulation of stock code on a real ROM: not a hardware observation.

    python3 oracle.py NVDRIVER_TREE ROM_IMAGE TABLE_OFFSET [PREFIX_BYTES]
"""
import struct, sys
from pathlib import Path
tree, rom_path, table = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3], 0)
prefix = int(sys.argv[4], 0) if len(sys.argv) > 4 else 0
sys.path.insert(0, str(tree / "tools"))
saved, sys.argv = sys.argv, sys.argv[:1]
import check_gpu_graphics_load_binary as h  # noqa: E402
sys.argv = saved
image = rom_path.read_bytes()[prefix:]
GPU = h.GPU
VBIOS = h.OBJ + 0x10000 * 28
h.cpu.mem_write(VBIOS, bytes(0x2000))
buf = h.allocate(0x80000)
h.cpu.mem_write(buf, image[:0x80000])
h.wq(VBIOS + 0x2e8, buf); h.wd(VBIOS + 0x2f0, min(len(image), 0x80000))
h.wd(VBIOS + 0x124c, 0); h.wd(VBIOS + 0x1250, 0xffffffff)     # no expansion-ROM adjustment
h.wd(VBIOS + 0x418, table)
h.wq(GPU + 0x20c8, VBIOS)
perf = h.allocate(0x90000, 0xcc)                              # 0xcc: bytes the reader does not write stay visible
x, y = h.allocate(0x200), h.allocate(0x200)
h.wq(x + 0x158, y); h.wq(y + 0xe0, GPU); h.wq(GPU + 0x2068, perf)
status_reader = h.call("_nv050473rm", GPU, perf + 0x88198) & 0xffffffff
params = h.allocate(20, 0xaa)
status_ctrl = h.call("_nv058407rm", x, params) & 0xffffffff
reply = bytes(h.cpu.mem_read(params, 20))
print(f"table at {table:#x}: {image[table:table + 14].hex(' ')}")
print(f"reader status {status_reader:#x}; control status {status_ctrl:#x}")
print(f"0x2080a034 reply: {reply.hex(' ')}")
