// Find the 470 kernel module's supported-chip table.
//
// The 470 driver identifies a chip from the legacy `PMC_BOOT_0`
// architecture field: `0x100` (Kepler), `0x110` (Maxwell1), `0x120`
// (Maxwell2), `0x130` (Pascal), `0x140`/`0x150` (Volta), `0x160` (Turing)
// and `0x170` (Ampere).  Its supported-chip table pairs those architecture
// numbers with small implementation numbers.
//
// This script tries every plausible record layout and reports the longest
// run of records that each name a known architecture: two u32 words in
// either order, and a u32 whose halves are (architecture, implementation).
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.mem.Memory;
import ghidra.program.model.mem.MemoryBlock;

import java.util.ArrayList;
import java.util.List;
import java.util.TreeSet;

public class Kepler470SupportedChipTable2 extends GhidraScript {

    private static final int[] KNOWN_ARCH = {
        0x100, 0x110, 0x120, 0x130, 0x140, 0x150, 0x160, 0x170, 0x180,
    };

    private static boolean isArch(int value) {
        for (int a : KNOWN_ARCH) {
            if (a == value) {
                return true;
            }
        }
        return false;
    }

    @Override
    public void run() throws Exception {
        Memory memory = currentProgram.getMemory();
        for (MemoryBlock b : memory.getBlocks()) {
            if (b.isExecute()) {
                continue;
            }
            long size = b.getSize();
            if (size > 0x2000000L) {
                continue;
            }
            byte[] data;
            try {
                data = new byte[(int) size];
                memory.getBytes(b.getStart(), data);
            } catch (Exception e) {
                continue;
            }

            // Layout A: u32 = (architecture << 16) | implementation.
            scan(b, data, 4, 0);
            // Layout B: two u32 words, (architecture, implementation).
            scan(b, data, 8, 1);
            // Layout C: two u32 words, (implementation, architecture).
            scan(b, data, 8, 2);
            // Layout D: u32 = (implementation << 16) | architecture.
            scan(b, data, 4, 3);
        }
    }

    /**
     * @param layout 0 = (arch<<16)|impl, 1 = {arch, impl},
     *     2 = {impl, arch}, 3 = (impl<<16)|arch
     */
    private void scan(MemoryBlock b, byte[] data, int stride, int layout) {
        int run = 0;
        int runStart = 0;
        int bestLen = 0;
        int bestStart = 0;
        List<int[]> best = new ArrayList<>();

        for (int off = 0; off + 7 < data.length; off += 4) {
            int w0 = read32(data, off);
            int w1 = read32(data, off + 4);
            int arch;
            int impl;
            if (layout == 0) {
                arch = w0 >>> 16;
                impl = w0 & 0xffff;
            } else if (layout == 1) {
                arch = w0;
                impl = w1;
            } else if (layout == 2) {
                impl = w0;
                arch = w1;
            } else {
                impl = w0 >>> 16;
                arch = w0 & 0xffff;
            }
            boolean row = isArch(arch) && impl <= 0xf;
            if (!row) {
                run = 0;
                continue;
            }
            if (run == 0) {
                runStart = off;
            }
            run++;
            if (run > bestLen) {
                bestLen = run;
                bestStart = runStart;
                best = new ArrayList<>();
                for (int i = 0; i < run; i++) {
                    int o = runStart + i * stride;
                    if (o + 7 >= data.length) {
                        break;
                    }
                    int a0 = read32(data, o);
                    int a1 = read32(data, o + 4);
                    int ar;
                    int im;
                    if (layout == 0) {
                        ar = a0 >>> 16;
                        im = a0 & 0xffff;
                    } else if (layout == 1) {
                        ar = a0;
                        im = a1;
                    } else if (layout == 2) {
                        im = a0;
                        ar = a1;
                    } else {
                        im = a0 >>> 16;
                        ar = a0 & 0xffff;
                    }
                    best.add(new int[]{o, ar, im});
                }
            }
        }

        if (bestLen >= 5) {
            Address base = b.getStart().add(bestStart);
            println("=== " + b.getName() + " [layout " + layout + "] candidate @ "
                    + base + " (" + bestLen + " rows) ===");
            TreeSet<Integer> archs = new TreeSet<>();
            for (int[] row : best) {
                archs.add(Integer.valueOf(row[1]));
                println(String.format("  +0x%05x  arch=0x%03x impl=0x%x",
                        row[0], row[1], row[2]));
            }
            println("  architectures: " + archs);
            println("");
        }
    }

    private static int read32(byte[] data, int off) {
        return (data[off] & 0xff) | ((data[off + 1] & 0xff) << 8)
                | ((data[off + 2] & 0xff) << 16) | ((data[off + 3] & 0xff) << 24);
    }
}
