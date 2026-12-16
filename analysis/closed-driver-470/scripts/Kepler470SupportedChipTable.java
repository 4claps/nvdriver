// Find the 470 kernel module's supported-chip table.
//
// The 470 driver identifies a chip from the legacy `PMC_BOOT_0`
// architecture field, whose values are `0x100` (Kepler), `0x110`
// (Maxwell1), `0x120` (Maxwell2), `0x130` (Pascal), `0x140`/`0x150`
// (Volta), `0x160` (Turing) and `0x170` (Ampere).  Its supported-chip
// table therefore contains those architecture numbers next to small
// implementation numbers.
//
// This script tries the plausible record layouts (u32 with the architecture
// in the high or the low half, u16 pairs, and 8-byte records) and reports
// every candidate table.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.mem.Memory;
import ghidra.program.model.mem.MemoryBlock;

import java.util.ArrayList;
import java.util.List;
import java.util.TreeSet;

public class Kepler470SupportedChipTable extends GhidraScript {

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

            report(b, data, "u32: arch in high half", 4, true);
            report(b, data, "u32: arch in low half", 4, false);
            report(b, data, "u16 pairs", 4, true);
            report(b, data, "8-byte records", 8, true);
        }
    }

    /**
     * Scan for a run of records that each name a known architecture.
     *
     * @param stride bytes per record
     * @param archHigh true when the architecture is in the high half of the
     *     first word, false when it is in the low half
     */
    private void report(MemoryBlock b, byte[] data, String label, int stride,
            boolean archHigh) {
        int run = 0;
        int runStart = 0;
        int bestLen = 0;
        int bestStart = 0;
        List<int[]> best = new ArrayList<>();

        for (int off = 0; off + 7 < data.length; off += stride) {
            int word = (data[off] & 0xff) | ((data[off + 1] & 0xff) << 8)
                    | ((data[off + 2] & 0xff) << 16) | ((data[off + 3] & 0xff) << 24);
            int arch = archHigh ? (word >>> 16) : (word & 0xffff);
            int impl = archHigh ? (word & 0xffff) : (word >>> 16);
            int second = (data[off + 4] & 0xff) | ((data[off + 5] & 0xff) << 8)
                    | ((data[off + 6] & 0xff) << 16) | ((data[off + 7] & 0xff) << 24);
            int other = archHigh ? (second >>> 16) : (second & 0xffff);

            boolean row = isArch(arch) && impl <= 0xf && other <= 0xf;
            if (!row && stride == 4) {
                // A u16-pair layout has the architecture in the first word.
                row = isArch(word & 0xffff) && (word >>> 16) <= 0xf;
                if (row) {
                    arch = word & 0xffff;
                    impl = word >>> 16;
                }
            }
            if (row) {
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
                        if (o + 3 >= data.length) {
                            break;
                        }
                        int w = (data[o] & 0xff) | ((data[o + 1] & 0xff) << 8)
                                | ((data[o + 2] & 0xff) << 16)
                                | ((data[o + 3] & 0xff) << 24);
                        int a = archHigh ? (w >>> 16) : (w & 0xffff);
                        int im = archHigh ? (w & 0xffff) : (w >>> 16);
                        best.add(new int[]{o, a, im});
                    }
                }
            } else {
                run = 0;
            }
        }

        if (bestLen >= 4) {
            Address base = b.getStart().add(bestStart);
            println("=== " + b.getName() + " [" + label + "] candidate @ " + base
                    + " (" + bestLen + " rows) ===");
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
}
