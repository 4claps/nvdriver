// Find the 470 kernel module's chip tuple table.
//
// The 580 driver selects a chip with a table of `(architecture,
// implementation, soc)` tuples.  The 470 driver does the same, but its
// architectures are the legacy boot0 ones (`0x100` for Kepler, `0x110` for
// Maxwell1, ...), so the table's rows are recognisable by their
// architecture byte.
//
// This script scans the initialized data for rows of two 16-bit values
// whose first is a known architecture and whose second is a small
// implementation number, and reports every candidate table.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.mem.MemoryBlock;

import java.util.ArrayList;
import java.util.List;
import java.util.TreeSet;

public class Kepler470ChipTupleTable extends GhidraScript {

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
        List<MemoryBlock> blocks = new ArrayList<>();
        for (MemoryBlock b : currentProgram.getMemory().getBlocks()) {
            if (b.isExecute()) {
                continue;
            }
            blocks.add(b);
        }

        for (MemoryBlock b : blocks) {
            long size = b.getSize();
            if (size > 0x2000000L) {
                continue;
            }
            byte[] data;
            try {
                data = new byte[(int) size];
                currentProgram.getMemory().getBytes(b.getStart(), data);
            } catch (Exception e) {
                continue;
            }

            // A run of u16 pairs: (architecture, implementation).
            int run = 0;
            int runStart = 0;
            List<int[]> rows = new ArrayList<>();
            int bestStart = -1;
            int bestLen = 0;
            List<int[]> bestRows = new ArrayList<>();

            for (int off = 0; off + 3 < data.length; off += 4) {
                int arch = (data[off] & 0xff) | ((data[off + 1] & 0xff) << 8);
                int impl = (data[off + 2] & 0xff) | ((data[off + 3] & 0xff) << 8);
                boolean row = isArch(arch) && impl <= 0xf;
                if (row) {
                    if (run == 0) {
                        runStart = off;
                        rows.clear();
                    }
                    rows.add(new int[]{off, arch, impl});
                    run++;
                    if (run > bestLen) {
                        bestLen = run;
                        bestStart = runStart;
                        bestRows = new ArrayList<>(rows);
                    }
                } else {
                    run = 0;
                    rows.clear();
                }
            }

            if (bestLen >= 4) {
                Address base = b.getStart().add(bestStart);
                println("=== " + b.getName() + " candidate chip tuple table @ " + base
                        + " (" + bestLen + " rows) ===");
                TreeSet<Integer> archs = new TreeSet<>();
                for (int[] row : bestRows) {
                    archs.add(Integer.valueOf(row[1]));
                    println(String.format("  +0x%04x  arch=0x%03x impl=0x%x",
                            row[0], row[1], row[2]));
                }
                println("  architectures: " + archs);
                println("");
            }
        }
    }
}
