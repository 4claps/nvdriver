// Find and dump the 470 kernel module's supported-chip table.
//
// `_nv026030rm` selects a chip from an 82-row table of
// `(architecture, implementation, soc)` triples, 12 bytes per row, where the
// architecture and implementation come from `PMC_BOOT_42`:
//
//     SHR $0x14,%eax ; AND $0xf,%eax     -> implementation = (boot42 >> 20) & 0xf
//     SHR $0x18,%r13d ; AND $0x1f,%r13d   -> architecture  = (boot42 >> 24) & 0x1f
//     CMP RAX,0x52                         -> 82 rows
//
// This script locates that table by its shape and prints it.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.mem.Memory;
import ghidra.program.model.mem.MemoryBlock;

import java.util.ArrayList;
import java.util.List;

public class Kepler470ChipTable extends GhidraScript {

    private static final int ROWS = 0x52;
    private static final int ROW_SIZE = 12;

    @Override
    public void run() throws Exception {
        Memory memory = currentProgram.getMemory();
        List<MemoryBlock> blocks = new ArrayList<>();
        for (MemoryBlock b : memory.getBlocks()) {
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
                memory.getBytes(b.getStart(), data);
            } catch (Exception e) {
                continue;
            }

            for (int off = 0; off + ROWS * ROW_SIZE <= data.length; off += 4) {
                boolean ok = true;
                int[] archs = new int[ROWS];
                int[] impls = new int[ROWS];
                int[] socs = new int[ROWS];
                int distinctArch = 0;
                boolean[] seen = new boolean[0x40];
                for (int r = 0; r < ROWS; r++) {
                    int o = off + r * ROW_SIZE;
                    int arch = read32(data, o) & 0xffff;
                    int impl = read32(data, o + 4) & 0xffff;
                    int soc = read32(data, o + 8) & 0xffff;
                    archs[r] = arch;
                    impls[r] = impl;
                    socs[r] = soc;
                    if (arch > 0x3f || impl > 0xf || soc > 0xffff) {                        ok = false;
                        break;
                    }
                    if (!seen[arch]) {
                        seen[arch] = true;
                        distinctArch++;
                    }                }
                // A real chip table has rows for several architectures, ends
                // with the zero row, and has no architecture repeated wildly.
                if (!ok || distinctArch < 4) {
                    continue;
                }
                // The last row must be the empty terminator.
                if (archs[ROWS - 1] != 0 || impls[ROWS - 1] != 0) {
                    continue;
                }
                Address base = b.getStart().add(off);
                println("=== 470 supported-chip table @ " + base + " ("
                        + ROWS + " rows, " + ROW_SIZE + " bytes each) ===");
                for (int r = 0; r < ROWS; r++) {
                    println(String.format("  row %2d: arch=0x%02x impl=0x%x soc=0x%x",
                            r, archs[r], impls[r], socs[r]));
                }
                println("");
                return;
            }
        }
        println("chip table not found");
    }

    private static int read32(byte[] data, int off) {
        return (data[off] & 0xff) | ((data[off + 1] & 0xff) << 8)
                | ((data[off + 2] & 0xff) << 16) | ((data[off + 3] & 0xff) << 24);
    }
}
