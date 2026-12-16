// Read the 470 driver's per-chip class table.
//
// Why this matters
// ----------------
// nvdriver's `primary_classes(family, impl)` maps each family to its four
// primary class IDs (compute, graphics, channel, copy). For Maxwell1 the 580
// line reports 0xb0c0 / 0xb097 / 0xb06f / 0xb0b5.
//
// The 470 module already showed the Kepler-era compute class 0x10b5 and the
// channel class 0x106f, but bitmask-fragment searches are noisy. The class
// table itself is a read-only data array: a list of (class id, chip id) or a
// per-chip index array. This script dumps the small read-only data blocks as
// 16-bit values and looks for the shape of the 580 line's class tables: a
// contiguous run of the class ids the RM reports for a chip.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerClassTable.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.program.model.listing.DataIterator;
import ghidra.program.model.listing.Data;
import java.util.*;

public class KeplerClassTable extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /**
     * Dump every initialised, read-only data block as 16-bit values.
     *
     * The 580 line's class tables are arrays of 16-bit class ids in a
     * read-only section, so the Kepler equivalents should look the same:
     * a run of values in the 0x1000..0x10ff range (the 470-era class ids)
     * or 0x0a00..0x0cff (the 580-era ones the 470 module also knows).
     */
    private void dumpReadOnly16(int limit) {
        banner("read-only data blocks as 16-bit values");
        MemoryBlock[] blocks = currentProgram.getMemory().getBlocks();
        for (MemoryBlock b : blocks) {
            if (!b.isInitialized() || b.isWrite()) continue;
            long size = b.getSize();
            if (size < 32 || size > 65536) continue;
            println(String.format("  --- block %s (size=%d) ---", b.getName(), size));
            int shown = 0;
            Address a = b.getStart();
            long end = b.getEnd().getOffset();
            List<Long> vals = new ArrayList<>();
            while (a.getOffset() + 1 < end && shown < limit) {
                try {
                    long v = currentProgram.getMemory().getShort(a) & 0xffffL;
                    vals.add(v);
                    a = a.add(2);
                    shown++;
                } catch (Exception e) {
                    break;
                }
            }
            // Print runs of plausible class ids.
            StringBuilder line = new StringBuilder("      ");
            int count = 0;
            for (long v : vals) {
                if (v >= 0x0900 && v <= 0x0dff) {
                    line.append(String.format("%04x ", v));
                    if (++count % 16 == 0) {
                        println(line.toString());
                        line.setLength(0);
                    }
                }
            }
            if (count % 16 != 0) println(line.toString());
        }
    }

    /**
     * The defined data in the module: named arrays that look like class tables.
     */
    private void namedTables(int limit) {
        banner("defined data with class-like names");
        DataIterator it = currentProgram.getListing().getDefinedData(true);
        int shown = 0;
        while (it.hasNext() && shown < limit) {
            Data d = it.next();
            String n = d.getLabel();
            if (n == null) continue;
            String low = n.toLowerCase();
            if (!low.contains("class") && !low.contains("table") &&
                !low.contains("caps") && !low.contains("chip")) {
                continue;
            }
            println(String.format("  %-52s %s  len=%d  label=%s",
                    n, d.getAddress(), d.getLength(), d.getLabel()));
            shown++;
        }
        println("  (total shown: " + shown + ")");
    }

    @Override
    public void run() throws Exception {
        namedTables(40);
        dumpReadOnly16(4096);
    }
}
