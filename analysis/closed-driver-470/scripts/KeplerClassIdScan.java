// Locate the 470 driver's per-chip class-id table.
//
// Why this matters
// ----------------
// nvdriver's `primary_classes(family, impl)` maps each family to its four
// primary class ids (compute, graphics, channel, copy). For Maxwell1 the 580
// line reports 0xb0c0 / 0xb097 / 0xb06f / 0xb0b5, and the project recovered
// those from the 580 `nv-kernel.o_binary` class tables.
//
// The 470 module carries the equivalent table. The known Kepler-era ids are
// 0x10b5 (compute, 11 compare sites) and 0x106f (channel). The table is a
// read-only array of 16-bit class ids, so this script scans every read-only
// data block for a 16-bit value equal to 0x10b5 and reports the surrounding
// run -- which is the class-id quadruple for the Kepler chip.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerClassIdScan.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.mem.MemoryBlock;
import java.util.*;

public class KeplerClassIdScan extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /**
     * Scan read-only data for the 16-bit value 0x10b5 and print the run
     * around it.
     */
    private void scanFor(int target, int context) {
        MemoryBlock[] blocks = currentProgram.getMemory().getBlocks();
        for (MemoryBlock b : blocks) {
            if (!b.isInitialized() || b.isWrite()) continue;
            long size = b.getSize();
            if (size < 16 || size > 4 * 1024 * 1024) continue;
            List<Integer> vals = new ArrayList<>();
            Address a = b.getStart();
            long end = b.getEnd().getOffset();
            List<Address> addrs = new ArrayList<>();
            while (a.getOffset() + 1 < end) {
                try {
                    vals.add((int) (currentProgram.getMemory().getShort(a) & 0xffff));
                    addrs.add(a);
                    a = a.add(2);
                } catch (Exception e) {
                    break;
                }
            }
            for (int i = 0; i < vals.size(); i++) {
                if (vals.get(i) != target) continue;
                int lo = Math.max(0, i - context), hi = Math.min(vals.size() - 1, i + context);
                StringBuilder sb = new StringBuilder();
                sb.append(String.format("  %s @%s  idx=%d: ",
                        b.getName(), addrs.get(i), i));
                for (int j = lo; j <= hi; j++) {
                    sb.append(String.format("%04x ", vals.get(j)));
                }
                println(sb.toString());
                // Report the exact address of the target for follow-up.
                println(String.format("      target 0x%04x at %s", target, addrs.get(i)));
            }
        }
    }

    @Override
    public void run() throws Exception {
        banner("read-only data containing the Kepler compute class 0x10b5");
        scanFor(0x10b5, 12);
        banner("read-only data containing the Kepler channel class 0x106f");
        scanFor(0x106f, 12);
    }
}
