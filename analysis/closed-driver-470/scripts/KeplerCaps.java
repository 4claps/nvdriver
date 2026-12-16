// Read the 470 driver's per-chip caps tables, which carry the primary class ids.
//
// Why this matters
// ----------------
// nvdriver's `primary_classes(family, impl)` maps each family to its four
// primary class ids (compute, graphics, channel, copy). For Maxwell1 the 580
// line reports 0xb0c0 / 0xb097 / 0xb06f / 0xb0b5.
//
// The 470 module carries the equivalent as named data blocks:
//   s__getHostCaps_01ec0688    s__getFbCaps_01edba48
//   s__getFifoCaps_01ede390     s_dispGetCaps_NV5070Class_01ed75c0
//
// The class ids are the 16-bit values in those blocks. This script dumps each
// one, so the Kepler quadruple comes from the oracle.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerCaps.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Data;
import ghidra.program.model.listing.DataIterator;
import java.util.*;

public class KeplerCaps extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /** Dump a named data block as 16-bit values. */
    private void dumpBlock(String label, int maxValues) {
        DataIterator it = currentProgram.getListing().getDefinedData(true);
        while (it.hasNext()) {
            Data d = it.next();
            if (!label.equals(d.getLabel())) continue;
            Address a = d.getAddress();
            int len = (int) d.getLength();
            println(String.format("  %s  @%s  len=%d", label, a, len));
            StringBuilder line = new StringBuilder("      ");
            int n = 0;
            for (int off = 0; off + 1 < len && n < maxValues; off += 2) {
                try {
                    long v = currentProgram.getMemory().getShort(a.add(off)) & 0xffffL;
                    line.append(String.format("%04x ", v));
                    if (++n % 16 == 0) { println(line.toString()); line.setLength(0); }
                } catch (Exception e) {
                    break;
                }
            }
            if (n % 16 != 0 && n > 0) println(line.toString());
            return;
        }
        println("  (not found: " + label + ")");
    }

    @Override
    public void run() throws Exception {
        banner("470 caps blocks (class ids as 16-bit values)");
        // Discover the exact labels first: they carry a trailing address.
        DataIterator it = currentProgram.getListing().getDefinedData(true);
        List<String> labels = new ArrayList<>();
        while (it.hasNext()) {
            Data d = it.next();
            String n = d.getLabel();
            if (n == null) continue;
            if (n.contains("getHostCaps") || n.contains("getFifoCaps") ||
                n.contains("getFbCaps") || n.contains("dispGetCaps") ||
                n.contains("getPfbCaps") || n.contains("HostCaps") ||
                n.contains("FifoCaps")) {
                labels.add(n);
            }
        }
        for (String l : labels) {
            dumpBlock(l, 128);
        }
    }
}
