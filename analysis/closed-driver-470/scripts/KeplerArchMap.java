// Locate the 470 module's boot-id / architecture decode and the per-chip
// HAL slot table.
//
// nvdriver's chip_arch.rs decodes the 6-bit PMC_BOOT_42 architecture field:
//   0x0e GK10x, 0x0f GK11x, 0x10 GK20x, 0x11 Maxwell1, 0x12 Maxwell2,
//   0x13 Pascal, 0x14/0x15 Volta, 0x16 Turing, ...
//
// The 580 oracle only reaches 0x11 upwards, so the three Kepler values have to
// come from the 470 module.
//
// The 470 module names one RM class implementation per architecture family.
// The families it names give the architecture enum; the RM class objects it
// constructs give the per-chip slot table.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerArchMap.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;
import java.util.*;

public class KeplerArchMap extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /**
     * The 470 module names one RM class implementation per architecture
     * family. Listing the distinct families gives the architecture enum.
     */
    private void architectureFamilies() {
        banner("architecture families named by the 470 module");
        String[] fams = { "GK10", "GK11", "GK20", "GM10", "GM20", "GF10",
                          "GP10", "GP11", "GV10", "GV11" };
        Map<String, Integer> counts = new TreeMap<>();
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext()) {
            String name = it.next().getName();
            for (String f : fams) {
                if (name.contains(f)) { counts.merge(f, 1, Integer::sum); break; }
            }
        }
        for (Map.Entry<String, Integer> e : counts.entrySet()) {
            println(String.format("  %-8s %d symbols", e.getKey(), e.getValue()));
        }
    }

    /**
     * Dump the first instructions of the RM class construction entry points,
     * which is where the per-chip HAL slot is selected.
     */
    private void constructHal(int count) {
        banner("RM class construct/Hal entry points");
        int shown = 0;
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext() && shown < count) {
            Function f = it.next();
            String n = f.getName();
            if (!(n.contains("ConstructHal") || n.contains("HalData") ||
                  n.contains("SelectHal") || n.contains("HalSelect"))) {
                continue;
            }
            println("  " + n + "  @" + f.getEntryPoint() +
                    "  size=" + f.getBody().getNumAddresses());
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            int k = 0;
            while (ops.hasNext() && k < 12) {
                println("      " + ops.next());
                k++;
            }
            shown++;
        }
        println("  (total shown: " + shown + ")");
    }

    /**
     * Candidate HAL slot tables: small initialised data blocks.
     *
     * The 470 module's per-chip HAL slot table is a read-only array of small
     * integers indexed by chip id. Listing the small read-only data blocks
     * narrows down which one it is.
     */
    private void slotTables(int limit) {
        banner("candidate HAL slot tables (small read-only data blocks)");
        int shown = 0;
        // Memory.getBlocks() returns an array in this Ghidra version.
        ghidra.program.model.mem.MemoryBlock[] blocks =
            currentProgram.getMemory().getBlocks();
        for (ghidra.program.model.mem.MemoryBlock b : blocks) {
            if (shown >= limit) break;
            if (!b.isInitialized()) continue;
            long size = b.getSize();
            if (size < 16 || size > 65536) continue;
            boolean ro = !b.isWrite();
            println(String.format("  block %-20s size=%d init=%s ro=%s",
                    b.getName(), size, b.isInitialized(), ro));
            shown++;
        }
        println("  (total shown: " + shown + ")");
    }

    @Override
    public void run() throws Exception {
        architectureFamilies();
        constructHal(6);
        slotTables(30);
    }
}
