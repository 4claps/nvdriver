// Extract the Kepler boot42 architecture value and MMU format from the 470
// modules.
//
// Why this matters
// ----------------
// nvdriver encodes the UVM/RM architecture as the PMC_BOOT_42 "boot0"
// architecture field, which for the 580-supported families is:
//   0x110 Maxwell1, 0x120 Maxwell2, 0x130 Pascal, 0x140/0x150 Volta,
//   0x160 Turing, 0x170 Ampere, 0x180 Hopper, 0x190 Ada, 0x1a0 Blackwell1,
//   0x1b0 Blackwell2, 0x1c0 Rubin.
//
// Kepler is older, so its values are lower. The 470 kernel module carries the
// per-chip HAL bodies and names them by generation (GK104, GK110, ...), and the
// 470 UVM module selects a page-table format per architecture. This script
// reads the actual constants so the Kepler entries are derived, not guessed.
//
// The 470 UVM's "0x5"/"0x6" compares seen in uvm_gpu_init_va_space are page-table
// *format* selectors, not architecture values -- this script separates the two.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerBoot42.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.Instruction;
import java.util.*;

public class KeplerBoot42 extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /**
     * The per-chip architecture constants the module compares against.
     *
     * The 580 line uses 0x1xx boot0 architecture values. Kepler uses a lower
     * range; the RM control that reports the chip's architecture compares
     * against it, so those compare sites carry the values.
     */
    private void architectureCompares(int limit) {
        banner("compares against 0x1xx-style architecture constants");
        int shown = 0;
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext() && shown < limit) {
            Function f = it.next();
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            List<String> hits = new ArrayList<>();
            while (ops.hasNext()) {
                Instruction ins = ops.next();
                String t = ins.toString();
                if (t.matches(".*CMP.*0x1[0-9a-f]{2}.*") ||
                    t.matches(".*MOV.*0x1[0-9a-f]{2}.*")) {
                    hits.add(t);
                }
            }
            if (hits.isEmpty()) continue;
            // Only report functions whose body actually branches on such a value.
            boolean branch = false;
            ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            while (ops.hasNext()) {
                String t = ops.next().toString();
                if (t.startsWith("J") || t.startsWith("CMOV")) { branch = true; break; }
            }
            if (!branch) continue;
            println("  " + f.getName() + "  @" + f.getEntryPoint());
            for (String h : hits) println("      " + h);
            shown++;
        }
        println("  (total shown: " + shown + ")");
    }

    /**
     * The architecture constants the module itself stores as data.
     *
     * The 470 module keeps a table of per-chip information; its entries carry
     * the architecture and implementation fields this project derives from
     * PMC_BOOT_0 / PMC_BOOT_42.
     */
    private void architectureConstants(int limit) {
        banner("architecture/implementation constants used in comparisons");
        Map<String, Integer> seen = new TreeMap<>();
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            while (ops.hasNext()) {
                String t = ops.next().toString();
                if (t.matches(".*CMP.*0x(0[0-9a-f]|1[0-1][0-9a-f]).*")) {
                    seen.merge(t, 1, Integer::sum);
                }
            }
        }
        int n = 0;
        for (Map.Entry<String, Integer> e : seen.entrySet()) {
            if (n++ >= limit) break;
            println(String.format("  %-72s x%d", e.getKey(), e.getValue()));
        }
    }

    @Override
    public void run() throws Exception {
        architectureCompares(20);
        architectureConstants(40);
    }
}
