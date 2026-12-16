// Extract the Kepler UVM page-table geometry from the 470 nvidia-uvm module.
//
// What this settles
// -----------------
// nvdriver's MmuFormat has three variants today: Ver1 (Maxwell/Pascal),
// Ver2 (Pascal..Ada) and Ver3 (Hopper+). Maxwell's "MMU v1" page tables were
// implemented for #643. Kepler has its own, different encoding: the 470 UVM
// module carries per-architecture page-table functions with Kepler-specific
// names:
//
//   entry_offset_kepler        entry_size_kepler
//   entries_per_index_kepler   index_bits_kepler_64 / index_bits_kepler_128
//   alloc_4k_kepler           alloc_64k_memory_kepler / alloc_128k_memory_kepler
//   allocation_size_kepler_64 / allocation_size_kepler_128
//   page_sizes_kepler_64 / page_sizes_kepler_128
//
// Pascal has the same shape (entry_offset_pascal, index_bits_pascal, ...), so the
// naming convention is per-architecture and Kepler is a distinct case.
//
// This script decompiles those functions so the geometry constants -- entry
// size, index bits, page size -- come from the oracle.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia-uvm.ko -script KeplerPageGeom.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.Instruction;
import java.util.*;

public class KeplerPageGeom extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /** Decompile one function fully. */
    private void dump(String name) {
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            if (!f.getName().equals(name)) continue;
            println("  " + name + "  @" + f.getEntryPoint() +
                    "  size=" + f.getBody().getNumAddresses());
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            int k = 0;
            while (ops.hasNext() && k < 40) {
                println("      " + ops.next());
                k++;
            }
            return;
        }
        println("  (not found: " + name + ")");
    }

    /**
     * The constants used by the Kepler page-table functions.
     *
     * The geometry (entry size in bytes, index bits, page size in bytes) is
     * expressed as immediates in these functions.
     */
    private void keplerConstants(int limit) {
        banner("immediates in Kepler page-table functions");
        String[] names = {
            "entry_offset_kepler", "entry_size_kepler", "entries_per_index_kepler",
            "index_bits_kepler_64", "index_bits_kepler_128",
            "allocation_size_kepler_64", "allocation_size_kepler_128",
            "alloc_4k_kepler", "alloc_64k_memory_kepler", "alloc_128k_memory_kepler",
            "page_sizes_kepler_64", "page_sizes_kepler_128",
        };
        Map<String, Integer> seen = new TreeMap<>();
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            boolean hit = false;
            for (String n : names) {
                if (f.getName().contains(n)) { hit = true; break; }
            }
            if (!hit) continue;
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            while (ops.hasNext()) {
                String t = ops.next().toString();
                if (t.matches(".*(MOV|SHL|SHR|AND|OR|IMUL|CMP).*0x[0-9a-f]{1,5}.*")) {
                    seen.merge(f.getName() + "  |  " + t, 1, Integer::sum);
                }
            }
        }
        int n = 0;
        for (Map.Entry<String, Integer> e : seen.entrySet()) {
            if (n++ >= limit) break;
            println("  " + e.getKey());
        }
    }

    /** The Pascal counterparts, for contrast. */
    private void pascalContrast() {
        banner("Pascal page-table constants (contrast)");
        String[] names = {
            "entry_offset_pascal", "entry_size_pascal", "entries_per_index_pascal",
            "index_bits_pascal",
        };
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            boolean hit = false;
            for (String n : names) {
                if (f.getName().contains(n)) { hit = true; break; }
            }
            if (!hit) continue;
            println("  " + f.getName() + "  @" + f.getEntryPoint());
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            int k = 0;
            while (ops.hasNext() && k < 20) {
                println("      " + ops.next());
                k++;
            }
        }
    }

    @Override
    public void run() throws Exception {
        for (String n : new String[] { "entry_size_kepler", "entry_offset_kepler",
                                       "index_bits_kepler_64", "index_bits_kepler_128",
                                       "entries_per_index_kepler" }) {
            dump(n);
        }
        keplerConstants(50);
        pascalContrast();
    }
}
