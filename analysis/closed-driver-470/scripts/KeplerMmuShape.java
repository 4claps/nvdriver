// Determine the Kepler MMU/page-table format and architecture constants from
// the 470 module.
//
// Why this matters
// ----------------
// nvdriver's ArchFamily::mmu_format() is an exhaustive match over the families
// the 580 driver supports, and it currently has no Kepler arm. Adding a Kepler
// family therefore forces a decision on which page-table format Kepler uses.
//
// The project's own history names the formats: Maxwell and Pascal use "MMU v1"
// (2-level, 40-bit), Hopper and newer use "MMU v3". Kepler is older than
// Maxwell, so it cannot be v1 without evidence -- its MMU predates the v1
// encoding that #643 implemented for Maxwell.
//
// The 470 module carries the authority. Its page-table construction lives in
// the UVM path, so this script looks for the page-size and page-table-shape
// constants in the functions that build them.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerMmuShape.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;
import java.util.*;

public class KeplerMmuShape extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /**
     * Symbols whose name mentions the UVM page-table machinery. The 470
     * module names its UVM symbols after the source file they came from
     * (uvm_*.c), so the file name is visible in the symbol.
     */
    private void uvmSymbols(int limit) {
        banner("UVM page-table symbols");
        int n = 0;
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext() && n < limit) {
            Symbol sym = it.next();
            String name = sym.getName();
            String low = name.toLowerCase();
            if (low.contains("uvm") &&
                (low.contains("page") || low.contains("ptable") || low.contains("pt_") ||
                 low.contains("gpuva") || low.contains("va_space") || low.contains("flush"))) {
                println(String.format("  %-72s %s", name, sym.getAddress()));
                n++;
            }
        }
        println("  (total shown: " + n + ")");
    }

    /**
     * Functions in the UVM page-table path, with their first instructions, so
     * the immediate constants that encode page size and table shape are
     * visible.
     */
    private void pageTableFunctions(int limit, int headInsn) {
        banner("UVM page-table construction functions");
        int shown = 0;
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext() && shown < limit) {
            Function f = it.next();
            String low = f.getName().toLowerCase();
            if (!low.contains("uvm")) continue;
            if (!(low.contains("page") || low.contains("ptable") ||
                  low.contains("gpuva") || low.contains("va_space"))) {
                continue;
            }
            println("  " + f.getName() + "  @" + f.getEntryPoint() +
                    "  size=" + f.getBody().getNumAddresses());
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            int k = 0;
            while (ops.hasNext() && k < headInsn) {
                println("      " + ops.next());
                k++;
            }
            shown++;
        }
        println("  (total shown: " + shown + ")");
    }

    /**
     * The page sizes the module encodes. NVIDIA's page-table encodings use
     * distinct shift/size constants per format; collecting the small
     * immediates near UVM page-table code is a fast way to see which set the
     * 470 driver uses.
     */
    private void pageSizeConstants(int limit) {
        banner("page-size / table-shape immediates in UVM page-table code");
        Map<String, Integer> seen = new TreeMap<>();
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            String low = f.getName().toLowerCase();
            if (!low.contains("uvm")) continue;
            if (!(low.contains("page") || low.contains("ptable") ||
                  low.contains("gpuva") || low.contains("va_space"))) {
                continue;
            }
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            while (ops.hasNext() && seen.size() < limit) {
                String t = ops.next().toString();
                if (t.matches(".*(SHL|SHR|AND|OR|MOV).*0x[0-9a-f]{5,}.*")) {
                    seen.merge(t, 1, Integer::sum);
                }
            }
        }
        for (Map.Entry<String, Integer> e : seen.entrySet()) {
            println(String.format("  %-72s x%d", e.getKey(), e.getValue()));
        }
    }

    @Override
    public void run() throws Exception {
        uvmSymbols(80);
        pageTableFunctions(6, 16);
        pageSizeConstants(40);
    }
}
