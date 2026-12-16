// Decompile the UVM page-table format selection and the page-table allocator.
//
// Why this matters
// ----------------
// nvdriver's ArchFamily::mmu_format() is an exhaustive match over the families
// the 580 driver supports and has no Kepler arm. Adding a Kepler family forces
// a decision on which page-table format Kepler uses.
//
// The project's own history names the formats: Maxwell and Pascal use "MMU v1"
// (2-level, 40-bit), Hopper and newer use "MMU v3". Kepler is older than
// Maxwell, so it cannot be assumed to be v1 -- its MMU predates the v1 encoding
// that #643 implemented for Maxwell.
//
// The kernel module only carries UVM *interface stubs*; the page-table
// implementation lives in the separate nvidia-uvm.ko. So this script targets
// that module and reads the constants that encode page size and table shape.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia-uvm.ko -script KeplerUvmShape.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;
import java.util.*;

public class KeplerUvmShape extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /** Page-table and VA-space functions in the UVM module. */
    private void pageTableFunctions(int limit, int headInsn) {
        banner("UVM page-table construction functions");
        int shown = 0;
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext() && shown < limit) {
            Function f = it.next();
            String n = f.getName();
            String low = n.toLowerCase();
            if (!(low.contains("page_table") || low.contains("ptable") ||
                  low.contains("gpuva") || low.contains("va_space") ||
                  low.contains("big_page"))) {
                continue;
            }
            println("  " + n + "  @" + f.getEntryPoint() +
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
     * The page sizes the UVM module encodes.
     *
     * NVIDIA's page-table encodings use distinct shift/size constants per
     * format, so collecting the immediates used in page-table code identifies
     * which set the 470 driver uses.
     */
    private void pageSizeConstants(int limit) {
        banner("page-size / table-shape immediates in UVM page-table code");
        Map<String, Integer> seen = new TreeMap<>();
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            String low = f.getName().toLowerCase();
            if (!(low.contains("page_table") || low.contains("ptable") ||
                  low.contains("gpuva") || low.contains("va_space") ||
                  low.contains("big_page"))) {
                continue;
            }
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            while (ops.hasNext()) {
                String t = ops.next().toString();
                if (t.matches(".*(SHL|SHR|AND|OR|MOV|IMUL).*0x[0-9a-f]{4,}.*")) {
                    seen.merge(t, 1, Integer::sum);
                }
            }
        }
        for (Map.Entry<String, Integer> e : seen.entrySet()) {
            println(String.format("  %-72s x%d", e.getKey(), e.getValue()));
        }
    }

    /**
     * The immediate constants that select the page-table format.
     *
     * The UVM module picks a page-table format per architecture. The selector
     * compares the GPU's architecture against small constants; listing every
     * small compare in the VA-space setup path shows the architecture values
     * the 470 driver knows about.
     */
    private void archSelectors(int limit) {
        banner("architecture selectors in VA-space setup");
        String[] targets = { "uvm_gpu_init_va_space", "uvm_gpu_set_page_table",
                             "uvm_init_gpu_va_space", "uvm_gpu_init_range_groups",
                             "uvm_range_group_init", "uvm_gpu_init" };
        int shown = 0;
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext() && shown < limit) {
            Function f = it.next();
            String n = f.getName();
            boolean hit = false;
            for (String t : targets) {
                if (n.equals(t) || n.startsWith(t)) { hit = true; break; }
            }
            if (!hit) continue;
            println("  " + n + "  @" + f.getEntryPoint() +
                    "  size=" + f.getBody().getNumAddresses());
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            while (ops.hasNext()) {
                Instruction ins = ops.next();
                String t = ins.toString();
                if (t.matches(".*CMP.*0x[0-9a-f]{1,3}.*") || t.matches(".*MOV.*0x[0-9a-f]{1,3}.*")) {
                    println("      " + ins);
                }
            }
            shown++;
        }
        println("  (total shown: " + shown + ")");
    }

    @Override
    public void run() throws Exception {
        pageTableFunctions(6, 24);
        pageSizeConstants(50);
        archSelectors(8);
    }
}
