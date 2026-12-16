// Print the 470 UVM's Kepler page-table construction functions.
//
// The 470 UVM carries a dedicated Kepler page-table implementation:
// `make_pde_kepler`, `make_pte_kepler`, `make_sparse_pte_kepler_unsupported`,
// `make_sked_reflected_pte_kepler`, `entry_offset_kepler`,
// `entries_per_index_kepler` and `index_bits_kepler_64`.
//
// This script prints their instruction streams so the exact bit layout of the
// Kepler page-table entries can be read.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;

import java.util.ArrayList;
import java.util.List;

public class Kepler470UvmKeplerPageTables extends GhidraScript {

    private static final String[] TARGETS = {
        "make_pde_kepler",
        "make_pte_kepler",
        "make_sparse_pte_kepler_unsupported",
        "make_sked_reflected_pte_kepler",
        "entry_offset_kepler",
        "entries_per_index_kepler",
        "alloc_4k_kepler",
        "allocation_size_kepler_64",
    };

    @Override
    public void run() throws Exception {
        for (String target : TARGETS) {
            Function fn = null;
            for (Function f : currentProgram.getFunctionManager().getFunctions(true)) {
                if (target.equals(f.getName())) {
                    fn = f;
                    break;
                }
            }
            if (fn == null) {
                println(target + ": not found");
                continue;
            }
            println("=== " + target + " @ " + fn.getEntryPoint() + " ===");
            List<Instruction> body = new ArrayList<>();
            InstructionIterator it = currentProgram.getListing()
                    .getInstructions(fn.getBody(), true);
            while (it.hasNext()) {
                body.add(it.next());
            }
            for (Instruction insn : body) {
                StringBuilder ops = new StringBuilder();
                for (int i = 0; i < insn.getNumOperands(); i++) {
                    if (i > 0) {
                        ops.append(", ");
                    }
                    ops.append(insn.getDefaultOperandRepresentation(i));
                }
                println(String.format("  %s  %-8s %s",
                        insn.getAddress(), insn.getMnemonicString(), ops));
            }
            println("");
        }
    }
}
