// Print the 470 UVM's Kepler MMU geometry constants.
//
// The 470 UVM module carries a dedicated Kepler page-table implementation:
// `entry_size_kepler`, `entry_offset_kepler`, `entries_per_index_kepler`,
// `index_bits_kepler_64`, `index_bits_kepler_128`, `page_table_depth_kepler`
// and `num_va_bits_kepler`.  This script prints the instruction stream of
// each so the constants are read, not inferred.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;

import java.util.ArrayList;
import java.util.List;

public class Kepler470UvmKeplerGeometry extends GhidraScript {

    private static final String[] TARGETS = {
        "entry_size_kepler",
        "entry_offset_kepler",
        "entries_per_index_kepler",
        "index_bits_kepler_64",
        "index_bits_kepler_128",
        "page_table_depth_kepler",
        "num_va_bits_kepler",
        "page_sizes_kepler_64",
        "page_sizes_kepler_128",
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
