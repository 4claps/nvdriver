// Find and print the 470 kernel module's architecture decode.
//
// The 470 driver compares a decoded architecture against `0x100` in 23
// sites to select the Kepler implementation.  This script finds every
// function that compares against `0x100`, ranks them by the number of such
// compares, and prints the instruction stream of the top one, so the exact
// bit layout of the decode can be read rather than inferred.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.scalar.Scalar;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class Kepler470ArchDecodeSites extends GhidraScript {

    @Override
    public void run() throws Exception {
        List<Function> hits = new ArrayList<>();
        Map<String, Integer> counts = new HashMap<>();

        for (Function fn : currentProgram.getFunctionManager().getFunctions(true)) {
            int comparesArch = 0;
            InstructionIterator it = currentProgram.getListing()
                    .getInstructions(fn.getBody(), true);
            while (it.hasNext()) {
                Instruction insn = it.next();
                if (!insn.getMnemonicString().startsWith("CMP")) {
                    continue;
                }
                for (int op = 0; op < insn.getNumOperands(); op++) {
                    for (Object obj : insn.getOpObjects(op)) {
                        if (!(obj instanceof Scalar)) {
                            continue;
                        }
                        if (((Scalar) obj).getUnsignedValue() == 0x100) {
                            comparesArch++;
                        }
                    }
                }
            }
            if (comparesArch > 0) {
                hits.add(fn);
                counts.put(fn.getName(), Integer.valueOf(comparesArch));
            }
        }

        List<String> names = new ArrayList<>();
        for (Function fn : hits) {
            names.add(fn.getName() + " @ " + fn.getEntryPoint()
                    + "  (" + counts.get(fn.getName()) + " compares)");
        }
        Collections.sort(names);
        println("=== functions comparing against the architecture value 0x100 ===");
        for (String n : names) {
            println("  " + n);
        }

        // The function with the most such compares is the architecture
        // dispatch; print it so the decode's bit layout is readable.
        Function best = null;
        int bestCount = 0;
        for (Function fn : hits) {
            int c = counts.get(fn.getName()).intValue();
            if (c > bestCount) {
                bestCount = c;
                best = fn;
            }
        }
        if (best == null) {
            return;
        }
        println("");
        println("=== " + best.getName() + " @ " + best.getEntryPoint()
                + " (" + bestCount + " compares) ===");
        int printed = 0;
        InstructionIterator it = currentProgram.getListing()
                .getInstructions(best.getBody(), true);
        while (it.hasNext() && printed < 260) {
            Instruction insn = it.next();
            StringBuilder ops = new StringBuilder();
            for (int i = 0; i < insn.getNumOperands(); i++) {
                if (i > 0) {
                    ops.append(", ");
                }
                ops.append(insn.getDefaultOperandRepresentation(i));
            }
            println(String.format("  %s  %-8s %s",
                    insn.getAddress(), insn.getMnemonicString(), ops));
            printed++;
        }
    }
}
