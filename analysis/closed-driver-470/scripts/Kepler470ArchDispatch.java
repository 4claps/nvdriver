// Find the 470 kernel module's architecture dispatch.
//
// The 470 driver compares a decoded architecture against `0x100` to select
// the Kepler implementation.  A genuine architecture dispatch compares
// against *several* of the family values (`0x100` Kepler, `0x110` Maxwell1,
// `0x120` Maxwell2, `0x130` Pascal, `0x140`/`0x150` Volta, `0x160` Turing,
// `0x170` Ampere), so this script looks for functions that compare against
// at least three of them.
//
// A function that compares against only `0x100` is not necessarily an
// architecture test, so the result decides whether the "0x100 is the
// architecture" reading holds.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.scalar.Scalar;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.TreeSet;

public class Kepler470ArchDispatch extends GhidraScript {

    private static final int[] FAMILY = {
        0x100, 0x110, 0x120, 0x130, 0x140, 0x150, 0x160, 0x170, 0x180,
    };

    @Override
    public void run() throws Exception {
        List<Function> hits = new ArrayList<>();
        TreeSet<Integer> allSeen = new TreeSet<>();

        for (Function fn : currentProgram.getFunctionManager().getFunctions(true)) {
            TreeSet<Integer> seen = new TreeSet<>();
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
                        long v = ((Scalar) obj).getUnsignedValue();
                        for (int f : FAMILY) {
                            if (v == f) {
                                seen.add(Integer.valueOf(f));
                            }
                        }
                    }
                }
            }
            if (seen.size() >= 3) {
                hits.add(fn);
                allSeen.addAll(seen);
            }
        }

        List<String> names = new ArrayList<>();
        for (Function fn : hits) {
            names.add(fn.getName() + " @ " + fn.getEntryPoint());
        }
        Collections.sort(names);
        println("=== functions comparing against >= 3 architecture-family values ===");
        for (String n : names) {
            println("  " + n);
        }
        println("");
        println("  family values seen module-wide: " + allSeen);

        // For each hit, list which family values it compares against.
        for (Function fn : hits) {
            TreeSet<Integer> seen = new TreeSet<>();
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
                        long v = ((Scalar) obj).getUnsignedValue();
                        for (int f : FAMILY) {
                            if (v == f) {
                                seen.add(Integer.valueOf(f));
                            }
                        }
                    }
                }
            }
            println(String.format("  %-44s %s", fn.getName(), seen));
        }
    }
}
