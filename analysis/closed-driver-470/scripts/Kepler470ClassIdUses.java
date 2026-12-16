// Print every instruction in the 470 kernel module that uses a given class ID.
//
// Usage: Kepler470ClassIdUses <class-id-hex> [--all]
//
// With --all, every use is printed.  Without it, only the uses inside
// functions whose name is printed, so the caller can pick the interesting one.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.scalar.Scalar;

import java.util.ArrayList;
import java.util.List;
import java.util.TreeSet;

public class Kepler470ClassIdUses extends GhidraScript {

    @Override
    public void run() throws Exception {
        String[] argList = getScriptArgs();
        int wanted = Integer.parseInt(argList[0], 16);

        List<String> lines = new ArrayList<>();
        TreeSet<String> functions = new TreeSet<>();
        InstructionIterator it = currentProgram.getListing().getInstructions(true);
        while (it.hasNext()) {
            Instruction insn = it.next();
            for (int op = 0; op < insn.getNumOperands(); op++) {
                for (Object obj : insn.getOpObjects(op)) {
                    if (!(obj instanceof Scalar)) {
                        continue;
                    }
                    long v = ((Scalar) obj).getUnsignedValue();
                    if (v != wanted) {
                        continue;
                    }
                    Function fn = currentProgram.getFunctionManager()
                            .getFunctionContaining(insn.getAddress());
                    String fname = fn == null ? "<no-fn>" : fn.getName();
                    functions.add(fname);
                    lines.add(String.format("  0x%04x  %-44s @ %s  %s %s",
                            wanted, fname, insn.getAddress(),
                            insn.getMnemonicString(),
                            insn.getDefaultOperandRepresentation(
                                    Math.max(0, insn.getNumOperands() - 1))));
                }
            }
        }
        println("=== uses of 0x" + Integer.toHexString(wanted) + " ===");
        for (String l : lines) {
            println(l);
        }
        println("");
        println("  functions: " + String.join(", ", functions));
    }
}
