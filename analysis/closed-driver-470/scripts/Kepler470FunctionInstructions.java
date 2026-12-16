// Print the instruction stream of one function in the 470 kernel module.
//
// The decompiler's output is convenient but lossy; the raw instructions show
// the exact compare chain, which is what identifies which chip instance maps
// to which class.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;

public class Kepler470FunctionInstructions extends GhidraScript {

    @Override
    public void run() throws Exception {
        String[] argList = getScriptArgs();
        String target = argList.length > 0 ? argList[0] : "_nv028841rm";
        int limit = argList.length > 1 ? Integer.parseInt(argList[1]) : 400;

        Function fn = null;
        for (Function f : currentProgram.getFunctionManager().getFunctions(true)) {
            if (target.equals(f.getName())) {
                fn = f;
                break;
            }
        }
        if (fn == null) {
            println(target + ": not found");
            return;
        }
        println("=== " + target + " @ " + fn.getEntryPoint() + " ===");
        int count = 0;
        InstructionIterator it = currentProgram.getListing()
                .getInstructions(fn.getBody(), true);
        while (it.hasNext() && count < limit) {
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
            count++;
        }
    }
}
