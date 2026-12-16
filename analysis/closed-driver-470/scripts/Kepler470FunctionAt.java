// Print one function's instruction stream by address.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;

public class Kepler470FunctionAt extends GhidraScript {

    @Override
    public void run() throws Exception {
        String[] argList = getScriptArgs();
        long target = Long.parseLong(argList[0], 16);
        int limit = argList.length > 1 ? Integer.parseInt(argList[1]) : 80;

        Address start = currentProgram.getAddressFactory()
                .getDefaultAddressSpace().getAddress(target);
        println("=== instructions at " + start + " ===");
        int printed = 0;
        InstructionIterator it = currentProgram.getListing()
                .getInstructions(start, true);
        while (it.hasNext() && printed < limit) {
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
