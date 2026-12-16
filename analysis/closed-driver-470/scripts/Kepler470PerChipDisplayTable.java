// Print the 470 kernel module's per-chip display-class table.
//
// `_nv015167rm` names 80 display classes, one pair per chip implementation
// (`display` + `core_channel`).  This script prints the function's raw
// instruction stream around the table accesses so the table's layout and the
// chip-id -> class mapping can be read directly.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;

public class Kepler470PerChipDisplayTable extends GhidraScript {

    @Override
    public void run() throws Exception {
        String[] argList = getScriptArgs();
        String target = argList.length > 0 ? argList[0] : "_nv015167rm";
        int limit = argList.length > 1 ? Integer.parseInt(argList[1]) : 600;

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
