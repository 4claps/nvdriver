// Find the 470 kernel module's `PMC_BOOT_0` architecture decode.
//
// The legacy architecture field is built from `PMC_BOOT_0` as
// `(((boot0 >> 3) & 0x20) | ((boot0 >> 24) & 0x1f)) << 4` in the 580
// driver.  This script finds the function in the 470 module that computes
// the same shape -- a shift by 3, an AND with 0x20, a shift by 24, an AND
// with 0x1f, an OR and a shift left by 4 -- and prints its instruction
// stream, so the 470 decode can be read rather than assumed.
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

public class Kepler470Boot0Decode extends GhidraScript {

    private static boolean hasImmediate(Instruction insn, long value) {
        for (int op = 0; op < insn.getNumOperands(); op++) {
            for (Object obj : insn.getOpObjects(op)) {
                if (obj instanceof Scalar && ((Scalar) obj).getUnsignedValue() == value) {
                    return true;
                }
            }
        }
        return false;
    }

    @Override
    public void run() throws Exception {
        List<Function> hits = new ArrayList<>();
        for (Function fn : currentProgram.getFunctionManager().getFunctions(true)) {
            boolean and20 = false;
            boolean and1f = false;
            boolean shr3 = false;
            boolean shr24 = false;
            boolean shl4 = false;
            InstructionIterator it = currentProgram.getListing()
                    .getInstructions(fn.getBody(), true);
            while (it.hasNext()) {
                Instruction insn = it.next();
                String mn = insn.getMnemonicString();
                if (mn.startsWith("AND")) {
                    if (hasImmediate(insn, 0x20)) {
                        and20 = true;
                    }
                    if (hasImmediate(insn, 0x1f)) {
                        and1f = true;
                    }
                }
                if (mn.startsWith("SHR") || mn.startsWith("SAR")) {
                    if (hasImmediate(insn, 3)) {
                        shr3 = true;
                    }
                    if (hasImmediate(insn, 24)) {
                        shr24 = true;
                    }
                }
                if (mn.startsWith("SHL") && hasImmediate(insn, 4)) {
                    shl4 = true;
                }
            }
            if (and20 && and1f && shr3 && shr24 && shl4) {
                hits.add(fn);
            }
        }

        List<String> names = new ArrayList<>();
        for (Function fn : hits) {
            names.add(fn.getName() + " @ " + fn.getEntryPoint());
        }
        Collections.sort(names);
        println("=== functions with the legacy boot0 architecture decode shape ===");
        for (String n : names) {
            println("  " + n);
        }

        for (Function fn : hits) {
            println("");
            println("=== " + fn.getName() + " @ " + fn.getEntryPoint() + " ===");
            int printed = 0;
            InstructionIterator it = currentProgram.getListing()
                    .getInstructions(fn.getBody(), true);
            while (it.hasNext() && printed < 160) {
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
}
