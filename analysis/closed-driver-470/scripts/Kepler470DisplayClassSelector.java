// Find the 470 kernel module's chip -> display-class selection.
//
// The 470 driver names six display classes (`0x9170`, `0x9270`, `0x9470`,
// `0x9570`, `0x9770`, `0x9870`) and selects one per chip.  This script finds
// the function that both names a display class and compares an architecture
// value, then prints its instruction stream, so the chip -> class mapping can
// be read directly instead of inferred from the class-ID ordering.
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

public class Kepler470DisplayClassSelector extends GhidraScript {

    private static final int[] DISPLAY_CLASSES = {
        0x9170, 0x9270, 0x9470, 0x9570, 0x9770, 0x9870,
    };

    @Override
    public void run() throws Exception {
        List<Function> candidates = new ArrayList<>();
        for (Function fn : currentProgram.getFunctionManager().getFunctions(true)) {
            TreeSet<Integer> displays = new TreeSet<>();
            boolean hasArchCompare = false;
            InstructionIterator it = currentProgram.getListing()
                    .getInstructions(fn.getBody(), true);
            while (it.hasNext()) {
                Instruction insn = it.next();
                boolean isCmp = insn.getMnemonicString().startsWith("CMP");
                for (int op = 0; op < insn.getNumOperands(); op++) {
                    for (Object obj : insn.getOpObjects(op)) {
                        if (!(obj instanceof Scalar)) {
                            continue;
                        }
                        long v = ((Scalar) obj).getUnsignedValue();
                        for (int d : DISPLAY_CLASSES) {
                            if (v == d) {
                                displays.add(Integer.valueOf(d));
                            }
                        }
                        // An architecture compare: a 9-bit value in the
                        // 0x100..0x1ff range (the boot0 architecture field).
                        if (isCmp && v >= 0x100L && v <= 0x1ffL) {
                            hasArchCompare = true;
                        }
                    }
                }
            }
            if (displays.size() >= 2 && hasArchCompare) {
                candidates.add(fn);
            }
        }

        List<String> names = new ArrayList<>();
        for (Function fn : candidates) {
            names.add(fn.getName() + " @ " + fn.getEntryPoint());
        }
        Collections.sort(names);
        println("=== functions comparing an architecture value and naming >=2 display classes ===");
        for (String n : names) {
            println("  " + n);
        }

        // Print the first candidate's stream.
        if (candidates.isEmpty()) {
            println("  none found");
            return;
        }
        Function fn = candidates.get(0);
        println("");
        println("=== " + fn.getName() + " @ " + fn.getEntryPoint() + " ===");
        int count = 0;
        InstructionIterator it = currentProgram.getListing()
                .getInstructions(fn.getBody(), true);
        while (it.hasNext() && count < 500) {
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
