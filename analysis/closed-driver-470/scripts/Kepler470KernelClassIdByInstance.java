// Print every instruction in the 470 kernel module that uses a class ID
// belonging to one chip instance.
//
// The class-ID role byte is stable across driver generations (0x6f channel,
// 0x97 graphics, 0xb5 copy, 0xc0 compute) and the high byte selects the chip
// instance.  Filtering on the high byte isolates one chip family's class IDs
// out of a 38,640-symbol module, so the full quad for a family can be read
// off with its function context.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.scalar.Scalar;

public class Kepler470KernelClassIdByInstance extends GhidraScript {

    private static final int[] ROLE_BYTES = {0x6f, 0x97, 0xb5, 0xc0};

    private static String roleName(int role) {
        switch (role) {
            case 0x6f: return "channel";
            case 0x97: return "graphics";
            case 0xb5: return "copy";
            case 0xc0: return "compute";
            default: return "role?";
        }
    }

    @Override
    public void run() throws Exception {
        String[] argList = getScriptArgs();
        int instance = argList.length > 0 ? Integer.parseInt(argList[0], 16) : 0xa0;

        println("=== class IDs with instance byte 0x" + Integer.toHexString(instance) + " ===");
        InstructionIterator it = currentProgram.getListing().getInstructions(true);
        while (it.hasNext()) {
            Instruction insn = it.next();
            for (int op = 0; op < insn.getNumOperands(); op++) {
                for (Object obj : insn.getOpObjects(op)) {
                    if (!(obj instanceof Scalar)) {
                        continue;
                    }
                    long v = ((Scalar) obj).getUnsignedValue();
                    if (v > 0xffffL) {
                        continue;
                    }
                    int role = (int) (v & 0xff);
                    boolean roleOk = false;
                    for (int r : ROLE_BYTES) {
                        if (r == role) {
                            roleOk = true;
                            break;
                        }
                    }
                    if (!roleOk || (int) ((v >> 8) & 0xff) != instance) {
                        continue;
                    }
                    Function fn = currentProgram.getFunctionManager()
                            .getFunctionContaining(insn.getAddress());
                    String fname = fn == null ? "<no-fn>" : fn.getName();
                    println(String.format("  0x%04x  %-9s  %-44s @ %s",
                            v, roleName(role), fname, insn.getAddress()));
                }
            }
        }
    }
}
