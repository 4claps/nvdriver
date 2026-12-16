// Decompile the per-architecture HAL entry points of the 470 kernel module.
//
// `_nv036857rm` stores one function pointer per architecture at
// `base + 0x100` (Kepler), `+0x110` (Maxwell1), ... `+0x180` (Ada).  Those
// functions are the per-architecture HAL entry points.
//
// This script decompiles the Kepler one and its Maxwell neighbour, so the
// Kepler entry point can be read and compared against the generation it
// replaces.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileResults;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Function;

public class Kepler470HalEntryPoints extends GhidraScript {

    private static final long[] TARGETS = {
        0x851f10L,  // Kepler   (arch 0x100)
        0x84b480L,  // Maxwell1 (arch 0x110)
        0x84f740L,  // Maxwell2 (arch 0x120)
        0x851d60L,  // Pascal   (arch 0x130)
        0x85d380L,  // Volta    (arch 0x140)
        0x84b520L,  // Volta    (arch 0x150, GV11B)
        0x85d630L,  // Turing   (arch 0x160)
        0x84e1d0L,  // Ampere   (arch 0x170)
        0x84f570L,  // Ada      (arch 0x180)
    };

    private static final int[] ARCH = {
        0x100, 0x110, 0x120, 0x130, 0x140, 0x150, 0x160, 0x170, 0x180,
    };

    @Override
    public void run() throws Exception {
        DecompInterface decomp = new DecompInterface();
        decomp.openProgram(currentProgram);

        println("=== per-architecture HAL entry points ===");
        for (int i = 0; i < TARGETS.length; i++) {
            Address addr = currentProgram.getAddressFactory()
                    .getDefaultAddressSpace().getAddress(TARGETS[i]);
            Function fn = currentProgram.getFunctionManager()
                    .getFunctionAt(addr);
            if (fn == null) {
                fn = currentProgram.getFunctionManager()
                        .getFunctionContaining(addr);
            }
            String name = fn == null ? "<no function>" : fn.getName();
            // The first argument-size store is the chip HAL object's size.
            long size = -1;
            if (fn != null) {
                ghidra.program.model.listing.InstructionIterator it =
                        currentProgram.getListing().getInstructions(fn.getBody(), true);
                while (it.hasNext()) {
                    ghidra.program.model.listing.Instruction insn = it.next();
                    String text = insn.getDefaultOperandRepresentation(1);
                    if (insn.getMnemonicString().startsWith("MOV")
                            && text.startsWith("0x")) {
                        try {
                            size = Long.parseLong(text.substring(2), 16);
                            break;
                        } catch (Exception e) {
                            // keep looking
                        }
                    }
                }
            }
            println(String.format("  arch 0x%03x  entry 0x%x  %-16s  hal object size 0x%x",
                    ARCH[i], TARGETS[i], name, size));
        }

        for (long target : TARGETS) {
            Address addr = currentProgram.getAddressFactory()
                    .getDefaultAddressSpace().getAddress(target);
            Function fn = currentProgram.getFunctionManager()
                    .getFunctionAt(addr);
            if (fn == null) {
                fn = currentProgram.getFunctionManager()
                        .getFunctionContaining(addr);
            }
            if (fn == null) {
                continue;
            }
            println("");
            println("=== 0x" + Long.toHexString(target) + " : " + fn.getName() + " ===");
            DecompileResults res = decomp.decompileFunction(fn, 180, monitor);
            if (res != null && res.decompileCompleted()) {
                println(res.getDecompiledFunction().getC());
            } else {
                println("  decompile failed: "
                        + (res == null ? "null" : res.getErrorMessage()));
            }
        }
        decomp.dispose();
    }
}
