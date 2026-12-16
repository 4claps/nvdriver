// Print the full class-ID set used by one function of the 470 kernel module.
//
// A function that dispatches on a per-chip class table (e.g. the display
// channel table) compares against every architecture's class ID in one
// place, so dumping one function's class-ID immediates yields the whole
// table.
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

public class Kepler470FunctionClassIds extends GhidraScript {

    private static String roleName(int role) {
        switch (role) {
            case 0x6f: return "channel";
            case 0x70: return "display";
            case 0x71: return "DispSfUser";
            case 0x73: return "DispCapabilities";
            case 0x7a: return "cursor_channel";
            case 0x7b: return "window_imm_channel";
            case 0x7c: return "window_channel";
            case 0x7d: return "core_channel";
            case 0x7e: return "overlay_window_channel";
            case 0x97: return "graphics";
            case 0xb0: return "nvdec";
            case 0xb5: return "copy";
            case 0xb7: return "nvenc";
            case 0xc0: return "compute";
            default: return "role?";
        }
    }

    @Override
    public void run() throws Exception {
        String[] argList = getScriptArgs();
        String target = argList.length > 0 ? argList[0] : "_nv028833rm";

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

        TreeSet<Integer> classes = new TreeSet<>();
        InstructionIterator it = currentProgram.getListing()
                .getInstructions(fn.getBody(), true);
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
                    classes.add(Integer.valueOf((int) v));
                }
            }
        }
        List<Integer> list = new ArrayList<>(classes);
        Collections.sort(list);
        for (Integer c : list) {
            int role = c & 0xff;
            println(String.format("  0x%04x  instance=0x%02x  %s",
                    c, c >> 8, roleName(role)));
        }
    }
}
