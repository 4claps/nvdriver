// Print every instruction in the 470 kernel module that uses a class ID
// whose low byte is one of the requested role bytes.
//
// RM class IDs are 16-bit: the low byte is the engine role and the high byte
// is the chip instance.  The 580 driver uses these role bytes:
//
//   0x70 display, 0x71 DispSfUser, 0x73 DispCapabilities,
//   0x7a cursor channel, 0x7b window-imm channel,
//   0x7c window/base channel, 0x7d core channel, 0x7e overlay/window channel,
//   0xb0 NVDEC, 0xb7 NVENC
//
// Filtering on the role byte groups the class IDs by chip instance, so one
// pass over the module lists every architecture's display and media classes.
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
import java.util.TreeMap;
import java.util.TreeSet;

public class Kepler470KernelClassIdByRole extends GhidraScript {

    private static String roleName(int role) {
        switch (role) {
            case 0x70: return "display";
            case 0x71: return "DispSfUser";
            case 0x73: return "DispCapabilities";
            case 0x7a: return "cursor_channel";
            case 0x7b: return "window_imm_channel";
            case 0x7c: return "window_channel";
            case 0x7d: return "core_channel";
            case 0x7e: return "overlay_window_channel";
            case 0xb0: return "nvdec";
            case 0xb7: return "nvenc";
            default: return "role?";
        }
    }

    @Override
    public void run() throws Exception {
        String[] argList = getScriptArgs();
        List<Integer> roles = new ArrayList<>();
        if (argList.length > 0) {
            for (String part : argList[0].split(",")) {
                roles.add(Integer.parseInt(part.trim(), 16));
            }
        } else {
            roles.add(0x70);
        }

        // instance byte -> role -> distinct class IDs
        TreeMap<Integer, TreeMap<Integer, TreeSet<Integer>>> byInstance = new TreeMap<>();
        // class ID -> function names that mention it
        TreeMap<Integer, TreeSet<String>> byClass = new TreeMap<>();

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
                    if (!roles.contains(Integer.valueOf(role))) {
                        continue;
                    }
                    int instance = (int) ((v >> 8) & 0xff);
                    if (instance == 0) {
                        continue;
                    }
                    byInstance.computeIfAbsent(Integer.valueOf(instance),
                            k -> new TreeMap<Integer, TreeSet<Integer>>())
                            .computeIfAbsent(Integer.valueOf(role),
                                    k -> new TreeSet<Integer>())
                            .add(Integer.valueOf((int) v));
                    Function fn = currentProgram.getFunctionManager()
                            .getFunctionContaining(insn.getAddress());
                    byClass.computeIfAbsent(Integer.valueOf((int) v),
                            k -> new TreeSet<String>())
                            .add(fn == null ? "<no-fn>" : fn.getName());
                }
            }
        }

        println("=== class IDs by chip instance for roles "
                + roles.stream().map(r -> String.format("0x%02x", r)).toList() + " ===");
        for (java.util.Map.Entry<Integer, TreeMap<Integer, TreeSet<Integer>>> e
                : byInstance.entrySet()) {
            StringBuilder sb = new StringBuilder();
            for (java.util.Map.Entry<Integer, TreeSet<Integer>> r : e.getValue().entrySet()) {
                StringBuilder ids = new StringBuilder();
                for (Integer c : r.getValue()) {
                    ids.append(String.format(" 0x%04x", c));
                }
                sb.append(String.format("\n      %-22s%s", roleName(r.getKey()), ids));
            }
            println(String.format("  instance 0x%02x:%s", e.getKey(), sb));
        }

        println("");
        println("=== class ID -> functions ===");
        List<Integer> keys = new ArrayList<>(byClass.keySet());
        Collections.sort(keys);
        for (Integer cls : keys) {
            TreeSet<String> fns = byClass.get(cls);
            List<String> shown = new ArrayList<>(fns);
            if (shown.size() > 4) {
                shown = shown.subList(0, 4);
            }
            println(String.format("  0x%04x %-22s %s", cls, roleName(cls & 0xff),
                    String.join(", ", shown)));
        }
    }
}
