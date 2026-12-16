// Print the 470 kernel module's per-chip display class table.
//
// The 580 driver selects a display class per chip family; the 470 driver
// selects one the same way, from a table keyed by the chip instance byte.
// This script finds the function that carries that table (the one that
// compares against the most distinct `0x?70` display classes) and prints
// every display / channel class it names.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.scalar.Scalar;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;

public class Kepler470DisplayClassTable extends GhidraScript {

    private static final int[] DISPLAY_ROLES = {0x70, 0x71, 0x73, 0x7a, 0x7b, 0x7c, 0x7d, 0x7e};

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
            default: return "role?";
        }
    }

    @Override
    public void run() throws Exception {
        // Score every function by how many distinct display classes it names.
        Map<String, TreeSet<Integer>> perFunction = new HashMap<>();
        Map<String, String> best = new HashMap<>();

        for (Function fn : currentProgram.getFunctionManager().getFunctions(true)) {
            TreeSet<Integer> found = new TreeSet<>();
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
                        int role = (int) (v & 0xff);
                        boolean ok = false;
                        for (int r : DISPLAY_ROLES) {
                            if (r == role) {
                                ok = true;
                                break;
                            }
                        }
                        if (!ok || (v >> 8) == 0) {
                            continue;
                        }
                        found.add(Integer.valueOf((int) v));
                    }
                }
            }
            if (found.size() >= 4) {
                perFunction.put(fn.getName(), found);
                best.put(fn.getName(), fn.getEntryPoint().toString());
            }
        }

        List<Map.Entry<String, TreeSet<Integer>>> entries =
                new ArrayList<>(perFunction.entrySet());
        entries.sort((a, b) -> b.getValue().size() - a.getValue().size());
        println("=== functions naming the most display classes ===");
        for (int i = 0; i < Math.min(8, entries.size()); i++) {
            Map.Entry<String, TreeSet<Integer>> e = entries.get(i);
            println(String.format("  %-20s %d classes @ %s",
                    e.getKey(), e.getValue().size(), best.get(e.getKey())));
        }

        println("");
        println("=== the display class table (largest function) ===");
        if (entries.isEmpty()) {
            println("  none found");
            return;
        }
        Map.Entry<String, TreeSet<Integer>> top = entries.get(0);
        println("  function: " + top.getKey() + " @ " + best.get(top.getKey()));
        List<Integer> list = new ArrayList<>(top.getValue());
        Collections.sort(list);
        for (Integer c : list) {
            println(String.format("    0x%04x  instance=0x%02x  %s",
                    c, c >> 8, roleName(c & 0xff)));
        }
    }
}
