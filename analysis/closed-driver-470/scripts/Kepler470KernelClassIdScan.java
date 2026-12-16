// Scan every instruction in the 470 *kernel* module for RM class-ID immediates.
//
// This is the controlled comparison between the 470 and 580 drivers: both
// support Maxwell (GM10x/GM20x), Pascal (GP10x) and Volta (GV10x), i.e. the
// same physical silicon.  If the 470 driver names those classes with the same
// 16-bit IDs the 580 driver uses (Maxwell1 = 0xb0c0/0xb097/0xb06f/0xb0b5,
// Pascal = 0xc0c0..., Volta = 0xc3c0/0xc397/0xc36f/0xc3b5), then the class-ID
// namespace is stable across driver generations and the Kepler IDs can be
// read off the same scheme.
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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class Kepler470KernelClassIdScan extends GhidraScript {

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
        Map<Integer, Map<Integer, Integer>> byInstance = new HashMap<>();
        Map<String, List<Integer>> functionClasses = new LinkedHashMap<>();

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
                    if (!roleOk) {
                        continue;
                    }
                    int instance = (int) ((v >> 8) & 0xff);
                    if (instance == 0) {
                        continue;
                    }
                    byInstance.computeIfAbsent(instance, k -> new HashMap<>())
                            .merge(role, 1, Integer::sum);
                    Function fn = currentProgram.getFunctionManager()
                            .getFunctionContaining(insn.getAddress());
                    String fname = fn == null ? "<no-fn>" : fn.getName();
                    functionClasses.computeIfAbsent(fname, k -> new ArrayList<>()).add((int) v);
                }
            }
        }

        println("=== class-ID immediates by chip instance byte (470 kernel module) ===");
        List<Integer> instances = new ArrayList<>(byInstance.keySet());
        Collections.sort(instances);
        for (int instance : instances) {
            Map<Integer, Integer> roles = byInstance.get(instance);
            StringBuilder sb = new StringBuilder();
            List<Integer> roleList = new ArrayList<>(roles.keySet());
            Collections.sort(roleList);
            for (int role : roleList) {
                sb.append(String.format(" %s(0x%02x)x%d", roleName(role), role, roles.get(role)));
            }
            println(String.format("  instance 0x%02x:%s", instance, sb));
        }

        println("");
        println("=== functions whose name mentions a Kepler family ===");
        for (Map.Entry<String, List<Integer>> e : functionClasses.entrySet()) {
            String n = e.getKey().toLowerCase();
            if (!n.contains("gk10") && !n.contains("gk11") && !n.contains("kepler")) {
                continue;
            }
            List<Integer> classes = new ArrayList<>(new java.util.LinkedHashSet<>(e.getValue()));
            Collections.sort(classes);
            StringBuilder sb = new StringBuilder();
            for (int c : classes) {
                sb.append(String.format(" 0x%04x", c));
            }
            println("  " + e.getKey() + ":" + sb);
        }

        println("");
        println("=== functions whose name mentions GM20 / GP10 / GV10 (the 470/580 overlap) ===");
        for (Map.Entry<String, List<Integer>> e : functionClasses.entrySet()) {
            String n = e.getKey().toLowerCase();
            if (!n.contains("gm20") && !n.contains("gp10") && !n.contains("gv10")
                    && !n.contains("maxwell") && !n.contains("pascal") && !n.contains("volta")) {
                continue;
            }
            List<Integer> classes = new ArrayList<>(new java.util.LinkedHashSet<>(e.getValue()));
            Collections.sort(classes);
            StringBuilder sb = new StringBuilder();
            for (int c : classes) {
                sb.append(String.format(" 0x%04x", c));
            }
            if (classes.isEmpty()) {
                continue;
            }
            println("  " + e.getKey() + ":" + sb);
        }
    }
}
