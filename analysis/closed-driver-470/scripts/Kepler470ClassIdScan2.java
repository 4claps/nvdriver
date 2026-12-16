// Scan every instruction in the current program for RM class-ID immediates.
//
// NVIDIA encodes an RM class ID as a 16-bit value whose LOW byte is the
// engine role and whose HIGH byte is the chip instance.  The role bytes are
// stable across driver generations:
//     0x6f = channel / GPFIFO
//     0x97 = 3D / graphics
//     0xb5 = DMA copy
//     0xc0 = compute
// A compare or store against such an immediate therefore names a class ID.
//
// For the 470 driver this yields the class ID for every architecture the
// driver supports (Kepler, Maxwell, Pascal, Volta, Turing, Ampere) in one
// pass, which is the controlled comparison against the 580 table.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.scalar.Scalar;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class Kepler470ClassIdScan2 extends GhidraScript {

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
        // function name -> instance byte -> set of role bytes
        Map<String, Map<Integer, Integer>> byFunction = new LinkedHashMap<>();
        // instance byte -> role -> count
        Map<Integer, Map<Integer, Integer>> byInstance = new HashMap<>();

        InstructionIterator it = currentProgram.getListing().getInstructions(true);
        while (it.hasNext()) {
            Instruction insn = it.next();
            for (int op = 0; op < insn.getNumOperands(); op++) {
                for (Object obj : insn.getOpObjects(op)) {
                    if (!(obj instanceof Scalar)) {
                        continue;
                    }
                    Scalar sc = (Scalar) obj;
                    long v = sc.getUnsignedValue();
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
                        continue; // generic class, not a chip instance
                    }
                    Function fn = currentProgram.getFunctionManager()
                            .getFunctionContaining(insn.getAddress());
                    String fname = fn == null ? "<no-fn>" : fn.getName();
                    byFunction.computeIfAbsent(fname, k -> new LinkedHashMap<>())
                            .computeIfAbsent(instance, k -> 0);
                    byFunction.get(fname).merge(instance, 1, Integer::sum);
                    byInstance.computeIfAbsent(instance, k -> new HashMap<>())
                            .merge(role, 1, Integer::sum);
                }
            }
        }

        println("=== class-ID immediates by chip instance byte ===");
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
        println("=== functions containing a class-ID immediate (instance >= 0x10) ===");
        for (Map.Entry<String, Map<Integer, Integer>> e : byFunction.entrySet()) {
            boolean interesting = false;
            for (Map.Entry<Integer, Integer> inst : e.getValue().entrySet()) {
                if (inst.getKey() >= 0x10) {
                    interesting = true;
                    break;
                }
            }
            if (!interesting) {
                continue;
            }
            StringBuilder sb = new StringBuilder();
            List<Integer> instList = new ArrayList<>(e.getValue().keySet());
            Collections.sort(instList);
            for (int instance : instList) {
                sb.append(String.format(" 0x%02x(x%d)", instance, e.getValue().get(instance)));
            }
            println("  " + e.getKey() + ":" + sb);
        }

        println("");
        println("=== symbol names ending in a 4-hex class id ===");
        SymbolIterator si = currentProgram.getSymbolTable().getAllSymbols(true);
        while (si.hasNext()) {
            Symbol s = si.next();
            String n = s.getName();
            if (n != null && n.matches(".*_[0-9a-f]{4}$")) {
                println("  " + n + "  @ " + s.getAddress());
            }
        }
    }
}
