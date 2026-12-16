// Find the 470 driver's per-chip primary class IDs for Kepler.
//
// Why this matters
// ----------------
// nvdriver's `primary_classes(family, impl)` maps each family to its four
// primary class IDs (compute, graphics, channel, copy). For Maxwell1 the 580
// line reports 0xb0c0 / 0xb097 / 0xb06f / 0xb0b5.
//
// The 470 module already showed the Kepler-era compute class 0x10b5 and the
// channel class 0x106f. The graphics and copy classes are selected elsewhere,
// so this script looks for the class-construction path: the RM class objects
// are the _nv0xxxxxrm symbols, and each is constructed with a class id. The
// class id appears as an immediate in the constructor.
//
// This script therefore finds the constructors and reports the class id each
// one passes, so the Kepler quadruple comes from the oracle.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerClasses.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.Instruction;
import java.util.*;

public class KeplerClasses extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /**
     * The class ids the module compares against, filtered to the range where
     * the project's class ids live (0xa000..0x0c00 for the 580 line, and the
     * 470-era equivalents below that).
     */
    private void classIdCompares(int limit) {
        banner("class-id compares in the 0x0a00-0x0cff range");
        Map<String, Integer> seen = new TreeMap<>();
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            while (ops.hasNext()) {
                String t = ops.next().toString();
                if (!t.contains("CMP")) continue;
                for (String tok : t.split("[ ,]")) {
                    if (!tok.startsWith("0x")) continue;
                    try {
                        long v = Long.parseLong(tok.substring(2), 16);
                        if (v >= 0x0a00 && v <= 0x0cff) {
                            seen.merge(tok, 1, Integer::sum);
                        }
                    } catch (NumberFormatException ignored) {
                        // not a constant
                    }
                }
            }
        }
        int n = 0;
        for (Map.Entry<String, Integer> e : seen.entrySet()) {
            if (n++ >= limit) break;
            println(String.format("  %-10s x%d", e.getKey(), e.getValue()));
        }
    }

    /**
     * The functions that build the primary classes.
     *
     * The 580 line's `primary_classes` values are the class ids the RM reports
     * for each chip. In the 470 module the equivalent values appear as the
     * class id argument of the RM class constructors, which are named after
     * what they construct.
     */
    private void classConstructors(int limit, int headInsn) {
        banner("RM class constructors and their class-id immediates");
        int shown = 0;
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext() && shown < limit) {
            Function f = it.next();
            String n = f.getName();
            String low = n.toLowerCase();
            if (!low.contains("construct") && !low.contains("alloc") && !low.contains("create")) {
                continue;
            }
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            List<Instruction> body = new ArrayList<>();
            while (ops.hasNext()) body.add(ops.next());
            // Find an immediate in the 0x0a00-0x0cff class-id range.
            String cls = null;
            for (Instruction ins : body) {
                String t = ins.toString();
                if (!t.contains("0x")) continue;
                for (String tok : t.split("[ ,]")) {
                    if (!tok.startsWith("0x")) continue;
                    try {
                        long v = Long.parseLong(tok.substring(2), 16);
                        if (v >= 0x0a00 && v <= 0x0cff) { cls = tok; break; }
                    } catch (NumberFormatException ignored) {
                        // not a constant
                    }
                }
                if (cls != null) break;
            }
            if (cls == null) continue;
            println(String.format("  %-52s @%s  class=%s",
                    n, f.getEntryPoint(), cls));
            int k = 0;
            for (Instruction ins : body) {
                if (k++ >= headInsn) break;
                println("      " + ins);
            }
            shown++;
        }
        println("  (total shown: " + shown + ")");
    }

    @Override
    public void run() throws Exception {
        classIdCompares(40);
        classConstructors(6, 24);
    }
}
