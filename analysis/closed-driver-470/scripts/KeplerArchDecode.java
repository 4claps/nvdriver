// Find the 470 driver's actual chip-architecture decode.
//
// Why this matters
// ----------------
// nvdriver decodes the architecture from PMC_BOOT_42 (`boot42 >> 20`) and maps
// `0x11..=0x1c` to the families. The 470 module has no PMC_BOOT_42 reference:
// Kepler predates that register. The architecture has to come from the legacy
// PMC_BOOT_0 path.
//
// A naive search for the constant 0x100 finds mostly noise (0x1000 page sizes,
// 0x10000 masks). The reliable way to find the decode is to look for the
// function that *reports* the chip id -- the one the project's own
// `_nv030823rm` decode was derived from.
//
// This script therefore finds the 470 equivalent of `_nv030823rm`: the RM class
// that reads the boot registers and returns the architecture and implementation
// fields.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerArchDecode.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.Instruction;
import java.util.*;

public class KeplerArchDecode extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /**
     * The 470 module's boot-id / architecture decode.
     *
     * The 580 line's is `_nv030823rm`, and the project's BootId::decode cites
     * it. The 470 equivalent has a different class number, so find it by the
     * shape of the function: it reads a PMC register and returns a packed
     * architecture/implementation value.
     *
     * Search for functions that read from an offset around 0xd00..0xd34 (the
     * PMC boot region the project already documents) or that compare against
     * the architecture values 0x100/0x110 in a branch.
     */
    private void pmcBootReaders(int limit) {
        banner("functions reading the PMC boot region (0xd00..0xd34)");
        int shown = 0;
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext() && shown < limit) {
            Function f = it.next();
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            List<Instruction> body = new ArrayList<>();
            while (ops.hasNext()) body.add(ops.next());
            for (Instruction ins : body) {
                String t = ins.toString();
                if (!t.contains("0xd")) continue;
                // A PMC read: MOV reg, dword ptr [reg + 0xd??]
                if (!t.contains("MOV") || !t.contains("[")) continue;
                if (!t.matches(".*0xd[0-2][0-9a-f].*")) continue;
                println(String.format("  %-52s @%s", f.getName(), f.getEntryPoint()));
                println("      " + ins);
                shown++;
                break;
            }
        }
        println("  (total shown: " + shown + ")");
    }

    /**
     * Functions that return or compare an architecture value in the 0x100-0x11f
     * range, identified by a branch on such a compare.
     */
    private void archBranchSites(int limit) {
        banner("branches on an architecture-range compare (0x100-0x11f)");
        int shown = 0;
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext() && shown < limit) {
            Function f = it.next();
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            List<Instruction> body = new ArrayList<>();
            while (ops.hasNext()) body.add(ops.next());
            for (int i = 0; i < body.size(); i++) {
                String t = body.get(i).toString();
                if (!t.startsWith("CMP")) continue;
                if (!t.matches(".*0x1[01][0-9a-f].*")) continue;
                // Must be followed by a conditional branch on the flags.
                boolean branched = false;
                for (int j = i + 1; j < body.size() && j <= i + 3; j++) {
                    if (body.get(j).toString().startsWith("J")) { branched = true; break; }
                }
                if (!branched) continue;
                println(String.format("  %-52s @%s", f.getName(), f.getEntryPoint()));
                for (int j = Math.max(0, i - 6); j <= i + 2 && j < body.size(); j++) {
                    println("      " + body.get(j));
                }
                shown++;
                break;
            }
        }
        println("  (total shown: " + shown + ")");
    }

    /**
     * The module's own naming of the architecture families, with the count of
     * symbols each generation contributes. This is the reliable architecture
     * evidence: the 470 module names one RM class implementation per family.
     */
    private void familyNaming(int limit) {
        banner("architecture family naming (per-generation RM classes)");
        String[] fams = { "GK10", "GK11", "GK20", "GM10", "GM20", "GF10",
                          "GP10", "GP11", "GV10", "GV11" };
        Map<String, List<String>> hits = new TreeMap<>();
        var it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext()) {
            String name = it.next().getName();
            for (String f : fams) {
                if (name.contains(f)) { hits.computeIfAbsent(f, k -> new ArrayList<>()).add(name); break; }
            }
        }
        for (Map.Entry<String, List<String>> e : hits.entrySet()) {
            println("  " + e.getKey() + " (" + e.getValue().size() + ")");
            int n = 0;
            for (String s : e.getValue()) {
                if (n++ >= limit) break;
                println("      " + s);
            }
        }
    }

    @Override
    public void run() throws Exception {
        familyNaming(6);
        pmcBootReaders(12);
        archBranchSites(10);
    }
}
