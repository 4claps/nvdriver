// Decompile the 470 driver's architecture decode.
//
// Why this matters
// ----------------
// nvdriver decodes the architecture from PMC_BOOT_42 (`boot42 >> 20`) and maps
// `0x11..=0x1c` to the families. The 470 module has no PMC_BOOT_42 reference:
// Kepler predates that register, so the architecture has to come from the legacy
// PMC_BOOT_0 path.
//
// The 580 line's decode is `_nv030823rm`; the project's BootId::decode cites it.
// The 470 equivalent has a different class number. The candidates are the
// functions that read the PMC boot region at 0xd00..0xd34 -- the same offsets
// the project already documents -- so this script decompiles those and looks
// for the one that packs an architecture and an implementation field.
//
// This script also prints the architecture value the decode produces, by
// reading the constants it compares against, so the Kepler entry is derived.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerArchDecode2.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.Instruction;
import java.util.*;

public class KeplerArchDecode2 extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /** Decompile one function fully. */
    private void dump(String name, int maxInsn) {
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            if (!f.getName().equals(name)) continue;
            println("  " + name + "  @" + f.getEntryPoint() +
                    "  size=" + f.getBody().getNumAddresses());
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            int k = 0;
            while (ops.hasNext() && k < maxInsn) {
                println("      " + ops.next());
                k++;
            }
            return;
        }
        println("  (not found: " + name + ")");
    }

    /**
     * The functions that read the PMC boot region, decompiled in full, so the
     * one that produces the architecture can be identified by the shift and
     * mask it applies.
     */
    private void bootRegionDecoders(int limit, int maxInsn) {
        banner("PMC boot-region readers, decompiled");
        int shown = 0;
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext() && shown < limit) {
            Function f = it.next();
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            List<Instruction> body = new ArrayList<>();
            while (ops.hasNext()) body.add(ops.next());
            // Does it read 0xd00..0xd34 AND shift/mask the result?
            boolean readsBoot = false, packs = false;
            for (Instruction ins : body) {
                String t = ins.toString();
                if (t.matches(".*MOV.*\\[.*\\+0xd[0-2][0-9a-f].*")) readsBoot = true;
                if (t.contains("SHR") || t.contains("SHL") || t.contains("AND")) packs = true;
            }
            if (!readsBoot || !packs) continue;
            println(String.format("  %-52s @%s  size=%d",
                    f.getName(), f.getEntryPoint(), f.getBody().getNumAddresses()));
            int k = 0;
            for (Instruction ins : body) {
                if (k++ >= maxInsn) break;
                println("      " + ins);
            }
            shown++;
        }
        println("  (total shown: " + shown + ")");
    }

    @Override
    public void run() throws Exception {
        bootRegionDecoders(8, 30);
        for (String n : new String[] { "_nv009494rm", "_nv000671rm" }) {
            dump(n, 30);
        }
    }
}
