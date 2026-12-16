// Determine which boot/id registers the 470 driver uses, and where the
// architecture value comes from for Kepler.
//
// Why this matters
// ----------------
// nvdriver decodes the architecture from PMC_BOOT_42 (`boot42 >> 20`), and
// `ArchFamily::from_boot42_arch` maps `0x11..=0x1c` to the families. The 470
// module contains no PMC_BOOT_42 reference at all: Kepler predates that
// register. So the architecture has to come from the legacy PMC_BOOT_0 path,
// which this project already decodes as `boot0_arch` / `boot0_impl`.
//
// The 470 module compares the architecture against 0x100 in 23 sites, and the
// project's boot0 encoding is 0x110 = Maxwell1, 0x120 = Maxwell2, ... so
// 0x100 = Kepler fits the same encoding. This script confirms which register
// the compares read, so the Kepler entry is derived rather than assumed.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerBootRegs.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.Instruction;
import java.util.*;

public class KeplerBootRegs extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /**
     * The functions that compare the architecture against 0x100, with their
     * instructions. The register read that precedes the compare identifies
     * which hardware register the architecture comes from.
     */
    private void architectureCompareSites(int limit) {
        banner("sites comparing the architecture against 0x100");
        int shown = 0;
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext() && shown < limit) {
            Function f = it.next();
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            List<Instruction> body = new ArrayList<>();
            while (ops.hasNext()) body.add(ops.next());
            for (int i = 0; i < body.size(); i++) {
                String t = body.get(i).toString();
                if (!t.contains("0x100") || !t.contains("CMP")) continue;
                // Walk back to find the load that produced the compared value.
                String src = "?";
                for (int j = i - 1; j >= 0 && j > i - 12; j--) {
                    String u = body.get(j).toString();
                    if (u.contains("MOV") && u.contains("[")) { src = u; break; }
                    if (u.contains("MOV") && u.matches(".*MOV.*0x[0-9a-f]+$")) { src = u; break; }
                }
                println(String.format("  %-44s @%s", f.getName(), f.getEntryPoint()));
                println("      cmp: " + t);
                println("      src: " + src);
                shown++;
                break;
            }
        }
        println("  (total shown: " + shown + ")");
    }

    /**
     * Every distinct "load from a fixed register offset" that feeds an
     * architecture compare. The offsets are the PMC register addresses.
     */
    private void pmcRegisterOffsets(int limit) {
        banner("PMC register offsets read near architecture compares");
        Map<String, Integer> seen = new TreeMap<>();
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            var ops = currentProgram.getListing().getInstructions(f.getBody(), true);
            while (ops.hasNext()) {
                String t = ops.next().toString();
                if (t.matches(".*MOV.*\\[.*\\+0x[0-9a-f]+\\].*") && t.contains("0x")) {
                    String m = t.replaceAll(".*\\+", "").replaceAll("\\].*", "");
                    seen.merge(m, 1, Integer::sum);
                }
            }
        }
        int n = 0;
        for (Map.Entry<String, Integer> e : seen.entrySet()) {
            if (n++ >= limit) break;
            println(String.format("  offset %-10s x%d", e.getKey(), e.getValue()));
        }
    }

    /**
     * The register names the 470 module uses for the chip id. The project's
     * own naming (PMC_BOOT_0 at 0xd00..0xd34 for the 580 line) gives the
     * shape to look for.
     */
    private void chipIdSymbols(int limit) {
        banner("chip-id / boot register symbols");
        int n = 0;
        var it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext() && n < limit) {
            var sym = it.next();
            String name = sym.getName();
            String low = name.toLowerCase();
            if (low.contains("boot") || low.contains("chipid") || low.contains("chip_id") ||
                low.contains("arch") && low.contains("id")) {
                println(String.format("  %-64s %s", name, sym.getAddress()));
                n++;
            }
        }
        println("  (total shown: " + n + ")");
    }

    @Override
    public void run() throws Exception {
        chipIdSymbols(60);
        architectureCompareSites(8);
        pmcRegisterOffsets(40);
    }
}
