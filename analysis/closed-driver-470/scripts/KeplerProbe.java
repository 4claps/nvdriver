// Extract the Kepler chip identity facts from the 470 kernel module.
//
// The nvdriver project's chip_arch.rs maps the 6-bit PMC_BOOT_42 architecture
// field to an ArchFamily, starting at 0x11 (Maxwell1). Kepler predates that:
// GK10x is 0x0e, GK11x is 0x0f, GK20x is 0x10, and Maxwell1 is 0x11.
//
// The 470 module keeps its RM class objects as local text symbols whose names
// do not match the 580 convention used by the project tooling, so this script
// enumerates the symbol table directly and reports the naming scheme it
// actually uses, plus every symbol that names a Kepler generation explicitly.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerProbe.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;
import java.util.*;

public class KeplerProbe extends GhidraScript {

    private void banner(String s) {
        println("=== " + s + " ===");
    }

    /** Report the symbol-naming scheme so later scripts can target it. */
    private void namingScheme(int sample) {
        banner("symbol name prefixes (first " + sample + ")");
        Map<String, Integer> pref = new TreeMap<>();
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        int n = 0;
        while (it.hasNext() && n < sample) {
            Symbol sym = it.next();
            String name = sym.getName();
            int i = 0;
            while (i < name.length() && Character.isLetterOrDigit(name.charAt(i))) i++;
            String key = name.substring(0, Math.min(i, 12));
            pref.merge(key, 1, Integer::sum);
            n++;
        }
        for (Map.Entry<String, Integer> e : pref.entrySet()) {
            println(String.format("  %-14s %d", e.getKey(), e.getValue()));
        }
    }

    /** Every symbol whose name mentions a Kepler generation. */
    private void keplerSymbols(int limit) {
        banner("symbols naming a Kepler generation");
        String[] gens = { "GK104", "GK106", "GK107", "GK108", "GK110", "GK156",
                          "GK20", "Kepler", "KEPLER" };
        int n = 0;
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext() && n < limit) {
            Symbol sym = it.next();
            String name = sym.getName();
            for (String g : gens) {
                if (name.contains(g)) {
                    println(String.format("  %-64s %s", name, sym.getAddress()));
                    n++;
                    break;
                }
            }
        }
        println("  (total shown: " + n + ")");
    }

    @Override
    public void run() throws Exception {
        println("program: " + currentProgram.getName());
        namingScheme(400);
        keplerSymbols(120);
    }
}
