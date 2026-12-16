// Extract the Kepler HAL surface from the 470 kernel module.
//
// Purpose
// -------
// nvdriver's chip_arch.rs maps the 6-bit PMC_BOOT_42 architecture field to an
// ArchFamily, currently starting at 0x11 (Maxwell1). Kepler is older:
// GK10x is 0x0e, GK11x is 0x0f, GK20x is 0x10, Maxwell1 is 0x11.
//
// The 470 module carries a complete GK104/GK110 HAL with per-generation
// function bodies. This script enumerates that surface exactly, so the Rust
// side can be derived from the oracle rather than guessed:
//
//   * every symbol whose name names a Kepler generation (GK104/GK110), with
//     its address and size, grouped by the subsystem prefix;
//   * the neighbouring generation names (GM10x, GM20x, GF10x) for contrast,
//     which tells us which HAL bodies are Kepler-specific rather than shared.
//
// Output is machine-readable-ish (one line per symbol) so it can be diffed
// across releases and turned into a Rust table.
//
// Run headless:
//   analyzeHeadless <proj> kepler470 -process nvidia.ko -script KeplerHalSurface.java
// @category NvDriver.Kepler

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;
import java.util.*;

public class KeplerHalSurface extends GhidraScript {

    private static final String[] GEN_NAMES = {
        "GK104", "GK106", "GK107", "GK108", "GK110", "GK156", "GK20",
        "GM100", "GM104", "GM106", "GM107", "GM108", "GM200", "GM204", "GM206",
        "GF100", "GF104", "GF106", "GF108", "GF110", "GP100", "GP102", "GP104",
        "GV100",
    };

    /** Count symbols per generation name. */
    private void perGeneration() {
        println("=== per-generation symbol counts ===");
        Map<String, Integer> counts = new TreeMap<>();
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext()) {
            String name = it.next().getName();
            for (String g : GEN_NAMES) {
                if (name.contains(g)) {
                    counts.merge(g, 1, Integer::sum);
                    break;
                }
            }
        }
        for (Map.Entry<String, Integer> e : counts.entrySet()) {
            println(String.format("  %-8s %d", e.getKey(), e.getValue()));
        }
    }

    /**
     * Emit every Kepler-generation symbol with address and size.
     *
     * The 470 module stores these as local text symbols named
     * "s_<function>_<GEN>_<addr>". The trailing address in the name is the
     * symbol's own address, which makes the output directly usable as a
     * decompilation target list.
     */
    private void keplerSurface() {
        println("=== KEPLER HAL SURFACE (s_<fn>_<GEN>_<addr>) ===");
        List<String> rows = new ArrayList<>();
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext()) {
            Symbol sym = it.next();
            String name = sym.getName();
            boolean kepler = false;
            for (String g : GEN_NAMES) {
                if (g.startsWith("GK") && name.contains(g)) { kepler = true; break; }
            }
            if (!kepler) continue;
            long size = -1;
            Function f = currentProgram.getFunctionManager().getFunctionAt(sym.getAddress());
            if (f != null) size = f.getBody().getNumAddresses();
            rows.add(String.format("%s\t%s\t%d", name, sym.getAddress(), size));
        }
        Collections.sort(rows);
        for (String r : rows) println("  " + r);
        println("  (total: " + rows.size() + ")");
    }

    /**
     * Group the Kepler symbols by the functional prefix before the generation
     * tag, which is how the HAL is organised (bus*, fifo*, flcn*, gr*, sec*,
     * dma*, memmgr*, rc*).
     */
    private void bySubsystem() {
        println("=== Kepler surface by subsystem prefix ===");
        Map<String, Integer> counts = new TreeMap<>();
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext()) {
            String name = it.next().getName();
            for (String g : GEN_NAMES) {
                if (!g.startsWith("GK") || !name.contains(g)) continue;
                int i = name.indexOf(g);
                String prefix = name.startsWith("s_") ? name.substring(2, i) : name;
                // keep the leading identifier only
                StringBuilder key = new StringBuilder();
                for (char c : prefix.toCharArray()) {
                    if (Character.isUpperCase(c) && key.length() > 0) break;
                    key.append(c);
                }
                counts.merge(key.toString(), 1, Integer::sum);
                break;
            }
        }
        for (Map.Entry<String, Integer> e : counts.entrySet()) {
            println(String.format("  %-14s %d", e.getKey(), e.getValue()));
        }
    }

    @Override
    public void run() throws Exception {
        perGeneration();
        bySubsystem();
        keplerSurface();
    }
}
