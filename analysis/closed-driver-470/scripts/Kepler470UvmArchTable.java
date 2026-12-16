// Dump the 470 UVM `arch_table` and the per-arch `*_arch_init_properties` bodies.
//
// The 470 `nvidia-uvm.ko` is unstripped and carries upstream NVIDIA source
// names, so the per-architecture HAL init functions are direct decompilation
// targets.  Each one stores that architecture's RM class IDs (host / CE /
// compute) into the global HAL property block.  Decompiling all of them gives
// the class-ID table for every architecture the 470 driver supports, which is
// the controlled comparison against the 580 table already in this repository.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileResults;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.DataIterator;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;
import ghidra.program.model.mem.MemoryBlock;

public class Kepler470UvmArchTable extends GhidraScript {

    private static final String[] ARCH_INIT = {
        "uvm_hal_kepler_arch_init_properties",
        "uvm_hal_maxwell_arch_init_properties",
        "uvm_hal_pascal_arch_init_properties",
        "uvm_hal_volta_arch_init_properties",
        "uvm_hal_turing_arch_init_properties",
        "uvm_hal_ampere_arch_init_properties",
    };

    @Override
    public void run() throws Exception {
        DecompInterface decomp = new DecompInterface();
        decomp.openProgram(currentProgram);

        println("=== UVM arch init properties ===");
        for (String name : ARCH_INIT) {
            Symbol sym = findSymbolByName(name);
            if (sym == null) {
                println(name + ": NOT FOUND");
                continue;
            }
            Function fn = getFunctionAt(sym.getAddress());
            if (fn == null) {
                println(name + ": no function at " + sym.getAddress());
                continue;
            }            println("");
            println("--- " + name + " @ " + fn.getEntryPoint() + " ---");
            DecompileResults res = decomp.decompileFunction(fn, 120, monitor);
            if (res != null && res.decompileCompleted()) {
                println(res.getDecompiledFunction().getC());
            } else {
                println("  decompile failed: " + (res == null ? "null" : res.getErrorMessage()));
            }
        }

        println("");
        println("=== symbols containing a hex class id suffix ===");
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext()) {
            Symbol s = it.next();
            String n = s.getName();
            if (n != null && n.matches(".*_[0-9a-f]{4}$")) {
                println("  " + n + "  @ " + s.getAddress());
            }
        }

        println("");
        println("=== arch_table dump ===");
        Symbol tableSym = findSymbolByName("arch_table");
        if (tableSym == null) {
            println("arch_table: NOT FOUND");
        } else {
            Address start = tableSym.getAddress();
            println("arch_table @ " + start);
            // 1800 bytes = 225 u32 words.  Print the first 96 as u32 and also
            // as u16 pairs so class IDs are readable in both widths.
            for (int i = 0; i < 96; i++) {
                Address a = start.add(i * 4L);
                try {
                    long w = currentProgram.getMemory().getInt(a) & 0xffffffffL;
                    long lo = w & 0xffff;
                    long hi = (w >> 16) & 0xffff;
                    println(String.format("  [%3d] @ %s  u32=0x%08x  u16lo=0x%04x u16hi=0x%04x",
                            i, a, w, lo, hi));
                } catch (Exception e) {
                    println("  [" + i + "] read error: " + e.getMessage());
                    break;
                }
            }
        }
        decomp.dispose();
    }

    private Symbol findSymbolByName(String name) {
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext()) {
            Symbol s = it.next();
            if (name.equals(s.getName())) {
                return s;
            }
        }
        return null;
    }
}
