// Read the per-architecture class IDs the 470 UVM stores in its HAL properties.
//
// `uvm_hal_<arch>_arch_init_properties` writes that architecture's RM class
// IDs into the global HAL property block.  The Ghidra decompiler renders
// them through the `_LC0` constant label, so this script resolves that label
// and prints the raw instruction stream of every per-arch init function,
// which shows each stored 16-bit class ID exactly.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;

import java.util.ArrayList;
import java.util.List;

public class Kepler470UvmArchClassIds extends GhidraScript {

    private static final String[] ARCH_INIT = {
        "uvm_hal_kepler_arch_init_properties",
        "uvm_hal_maxwell_arch_init_properties",
        "uvm_hal_pascal_arch_init_properties",
        "uvm_hal_volta_arch_init_properties",
        "uvm_hal_turing_arch_init_properties",
        "uvm_hal_ampere_arch_init_properties",
    };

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

    @Override
    public void run() throws Exception {
        // Resolve every _LCn constant the decompiler may reference.
        println("=== _LC constants ===");
        SymbolIterator si = currentProgram.getSymbolTable().getAllSymbols(true);
        while (si.hasNext()) {
            Symbol s = si.next();
            String n = s.getName();
            if (n == null || !n.startsWith("_LC")) {
                continue;
            }
            try {
                int v = currentProgram.getMemory().getShort(s.getAddress()) & 0xffff;
                println(String.format("  %s @ %s = 0x%04x (%d)", n, s.getAddress(), v, v));
            } catch (Exception e) {
                println("  " + n + " @ " + s.getAddress() + " read error");
            }
        }

        for (String name : ARCH_INIT) {
            Symbol sym = findSymbolByName(name);
            if (sym == null) {
                println(name + ": NOT FOUND");
                continue;
            }
            Function fn = currentProgram.getFunctionManager().getFunctionAt(sym.getAddress());
            if (fn == null) {
                println(name + ": no function");
                continue;
            }
            println("");
            println("=== " + name + " @ " + fn.getEntryPoint() + " ===");
            List<Instruction> body = new ArrayList<>();
            InstructionIterator it = currentProgram.getListing()
                    .getInstructions(fn.getBody(), true);
            while (it.hasNext()) {
                body.add(it.next());
            }
            for (Instruction insn : body) {
                StringBuilder ops = new StringBuilder();
                for (int i = 0; i < insn.getNumOperands(); i++) {
                    if (i > 0) {
                        ops.append(", ");
                    }
                    ops.append(insn.getDefaultOperandRepresentation(i));
                }
                println(String.format("  %s  %-8s %s",
                        insn.getAddress(), insn.getMnemonicString(), ops));
            }
        }
    }
}
