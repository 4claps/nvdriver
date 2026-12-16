// Read the 16-bit class IDs the 470 UVM stores per architecture.
//
// Each `uvm_hal_<arch>_arch_init_properties` loads one 16-bit RM class ID
// from a distinct word in `.rodata` (the decompiler renders it as `_LCn`) and
// stores it into two HAL property slots.  Reading those words directly gives
// the 470-era class ID for every architecture the driver supports.
//
// This is the controlled comparison against the 580 table already in this
// repository: Pascal and Volta exist in both drivers, so their IDs must
// agree; Kepler's IDs are new information.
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

public class Kepler470UvmClassIdWords extends GhidraScript {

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
            // Collect the absolute addresses loaded by MOVZX-from-memory.
            List<Address> words = new ArrayList<>();
            InstructionIterator it = currentProgram.getListing()
                    .getInstructions(fn.getBody(), true);
            while (it.hasNext()) {
                Instruction insn = it.next();
                if (!insn.getMnemonicString().startsWith("MOVZX")) {
                    continue;
                }
                for (int i = 0; i < insn.getNumOperands(); i++) {
                    Address ref = insn.getAddress(i);
                    if (ref == null) {
                        continue;
                    }
                    try {
                        int v = currentProgram.getMemory().getShort(ref) & 0xffff;
                        words.add(ref);
                        println(String.format("  %-42s loads u16 @ %s = 0x%04x (%d)",
                                name, ref, v, v));
                    } catch (Exception e) {
                        // not a constant address
                    }
                }
            }
            if (words.isEmpty()) {
                println("  " + name + ": no MOVZX-from-constant");
            }
        }

        println("");
        println("=== .rodata word window around the class-ID constants ===");
        Address keplerWord = null;
        Symbol sym = findSymbolByName("uvm_hal_kepler_arch_init_properties");
        if (sym != null) {
            Function fn = currentProgram.getFunctionManager().getFunctionAt(sym.getAddress());
            InstructionIterator it = currentProgram.getListing()
                    .getInstructions(fn.getBody(), true);
            while (it.hasNext() && keplerWord == null) {
                Instruction insn = it.next();
                if (!insn.getMnemonicString().startsWith("MOVZX")) {
                    continue;
                }
                for (int i = 0; i < insn.getNumOperands(); i++) {
                    Address ref = insn.getAddress(i);
                    if (ref == null) {
                        continue;
                    }
                    try {
                        currentProgram.getMemory().getShort(ref);
                        keplerWord = ref;
                        break;
                    } catch (Exception e) {
                        // not constant
                    }
                }
            }
        }
        if (keplerWord == null) {
            println("  base not found");
            return;
        }
        // The class-ID words are contiguous u16s; print a window.
        for (int i = -4; i <= 16; i++) {
            Address a = keplerWord.add(i * 2L);
            int v = currentProgram.getMemory().getShort(a) & 0xffff;
            println(String.format("  %s%s  u16 = 0x%04x", a,
                    i == 0 ? "  <-- kepler" : "", v));
        }
    }
}
