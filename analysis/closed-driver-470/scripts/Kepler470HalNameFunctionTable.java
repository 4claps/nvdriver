// Find the 470 kernel module's HAL name/function table.
//
// The 470 driver names its per-chip HAL bodies with string literals
// (`busCreateFbSegment_GK104`), and the address in the Ghidra label
// `s_busCreateFbSegment_GK104_<addr>` is the address of that string, not of
// the implementation.  The implementation pointer lives in a table next to
// the name pointer.
//
// This script finds every reference to a Kepler HAL name string and prints
// the surrounding words, marking any that point into an executable block,
// so the (name, function) record layout can be read.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.mem.Memory;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;

import java.util.ArrayList;
import java.util.List;
import java.util.TreeMap;

public class Kepler470HalNameFunctionTable extends GhidraScript {

    private Memory memory;
    private List<MemoryBlock> codeBlocks = new ArrayList<>();

    private boolean isCode(long offset) {
        for (MemoryBlock b : codeBlocks) {
            if (offset >= b.getStart().getOffset()
                    && offset < b.getStart().getOffset() + b.getSize()) {
                return true;
            }
        }
        return false;
    }

    @Override
    public void run() throws Exception {
        memory = currentProgram.getMemory();
        for (MemoryBlock b : memory.getBlocks()) {
            if (b.isExecute()) {
                codeBlocks.add(b);
            }
        }

        // The name strings and their Ghidra label addresses.
        TreeMap<Long, String> names = new TreeMap<>();
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext()) {
            Symbol s = it.next();
            String n = s.getName();
            if (n == null || !(n.contains("GK104") || n.contains("GK110"))) {
                continue;
            }
            String bare = n.startsWith("s_") ? n.substring(2) : n;
            int lastUs = bare.lastIndexOf('_');
            if (lastUs > 0) {
                bare = bare.substring(0, lastUs);
            }
            names.put(Long.valueOf(s.getAddress().getOffset()), bare);
        }
        println("=== " + names.size() + " Kepler HAL name strings ===");

        // For every name string, find the pointer to it and show the words
        // around that pointer.
        println("");
        println("=== pointer sites and their neighbourhood ===");
        int shown = 0;
        for (java.util.Map.Entry<Long, String> entry : names.entrySet()) {
            Address stringAddr = currentProgram.getAddressFactory()
                    .getDefaultAddressSpace().getAddress(entry.getKey().longValue());
            for (ghidra.program.model.symbol.Reference ref
                    : currentProgram.getReferenceManager().getReferencesTo(stringAddr)) {
                if (shown++ >= 8) {
                    break;
                }
                Address site = ref.getFromAddress();
                println("");
                println("  " + entry.getValue() + "  <- pointer at " + site);
                for (int i = -4; i <= 4; i++) {
                    Address a = site.add(i * 8L);
                    try {
                        long word = memory.getLong(a) & 0xffffffffffffffffL;
                        String note = "";
                        if ((word & 0xffffffffL) == (entry.getKey().longValue() & 0xffffffffL)) {
                            note = "  <- name";
                        } else if (isCode(word)) {
                            note = "  <- code";
                        }
                        println(String.format("      %s  0x%016x%s", a, word, note));
                    } catch (Exception e) {
                        // unmapped
                    }
                }
            }
            if (shown >= 8) {
                break;
            }
        }
    }
}
