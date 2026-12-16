// Characterise the 470 module's `s_<fn>_<GEN>_<addr>` symbols and find the
// table that pairs each name with its implementation.
//
// The 470 driver names its per-chip HAL bodies with string literals such as
// `busCreateFbSegment_GK104`, and Ghidra's symbol table carries a symbol
// `s_busCreateFbSegment_GK104_<addr>` at the address of that string.  This
// script checks what is actually at those addresses (a string or code), and
// then finds the data table that pairs the names with their implementations
// by looking for runs of consecutive name pointers.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Data;
import ghidra.program.model.listing.Function;
import ghidra.program.model.mem.Memory;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.TreeMap;

public class Kepler470HalNameSymbols extends GhidraScript {

    @Override
    public void run() throws Exception {
        List<Symbol> kepler = new ArrayList<>();
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext()) {
            Symbol s = it.next();
            String n = s.getName();
            if (n != null && (n.contains("GK104") || n.contains("GK110"))) {
                kepler.add(s);
            }
        }
        Collections.sort(kepler, (a, b) -> a.getName().compareTo(b.getName()));

        println("=== " + kepler.size() + " symbols naming a Kepler generation ===");
        int shown = 0;
        for (Symbol s : kepler) {
            if (shown++ >= 6) {
                break;
            }
            Address addr = s.getAddress();
            Function fn = currentProgram.getFunctionManager()
                    .getFunctionContaining(addr);
            Data data = currentProgram.getListing().getDefinedDataAt(addr);
            String what = "code";
            if (fn != null) {
                what = "function " + fn.getName();
            } else if (data != null && data.hasStringValue()) {
                what = "string \"" + data.getValue() + "\"";
            }
            println(String.format("  %-52s @ %s  source=%s  type=%s  -> %s",
                    s.getName(), addr, s.getSource(), s.getSymbolType(), what));
        }

        // The name strings themselves.
        println("");
        println("=== where the name strings live ===");
        Memory memory = currentProgram.getMemory();
        int stringsFound = 0;
        for (Symbol s : kepler) {
            String n = s.getName();
            int us = n.indexOf('_', 2);
            if (us < 0) {
                continue;
            }
            String bare = n.substring(2);
            int lastUs = bare.lastIndexOf('_');
            if (lastUs > 0) {
                bare = bare.substring(0, lastUs);
            }
            byte[] needle = bare.getBytes();
            for (ghidra.program.model.mem.MemoryBlock b : memory.getBlocks()) {
                if (b.isExecute()) {
                    continue;
                }
                long size = b.getSize();
                if (size > 0x2000000L) {
                    continue;
                }
                byte[] data = new byte[(int) size];
                try {
                    memory.getBytes(b.getStart(), data);
                } catch (Exception e) {
                    continue;
                }
                for (int i = 0; i + needle.length <= data.length; i++) {
                    boolean hit = true;
                    for (int j = 0; j < needle.length; j++) {
                        if (data[i + j] != needle[j]) {
                            hit = false;
                            break;
                        }
                    }
                    if (hit) {
                        println(String.format("  %-46s string @ %s  (symbol @ %s)",
                                bare, b.getStart().add(i), s.getAddress()));
                        stringsFound++;
                        break;
                    }
                }
                if (stringsFound > 0) {
                    break;
                }
            }
            if (stringsFound >= 6) {
                break;
            }
        }

        // Find the table: runs of consecutive references to name strings.
        println("");
        println("=== runs of consecutive name-pointer slots ===");
        TreeMap<Long, String> slots = new TreeMap<>();
        for (Symbol s : kepler) {
            Address addr = s.getAddress();
            String n = s.getName();
            String bare = n.startsWith("s_") ? n.substring(2) : n;
            int lastUs = bare.lastIndexOf('_');
            if (lastUs > 0) {
                bare = bare.substring(0, lastUs);
            }
            byte[] needle = bare.getBytes();
            for (ghidra.program.model.mem.MemoryBlock b : memory.getBlocks()) {
                if (b.isExecute()) {
                    continue;
                }
                long size = b.getSize();
                if (size > 0x2000000L) {
                    continue;
                }
                byte[] data = new byte[(int) size];
                try {
                    memory.getBytes(b.getStart(), data);
                } catch (Exception e) {
                    continue;
                }
                for (int i = 0; i + needle.length <= data.length; i++) {
                    boolean hit = true;
                    for (int j = 0; j < needle.length; j++) {
                        if (data[i + j] != needle[j]) {
                            hit = false;
                            break;
                        }
                    }
                    if (hit) {
                        slots.put(Long.valueOf(b.getStart().add(i).getOffset()), bare);
                        break;
                    }
                }
            }
        }
        List<Long> keys = new ArrayList<>(slots.keySet());
        for (int i = 0; i + 1 < keys.size(); i++) {
            long gap = keys.get(i + 1) - keys.get(i);
            if (gap <= 16) {
                println(String.format("  %s -> %s   (+%d bytes)",
                        slots.get(keys.get(i)), slots.get(keys.get(i + 1)), gap));
            }
        }
    }
}
