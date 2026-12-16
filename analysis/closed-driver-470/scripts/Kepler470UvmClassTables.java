// Dump the 470 UVM `ce_table`, `host_table` and `arch_table` with relocations.
//
// The 580 driver's public `nvidia-uvm/uvm_hal.c` carries `ce_table` and
// `host_table`; the 470 UVM module carries the same two objects.  Dumping
// them gives the 470-era class IDs for every supported architecture, which is
// the controlled comparison against the 580 table already in this repository.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.reloc.Relocation;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;

import java.util.ArrayList;
import java.util.List;

public class Kepler470UvmClassTables extends GhidraScript {

    private static final String[] TABLES = {"ce_table", "host_table", "arch_table"};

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
        for (String tableName : TABLES) {
            Symbol sym = findSymbolByName(tableName);
            if (sym == null) {
                println(tableName + ": NOT FOUND");
                continue;
            }
            Address start = sym.getAddress();
            int size = 0;
            ghidra.program.model.listing.Data data =
                    currentProgram.getListing().getDefinedDataAt(start);
            if (data != null) {
                size = (int) data.getLength();
            }
            println("=== " + tableName + " @ " + start + " size " + size + " ===");

            // Relocations tell us which words are pointers to functions.
            List<String> relocs = new ArrayList<>();
            java.util.Iterator<Relocation> relIt =
                    currentProgram.getRelocationTable().getRelocations();
            while (relIt.hasNext()) {
                Relocation r = relIt.next();
                long off = r.getAddress().subtract(start);
                if (off < 0 || off >= size) {
                    continue;
                }
                relocs.add(String.format("+0x%x->%s", off, r.getAddress()));
            }
            println("  relocations (" + relocs.size() + "):");
            for (String r : relocs) {
                println("    " + r);
            }

            // Print as u16 pairs (class-ID width) and u32 words.
            println("  u16 view:");
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i + 1 < size; i += 2) {
                Address a = start.add(i);
                int w = currentProgram.getMemory().getShort(a) & 0xffff;
                if (i % 32 == 0) {
                    sb.append("\n    " + String.format("+%04x:", i));
                }
                sb.append(String.format(" %04x", w));
            }
            println(sb.toString());
            println("");
        }

        println("=== kepler MMU geometry function names ===");
        SymbolIterator si = currentProgram.getSymbolTable().getAllSymbols(true);
        while (si.hasNext()) {
            Symbol s = si.next();
            String n = s.getName();
            if (n != null && (n.contains("kepler") || n.contains("maxwell"))
                    && n.matches(".*(entry_size|entry_offset|index_bits|page_table_depth|num_va_bits|entries_per_index).*")) {
                println("  " + n + "  @ " + s.getAddress());
            }
        }
    }
}
