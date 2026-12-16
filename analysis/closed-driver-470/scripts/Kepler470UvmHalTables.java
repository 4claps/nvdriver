// Dump the 470 UVM `host_table` and `ce_table` with their class IDs.
//
// The 580 driver's public `nvidia-uvm/uvm_hal.c` carries `host_table` and
// `ce_table`; the 470 UVM module carries the same two objects.  Each table
// holds one entry per supported architecture, and each entry names that
// architecture's RM class IDs.
//
// The class IDs are the primary source for the Kepler class quad, and the
// Pascal / Volta / Ampere entries give the controlled comparison against the
// 580 table already in this repository.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.reloc.Relocation;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;

import java.util.ArrayList;
import java.util.List;
import java.util.TreeMap;

public class Kepler470UvmHalTables extends GhidraScript {

    private static final int[] ROLE_BYTES = {0x6f, 0x97, 0xb5, 0xc0};

    private static String roleName(int role) {
        switch (role) {
            case 0x6f: return "channel";
            case 0x97: return "graphics";
            case 0xb5: return "copy";
            case 0xc0: return "compute";
            default: return "role?";
        }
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

    private Symbol findSymbolByAddress(Address address) {
        return currentProgram.getSymbolTable().getPrimarySymbol(address);
    }

    /**
     * Size of a data object.  Ghidra 12.2's {@code Symbol} has no size
     * accessor, so the byte length is read from the ELF symbol table.
     */
    private int dataSizeAt(Address address, String symbolName) {
        ghidra.program.model.listing.Data data =
                currentProgram.getListing().getDefinedDataAt(address);
        if (data != null && data.getLength() > 4) {
            return (int) data.getLength();
        }
        return elfSymbolSize(symbolName);
    }

    /** Read an object's byte size out of the ELF symbol table via readelf. */
    private int elfSymbolSize(String symbolName) {
        try {
            ProcessBuilder pb = new ProcessBuilder(
                    "readelf", "-sW", currentProgram.getExecutablePath());
            pb.redirectErrorStream(true);
            Process proc = pb.start();
            java.io.BufferedReader reader = new java.io.BufferedReader(
                    new java.io.InputStreamReader(proc.getInputStream()));
            String line;
            while ((line = reader.readLine()) != null) {
                String[] f = line.trim().split("\\s+");
                if (f.length < 8) {
                    continue;
                }
                if (!f[f.length - 1].equals(symbolName)) {
                    continue;
                }
                try {
                    return Integer.parseInt(f[2], 16);
                } catch (NumberFormatException e) {
                    return 0;
                }
            }
            proc.waitFor();
        } catch (Exception e) {
            println("readelf failed: " + e.getMessage());
        }
        return 0;
    }

    @Override
    public void run() throws Exception {
        for (String tableName : new String[]{"host_table", "ce_table", "arch_table"}) {
            Symbol sym = findSymbolByName(tableName);
            if (sym == null) {
                println(tableName + ": NOT FOUND");
                continue;
            }
            Address start = sym.getAddress();
            int size = dataSizeAt(start, tableName);
            if (size <= 0) {
                println(tableName + ": no defined data at " + start);
                continue;
            }
            println("=== " + tableName + " @ " + start + " size " + size + " ===");

            // Relocations identify the function-pointer slots.
            TreeMap<Long, String> relocs = new TreeMap<>();
            java.util.Iterator<Relocation> relIt =
                    currentProgram.getRelocationTable().getRelocations();
            while (relIt.hasNext()) {
                Relocation r = relIt.next();
                long off = r.getAddress().subtract(start);
                if (off < 0 || off >= size) {
                    continue;
                }
                // Ghidra 12.2 dropped Relocation.getSymbol(); resolve the
                // target by looking the address up in the symbol table.
                String target = "?";
                Symbol targetSym = findSymbolByAddress(r.getAddress());
                if (targetSym != null) {
                    target = targetSym.getName();
                }
                relocs.put(off, target);
            }
            for (java.util.Map.Entry<Long, String> e : relocs.entrySet()) {
                println(String.format("  reloc +0x%04x -> %s", e.getKey(), e.getValue()));
            }

            // Every u16 in the table that looks like a class ID.
            TreeMap<Integer, TreeMap<Integer, Integer>> byInstance = new TreeMap<>();
            List<String> classIdSites = new ArrayList<>();
            for (int off = 0; off + 1 < size; off += 2) {
                Address a = start.add(off);
                int cls = currentProgram.getMemory().getShort(a) & 0xffff;
                int role = cls & 0xff;
                boolean roleOk = false;
                for (int r : ROLE_BYTES) {
                    if (r == role) {
                        roleOk = true;
                        break;
                    }
                }
                if (!roleOk || (cls >> 8) == 0) {
                    continue;
                }
                byInstance.computeIfAbsent(Integer.valueOf(cls >> 8),
                        k -> new TreeMap<Integer, Integer>());
                byInstance.get(Integer.valueOf(cls >> 8)).merge(Integer.valueOf(role),
                        Integer.valueOf(1),
                        (java.util.function.BiFunction<Integer, Integer, Integer>)
                                (x, y) -> x.intValue() + y.intValue());
                classIdSites.add(String.format("+0x%04x 0x%04x %s", off, cls, roleName(role)));
            }
            println("  class-ID shaped u16s by chip instance:");
            for (java.util.Map.Entry<Integer, TreeMap<Integer, Integer>> e
                    : byInstance.entrySet()) {
                StringBuilder sb = new StringBuilder();
                for (java.util.Map.Entry<Integer, Integer> r : e.getValue().entrySet()) {
                    sb.append(String.format(" %s(0x%02x)x%d", roleName(r.getKey()),
                            r.getKey(), r.getValue()));
                }
                println(String.format("    0x%02x:%s", e.getKey(), sb));
            }            for (String site : classIdSites) {
                println("    " + site);
            }
            println("");
        }

        // The per-arch init functions name the HAL entry for each family.
        println("=== per-arch init function bodies (class ID words) ===");
        for (String name : new String[]{
                "uvm_hal_kepler_arch_init_properties",
                "uvm_hal_maxwell_arch_init_properties",
                "uvm_hal_pascal_arch_init_properties",
                "uvm_hal_volta_arch_init_properties",
                "uvm_hal_turing_arch_init_properties",
                "uvm_hal_ampere_arch_init_properties"}) {
            Symbol sym = findSymbolByName(name);
            if (sym == null) {
                continue;
            }
            Function fn = currentProgram.getFunctionManager().getFunctionAt(sym.getAddress());
            if (fn == null) {
                continue;
            }
            InstructionIterator it = currentProgram.getListing()
                    .getInstructions(fn.getBody(), true);
            while (it.hasNext()) {
                Instruction insn = it.next();
                String mn = insn.getMnemonicString();
                if (!mn.startsWith("MOV") && !mn.startsWith("CMP")) {
                    continue;
                }
                for (int i = 0; i < insn.getNumOperands(); i++) {
                    Address ref = insn.getAddress(i);
                    if (ref == null) {
                        continue;
                    }
                    try {
                        int v = currentProgram.getMemory().getShort(ref) & 0xffff;
                        int role = v & 0xff;
                        boolean roleOk = false;
                        for (int r : ROLE_BYTES) {
                            if (r == role) {
                                roleOk = true;
                                break;
                            }
                        }
                        if (!roleOk || (v >> 8) == 0) {
                            continue;
                        }
                        println(String.format("  %-42s %s %s -> class 0x%04x (%s)",
                                name, mn, ref, v, roleName(role)));
                    } catch (Exception e) {
                        // not a constant address
                    }
                }
            }
        }
    }
}
