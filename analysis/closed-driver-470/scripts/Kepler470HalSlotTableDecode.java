// Decode the 470 kernel module's per-chip HAL slot table.
//
// The 470 driver names its per-chip HAL bodies as string literals
// (`busCreateFbSegment_GK104`, `flcnBootstrapWithNoLoader_GK104`, ...), and
// a table of pointers to those strings selects the per-chip slots.  This
// script collects every pointer to a Kepler HAL name string, sorts them, and
// prints the table as 32-bit words with the string each pointer names, so
// the record layout can be read.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.mem.Memory;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.ReferenceIterator;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.TreeMap;

public class Kepler470HalSlotTableDecode extends GhidraScript {

    private static final String[] PROBES = {
        "busCreateFbSegment_GK104",
        "busCreatePerfBuffer_GK104",
        "busDestroyFbSegment_GK104",
        "busDestroyPerfBuffer_GK104",
        "busFlush_GK104",
        "busIFBInit_GK104",
        "busInitBar1_GK104",
        "busInitInstBlk_GK104",
        "busMapFbAperture_GK104",
        "busPerfBufferInstBlkUpdate_GK104",
        "busUnmapFbAperture_GK104",
        "busUpdateRmAperture_GK104",
        "dmaAllocMapping_GK104",
        "dmaFreeMapping_GK104",
        "dmaMapBuffer_GK104",
    };

    @Override
    public void run() throws Exception {
        Memory memory = currentProgram.getMemory();

        // Map every data address that holds a pointer to one of the probe
        // strings.
        TreeMap<Long, String> slots = new TreeMap<>();
        for (String probe : PROBES) {
            Address stringAddr = findString(probe);
            if (stringAddr == null) {
                println(probe + ": string not found");
                continue;
            }
            ReferenceIterator refs = currentProgram.getReferenceManager()
                    .getReferencesTo(stringAddr);
            while (refs.hasNext()) {
                Reference ref = refs.next();
                slots.put(Long.valueOf(ref.getFromAddress().getOffset()), probe);
            }
        }
        println("=== " + slots.size() + " pointer(s) to Kepler HAL name strings ===");

        if (slots.isEmpty()) {
            return;
        }
        long first = slots.firstKey();
        long last = slots.lastKey();
        println("  slot pointers span 0x" + Long.toHexString(first)
                + " .. 0x" + Long.toHexString(last));

        // Print the table as 32-bit words from a little before the first
        // slot to a little after the last.
        long start = (first - 0x40) & ~0x3L;
        long end = last + 0x40;
        Address addr = currentProgram.getAddressFactory()
                .getDefaultAddressSpace().getAddress(start);
        int column = 0;
        for (long off = start; off <= end; off += 4) {
            Address a = addr.add(off - start);
            int word;
            try {
                word = memory.getInt(a);
            } catch (Exception e) {
                break;
            }
            String name = slots.get(Long.valueOf(off));
            String note = name == null ? "" : "  <- " + name;
            if (column == 0) {
                println(String.format("  %s:", a));
            }
            println(String.format("    +0x%03x  0x%08x%s", off - start, word, note));
            column = (column + 1) % 4;
        }
    }

    private Address findString(String text) {
        Memory memory = currentProgram.getMemory();
        byte[] needle;
        try {
            needle = text.getBytes("US-ASCII");
        } catch (Exception e) {
            return null;
        }
        for (MemoryBlock b : memory.getBlocks()) {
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
                    return b.getStart().add(i);
                }
            }
        }
        return null;
    }
}
