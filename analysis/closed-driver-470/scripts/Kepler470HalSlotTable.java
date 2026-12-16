// Find the 470 kernel module's per-chip HAL slot table.
//
// The 470 driver names its per-chip HAL bodies as string literals
// (`busCreateFbSegment_GK104`, `flcnBootstrapWithNoLoader_GK104`, ...), so
// the slot table is a table of pointers to those strings.  This script
// finds every reference to a Kepler HAL name string and prints the data
// around it, so the table's layout and the chip it belongs to can be read.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Data;
import ghidra.program.model.listing.Function;
import ghidra.program.model.mem.Memory;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.ReferenceIterator;

import java.util.TreeSet;

public class Kepler470HalSlotTable extends GhidraScript {

    private static final String[] PROBES = {
        "busCreateFbSegment_GK104",
        "flcnBootstrapWithNoLoader_GK104",
        "fifoChannelAllocMem_GK104",
        "grWaitIdle_GK104",
        "fifoChannelGroupEnable_GK110",
    };

    @Override
    public void run() throws Exception {
        Memory memory = currentProgram.getMemory();

        for (String probe : PROBES) {
            // Find the string's address by scanning the initialized data.
            Address stringAddr = null;
            for (Data data : currentProgram.getListing().getDefinedData(true)) {
                if (!data.hasStringValue()) {
                    continue;
                }
                Object value = data.getValue();
                if (value instanceof String && probe.equals(value)) {
                    stringAddr = data.getAddress();
                    break;
                }
            }
            if (stringAddr == null) {
                // The string may be an untyped byte sequence; search the bytes.
                byte[] needle = probe.getBytes("US-ASCII");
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
                            stringAddr = b.getStart().add(i);
                            break;
                        }
                    }
                    if (stringAddr != null) {
                        break;
                    }
                }
            }
            if (stringAddr == null) {
                println(probe + ": string not found");
                continue;
            }
            println("=== " + probe + " @ " + stringAddr + " ===");

            ReferenceIterator refs = currentProgram.getReferenceManager()
                    .getReferencesTo(stringAddr);
            TreeSet<String> sites = new TreeSet<>();
            while (refs.hasNext()) {
                Reference ref = refs.next();
                Function fn = currentProgram.getFunctionManager()
                        .getFunctionContaining(ref.getFromAddress());
                sites.add(String.format("  from %s  in %s",
                        ref.getFromAddress(), fn == null ? "<no-fn>" : fn.getName()));
            }
            for (String site : sites) {
                println(site);
            }

            // Print the 64 bytes around the reference site, as u64s: a slot
            // table of (name pointer, function pointer) pairs shows up here.
            for (Reference ref : currentProgram.getReferenceManager()
                    .getReferencesTo(stringAddr)) {
                Address from = ref.getFromAddress();
                Address base = from.subtract(from.getOffset() % 8L);
                println("    data around " + from + ":");
                for (int i = -4; i <= 4; i++) {
                    Address a = base.add(i * 8L);
                    try {
                        long word = memory.getLong(a) & 0xffffffffffffffffL;
                        String note = "";
                        if ((word & 0xffffffffL) == (stringAddr.getOffset() & 0xffffffffL)) {
                            note = "  <- name";
                        }
                        println(String.format("      %s  0x%016x%s", a, word, note));
                    } catch (Exception e) {
                        // unmapped
                    }
                }
            }
            println("");
        }
    }
}
