// Dump the 470 kernel module's display-class selection table.
//
// `_nv028841rm` selects a per-chip display entry: it compares the incoming
// display class against the known display classes and indexes a table with
// the result, so the table at that address holds one 8-byte entry per
// display class.  This script dumps the table and the surrounding data.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;

public class Kepler470DisplayClassIndexTable extends GhidraScript {

    private static final int[] DISPLAY_CLASSES = {
        0x9170, 0x9270, 0x9470, 0x9570, 0x9770, 0x9870,
    };

    @Override
    public void run() throws Exception {
        String[] argList = getScriptArgs();
        long tableVa = argList.length > 0 ? Long.parseLong(argList[0], 16) : 0x1ed8664L;
        Address table = currentProgram.getAddressFactory()
                .getDefaultAddressSpace().getAddress(tableVa);
        if (table == null) {
            println("cannot resolve address " + Long.toHexString(tableVa));
            return;
        }

        println("=== display class index table @ " + table + " ===");
        for (int i = 0; i < 12; i++) {
            Address a = table.add(i * 8L);
            long word = currentProgram.getMemory().getLong(a) & 0xffffffffffffffffL;
            int lo = (int) (word & 0xffff);
            int hi = (int) ((word >> 16) & 0xffff);
            int q = (int) ((word >> 32) & 0xffff);
            println(String.format("  [%2d] @ %s  qword=0x%016x  u16: 0x%04x 0x%04x 0x%04x",
                    i, a, word, lo, hi, q));
        }

        println("");
        println("=== the display classes themselves ===");
        for (int cls : DISPLAY_CLASSES) {
            // Search the initialized data for a table row that names this
            // class, so its per-chip context is visible.
            println(String.format("  0x%04x", cls));
        }
    }
}

