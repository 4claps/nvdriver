// Locate the 470 kernel module's RM class table and dump its class IDs.
//
// The 580 driver carries its class table as 279 records in `.data` at
// `+0xb620` (see `analysis/closed-driver-580/uvm.md`).  The 470 driver
// carries the same structure.  A class record starts with a 16-bit class ID,
// so scanning `.data` for runs of 16-bit values that look like RM class IDs
// locates the table.
//
// The role byte of a class ID is stable across driver generations
// (`0x6f` channel, `0x97` graphics, `0xb5` copy, `0xc0` compute); the high
// byte is the chip instance, so one table row = one chip family.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.mem.MemoryBlock;

import java.util.ArrayList;
import java.util.List;

public class Kepler470ClassTable extends GhidraScript {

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

    @Override
    public void run() throws Exception {
        List<MemoryBlock> blocks = new ArrayList<>();
        for (MemoryBlock b : currentProgram.getMemory().getBlocks()) {
            // The 580 driver's class table lives in `.data` (writable), so
            // writable blocks must be included; executable blocks are code.
            if (b.isExecute()) {
                continue;
            }
            blocks.add(b);
            println(String.format("  block %-20s start=%s size=0x%x write=%s exec=%s",
                    b.getName(), b.getStart(), b.getSize(), b.isWrite(), b.isExecute()));
        }
        println("");

        for (MemoryBlock b : blocks) {
            long size = b.getSize();
            if (size > 0x8000000L) {
                println("skipping huge block " + b.getName());
                continue;
            }
            byte[] data = new byte[(int) size];
            try {
                currentProgram.getMemory().getBytes(b.getStart(), data);
            } catch (Exception e) {
                // Uninitialized or partially mapped block: read what we can.
                println("partial read of " + b.getName() + ": " + e.getMessage());
                continue;
            }

            // Find runs of class-ID-shaped u16 values at 4-byte stride.
            List<int[]> hits = new ArrayList<>(); // {offset, classId}
            for (int off = 0; off + 1 < data.length; off += 4) {
                int cls = (data[off] & 0xff) | ((data[off + 1] & 0xff) << 8);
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
                hits.add(new int[]{off, cls});
            }
            if (hits.size() < 3) {
                continue;
            }

            // Group into runs where consecutive hits are <= 12 bytes apart.
            List<List<int[]>> runs = new ArrayList<>();
            List<int[]> cur = new ArrayList<>();
            cur.add(hits.get(0));
            for (int i = 1; i < hits.size(); i++) {
                if (hits.get(i)[0] - cur.get(cur.size() - 1)[0] <= 12) {
                    cur.add(hits.get(i));
                } else {
                    runs.add(cur);
                    cur = new ArrayList<>();
                    cur.add(hits.get(i));
                }
            }
            runs.add(cur);

            for (List<int[]> run : runs) {
                if (run.size() < 3) {
                    continue;
                }
                // A class table has MANY distinct class IDs (279 in the 580
                // driver).  Require high diversity to reject string noise.
                java.util.Set<Integer> distinct = new java.util.HashSet<>();
                for (int[] h : run) {
                    distinct.add(h[1]);
                }
                if (distinct.size() < 8) {
                    continue;
                }
                println(String.format(
                        "== %s+0x%x  run of %d records, %d distinct class IDs ==",
                        b.getName(), run.get(0)[0], run.size(), distinct.size()));
                StringBuilder sb = new StringBuilder();
                for (int[] h : run) {
                    sb.append(String.format(" %04x", h[1]));
                    if (sb.length() > 110) {
                        println("    " + sb);
                        sb.setLength(0);
                    }
                }
                if (sb.length() > 0) {
                    println("    " + sb);
                }
                // Group by chip instance.
                java.util.TreeMap<Integer, java.util.TreeSet<Integer>> byInstance =
                        new java.util.TreeMap<>();
                for (int[] h : run) {
                    byInstance.computeIfAbsent(h[1] >> 8, k -> new java.util.TreeSet<>())
                            .add(h[1]);
                }
                println("    by chip instance:");
                for (java.util.Map.Entry<Integer, java.util.TreeSet<Integer>> e
                        : byInstance.entrySet()) {
                    StringBuilder rs = new StringBuilder();
                    for (int c : e.getValue()) {
                        rs.append(String.format(" 0x%04x(%s)", c, roleName(c & 0xff)));
                    }
                    println(String.format("      0x%02x:%s", e.getKey(), rs));
                }
                println("");
            }
        }
    }
}
