// Dump the 470 kernel module's per-chip HAL slot table.
//
// `_nv036857rm` fills one 16-byte slot per architecture at
// `base + 0x100`, `base + 0x110`, ... `base + 0x180`, each holding the
// pointer to that chip's function table.  The slot index *is* the legacy
// `PMC_BOOT_0` architecture value, so the table both confirms the
// architecture encoding and names the Kepler table.
//
// This script reads the stores out of the function's instruction stream and
// then dumps the Kepler table's entries, decoding each as a (name,
// implementation) pair.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.mem.Memory;
import ghidra.program.model.mem.MemoryBlock;

import java.util.ArrayList;
import java.util.List;
import java.util.TreeMap;

public class Kepler470PerChipHalTables extends GhidraScript {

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

    private String readCString(long offset) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 96; i++) {
            try {
                int b = memory.getByte(currentProgram.getAddressFactory()
                        .getDefaultAddressSpace().getAddress(offset + i)) & 0xff;
                if (b == 0) {
                    break;
                }
                sb.append((char) b);
            } catch (Exception e) {
                break;
            }
        }
        return sb.toString();
    }

    @Override
    public void run() throws Exception {
        memory = currentProgram.getMemory();
        for (MemoryBlock b : memory.getBlocks()) {
            if (b.isExecute()) {
                codeBlocks.add(b);
            }
        }

        Function fn = null;
        for (Function f : currentProgram.getFunctionManager().getFunctions(true)) {
            if ("_nv036857rm".equals(f.getName())) {
                fn = f;
                break;
            }
        }
        if (fn == null) {
            println("_nv036857rm not found");
            return;
        }

        // The stores: `MOV qword ptr [RDX + 0x1X0], <pointer>`.
        TreeMap<Integer, Long> tables = new TreeMap<>();
        InstructionIterator it = currentProgram.getListing()
                .getInstructions(fn.getBody(), true);
        while (it.hasNext()) {
            Instruction insn = it.next();
            if (!insn.getMnemonicString().startsWith("MOV")) {
                continue;
            }
            String dest = insn.getDefaultOperandRepresentation(0);
            int open = dest.indexOf("+ 0x");
            if (open < 0) {
                continue;
            }
            int arch;
            try {
                arch = Integer.parseInt(dest.substring(open + 4,
                        dest.indexOf(']', open)).trim(), 16);
            } catch (Exception e) {
                continue;
            }
            if (arch < 0x100 || arch > 0x180 || (arch & 0xf) != 0) {
                continue;
            }
            // The source is a 32-bit immediate in the instruction.
            long pointer = 0;
            for (int op = 1; op < insn.getNumOperands(); op++) {
                for (Object obj : insn.getOpObjects(op)) {
                    if (obj instanceof ghidra.program.model.scalar.Scalar) {
                        pointer = ((ghidra.program.model.scalar.Scalar) obj)
                                .getUnsignedValue();
                    }
                }
            }
            if (pointer != 0) {
                tables.put(Integer.valueOf(arch), Long.valueOf(pointer));
            }
        }

        println("=== per-architecture HAL table pointers (_nv036857rm) ===");
        for (java.util.Map.Entry<Integer, Long> e : tables.entrySet()) {
            println(String.format("  arch 0x%03x  table @ 0x%x",
                    e.getKey().intValue(), e.getValue().longValue()));
        }

        Long kepler = tables.get(Integer.valueOf(0x100));
        if (kepler == null) {
            println("  Kepler (0x100) table not found");
            return;
        }

        println("");
        println("=== Kepler (0x100) HAL table @ 0x" + Long.toHexString(kepler) + " ===");
        Address table = currentProgram.getAddressFactory().getDefaultAddressSpace()
                .getAddress(kepler.longValue());
        for (int i = 0; i < 80; i++) {
            Address a = table.add(i * 16L);
            long namePtr;
            long fnPtr;
            try {
                namePtr = memory.getLong(a) & 0xffffffffffffffffL;
                fnPtr = memory.getLong(a.add(8)) & 0xffffffffffffffffL;
            } catch (Exception e) {
                break;
            }
            String name = (namePtr != 0 && namePtr < 0x2000000L)
                    ? readCString(namePtr) : "";
            String fnNote = isCode(fnPtr) ? "code" : "";
            println(String.format("  [%2d] @ %s  name=0x%x %-42s fn=0x%x %s",
                    i, a, namePtr, name.isEmpty() ? "-" : name, fnPtr, fnNote));
            if (name.isEmpty() && fnPtr == 0) {
                break;
            }
        }
    }
}
