// Print the 470 kernel module's firmware interface.
//
// The 470 driver declares only `gsp.bin` in its `.modinfo` and embeds no
// firmware payload, but it exports `nv_put_firmware` / `nv_get_firmware`.
// This script prints those functions so the delivery mechanism (who supplies
// the falcon microcode) can be read directly.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileResults;
import ghidra.program.model.listing.Function;

public class Kepler470FirmwareInterface extends GhidraScript {

    private static final String[] TARGETS = {
        "nv_put_firmware",
        "nv_get_firmware",
        "nv_firmware_path",
        "nv_is_rm_firmware_active",
    };

    @Override
    public void run() throws Exception {
        DecompInterface decomp = new DecompInterface();
        decomp.openProgram(currentProgram);

        for (String target : TARGETS) {
            Function fn = null;
            for (Function f : currentProgram.getFunctionManager().getFunctions(true)) {
                if (target.equals(f.getName())) {
                    fn = f;
                    break;
                }
            }
            if (fn == null) {
                println(target + ": not found");
                continue;
            }
            println("=== " + target + " @ " + fn.getEntryPoint() + " ===");
            DecompileResults res = decomp.decompileFunction(fn, 120, monitor);
            if (res != null && res.decompileCompleted()) {
                println(res.getDecompiledFunction().getC());
            } else {
                println("  decompile failed: "
                        + (res == null ? "null" : res.getErrorMessage()));
            }
            println("");
        }
        decomp.dispose();
    }
}
