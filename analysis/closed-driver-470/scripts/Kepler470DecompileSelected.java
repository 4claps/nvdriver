// Decompile selected 470 kernel-module functions so the per-chip selection
// logic (display class, copy-engine count) can be read directly.
//
// @category NVDRIVER.Kepler470

import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileResults;
import ghidra.program.model.listing.Function;

public class Kepler470DecompileSelected extends GhidraScript {

    private static final String[] TARGETS = {
        "_nv028841rm",
        "_nv028833rm",
        "_nv020953rm",
    };

    @Override
    public void run() throws Exception {
        DecompInterface decomp = new DecompInterface();
        decomp.openProgram(currentProgram);

        String[] argList = getScriptArgs();
        for (String target : TARGETS) {
            if (argList.length > 0) {
                boolean wanted = false;
                for (String a : argList) {
                    if (a.equals(target)) {
                        wanted = true;
                    }
                }
                if (!wanted) {
                    continue;
                }
            }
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
            DecompileResults res = decomp.decompileFunction(fn, 180, monitor);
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
