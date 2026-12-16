use nv_rs_core::gpu::{
    chip_arch::ArchFamily as A,
    display::{DisplayProfile, MediaEngineProfile},
    multi_gpu::{arch_nvlink_uvm_type, nvlink_line_rate_mbps},
    nvlink::{encode_caps, NvlinkProfile, CAPS_PARAMS_BYTES},
};
fn main() {
    for f in [
        A::Maxwell1,
        A::Maxwell2,
        A::Pascal,
        A::Volta,
        A::Turing,
        A::Ampere,
        A::Ada,
        A::Hopper,
        A::Blackwell1,
        A::Blackwell2,
        A::Rubin,
    ] {
        println!(
            "{f:?} {:?} {}",
            DisplayProfile::for_family(f),
            DisplayProfile::opt_display_fuse_reg(f)
        );
        for i in (0..16).chain([u32::MAX]) {
            println!(
                "{f:?}/{i} {:?} {:?}",
                DisplayProfile::for_chip(f, 0, i),
                MediaEngineProfile::for_chip(f, i)
            );
        }
        let p = NvlinkProfile::for_family(f);
        for n in (0..=64).chain([u32::MAX]) {
            println!(
                "{f:?}/{n} {:?} {:?}",
                arch_nvlink_uvm_type(f),
                nvlink_line_rate_mbps(f, n)
            );
        }
        for (discovered, enabled) in [(0, 0), (0x3f, 0x2), (u64::MAX, u64::MAX)] {
            let mut out = [0; CAPS_PARAMS_BYTES];
            let result = encode_caps(p, discovered, enabled, &mut out);
            println!("{f:?} {p:?} {result:?} {out:?}");
        }
    }
}
