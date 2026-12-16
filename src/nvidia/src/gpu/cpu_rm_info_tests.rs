use super::*;

fn list(entries: &[(u32, u32)]) -> [u8; 4 + 8 * 12] {
    let mut b = [0u8; 4 + 8 * 12];
    b[..4].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    for (i, (index, data)) in entries.iter().enumerate() {
        b[4 + 8 * i..8 + 8 * i].copy_from_slice(&index.to_le_bytes());
        b[8 + 8 * i..12 + 8 * i].copy_from_slice(&data.to_le_bytes());
    }
    b
}

fn data(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[8 + 8 * i..12 + 8 * i].try_into().unwrap())
}

#[test]
fn rtx4090_bus_info_of_the_615_cpu_rm() {
    // the CUDA init query of trial 615-8: GSP-RM's answers, and what stock 615 answered [O]
    let entries = [
        (0x00, 0x3),
        (0x02, 0x0),
        (0x0b, 0x0),
        (0x0f, 0xd),
        (0x10, 0x0),
        (0x2c, 0x0),
        (0x2d, 0x30_3000),
        (0x03, 0x45_7904),
        (0x06, 0x0),
    ];
    let mut b = list(&entries);
    let mut asked = 0;
    let caps = LinkCaps {
        gpu: 0x45_6904,
        root: 0x73_7904,
        gpu_ctrl_status: 0x1104_0040,
        root_ctrl_status: 0x3104_0040,
    };
    patch_bus_info_list(&mut b, 4, entries.len(), None, || {
        asked += 1;
        caps
    });
    assert_eq!(asked, 1);
    let want = [
        0x3, 0x0, 0x5, 0xd, 0x0, 0x0, 0x30_3000, 0x45_6904, 0x73_7904,
    ];
    for (i, w) in want.iter().enumerate() {
        assert_eq!(data(&b, i), *w, "entry {i}");
    }
}

#[test]
fn indices_left_to_gsp_rm_and_config_space_not_read_without_need() {
    let entries = [
        (0x2d, 0x31_3000),
        (0x0c, 0),
        (0x16, 0x1234),
        (0x04, 9),
        (0x05, 9),
    ];
    let mut b = list(&entries[..2]);
    patch_bus_info_list(&mut b, 4, 2, None, || panic!("no link caps needed"));
    assert_eq!((data(&b, 0), data(&b, 1)), (0x31_3000, 5));
    let mut b = list(&entries[2..]);
    patch_bus_info_list(&mut b, 4, 3, None, || LinkCaps {
        gpu: 7,
        root: 8,
        gpu_ctrl_status: 9,
        root_ctrl_status: 10,
    });
    assert_eq!((data(&b, 0), data(&b, 1), data(&b, 2)), (7, 8, 7));
    // a count past the buffer stops at its end
    let mut short = [0u8; 4 + 8];
    short[4] = 0x0b;
    patch_bus_info_list(&mut short, 4, 5, None, LinkCaps::default);
    assert_eq!(short[8], 5);
}

#[test]
fn gpu_info_dmabuf_capability() {
    let entries = [(0x37, 1), (0x3d, 0), (0x3a, 0), (0x48, 0xdead)];
    let mut b = list(&entries);
    patch_gpu_info_list(&mut b, 4, entries.len());
    assert_eq!(
        (data(&b, 0), data(&b, 1), data(&b, 2), data(&b, 3)),
        (1, 1, 0, 0)
    );
}

#[test]
fn gart_entries_use_the_mmu_format_without_reading_link_registers() {
    use crate::gpu::chip_arch::ArchFamily;
    for (family, low, high) in [
        (Some(ArchFamily::Maxwell2), 0x10_0000, 0),
        (Some(ArchFamily::Ampere), 0x2000_0000, 0),
        (Some(ArchFamily::Hopper), 0, 0x20),
        (None, 41, 42),
    ] {
        let mut b = list(&[(0x32, 42), (0xd, 41), (0x2d, 43)]);
        patch_bus_info_list(&mut b, 4, 3, family, || panic!("no link caps needed"));
        assert_eq!((data(&b, 0), data(&b, 1), data(&b, 2)), (high, low, 43));
    }
}

#[test]
fn bus_info_link_ctrl_status_uses_gpu_and_root_config_regs() {
    // Stock `kern_bus_ctrl.c:358-369` & `kernel_bif.c:1617-1675`:
    // 0x07 (GPU), 0x09 (UPSTREAM), 0x17 (BOARD) -> GPU LNKCTL | (LNKSTA << 16);
    // 0x08 (ROOT), 0x0a (DOWNSTREAM) -> root port LNKCTL | (LNKSTA << 16).
    let entries = [
        (BUS_INFO_INDEX_PCIE_GPU_LINK_CTRL_STATUS, 0),
        (BUS_INFO_INDEX_PCIE_ROOT_LINK_CTRL_STATUS, 0),
        (BUS_INFO_INDEX_PCIE_UPSTREAM_LINK_CTRL_STATUS, 0),
        (BUS_INFO_INDEX_PCIE_DOWNSTREAM_LINK_CTRL_STATUS, 0),
        (BUS_INFO_INDEX_PCIE_BOARD_LINK_CTRL_STATUS, 0),
        (0x2d, 0x0033_3000), // GEN_INFO stays GSP-RM's
    ];
    let mut b = list(&entries);
    let mut reads = 0;
    let regs = LinkCaps {
        gpu: 0x0045_7904,
        root: 0x0073_7904,
        gpu_ctrl_status: 0x1104_0040, // Gen4 x16 (bits 19:16=4, 25:20=16)
        root_ctrl_status: 0x3104_0040, // Root port Gen4 x16
    };
    patch_bus_info_list(&mut b, 4, entries.len(), None, || {
        reads += 1;
        regs
    });
    assert_eq!(reads, 1, "config space read lazily once per control");
    assert_eq!(data(&b, 0), regs.gpu_ctrl_status);
    assert_eq!(data(&b, 1), regs.root_ctrl_status);
    assert_eq!(data(&b, 2), regs.gpu_ctrl_status);
    assert_eq!(data(&b, 3), regs.root_ctrl_status);
    assert_eq!(data(&b, 4), regs.gpu_ctrl_status);
    assert_eq!(data(&b, 5), 0x0033_3000);
}
