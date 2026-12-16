import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "oracles" / "maxwell_mmu_v1.json"


def load():
    return json.loads(FIXTURE.read_text())


def test_fixture_schema_and_provenance():
    fx = load()
    assert fx["schema"] == "nvdriver.maxwell_mmu_v1_regression_fixture.v1"
    prov = fx["provenance"]
    assert prov["kind"] == "pinned-regression"
    assert prov["base_commit"] == "ac1dd0bbb00263890f507cda1f340e8ddedc342b"
    assert "uvm_maxwell_mmu.c" in " ".join(prov["upstream_references"])
    assert "dev_mmu.h" in " ".join(prov["upstream_references"])
    # Explicitly not a C-compiled oracle.
    assert "Not a C-compiled oracle" in prov["note"]


def test_geometry_covers_gm10x_and_gm20x():
    fx = load()
    g = fx["geometry"]
    assert g["page_4k"] == 4096
    assert g["page_64k"] == 65536
    assert g["page_128k"] == 131072
    assert g["num_va_bits"] == 40
    rows = {(r["big_128k"], r["depth"], r["page_size"]): r["bits"] for r in g["index_bits"]}
    # GM20x (64k big) PDE=14, 4k PTE=14, 64k PTE=10
    assert rows[(False, 0, 0)] == 14
    assert rows[(False, 1, 4096)] == 14
    assert rows[(False, 1, 65536)] == 10
    # GM10x (128k big) PDE=13, 4k PTE=15, 128k PTE=10
    assert rows[(True, 0, 0)] == 13
    assert rows[(True, 1, 4096)] == 15
    assert rows[(True, 1, 131072)] == 10


def _u64(s):
    return int(s, 16)


def test_pte_cases_match_documented_bit_layout():
    fx = load()
    # Constants from src/nvidia/src/uvm/mmu_v1.rs (Maxwell MMU v1).
    VALID = 1 << 0
    READ_ONLY = 1 << 2
    VOL = 1 << 32
    APERTURE_VIDEO = 0 << 33
    APERTURE_PEER = 1 << 33
    APERTURE_SYS_COHERENT = 2 << 33
    WRITE_DISABLE = 1 << 63
    KIND_PITCH = 0x00

    for c in fx["pte_cases"]:
        got = _u64(c["expected"])
        assert got & VALID
        # kind field bits 36..43
        kind = (got >> 36) & 0xFF
        # peer id overlaps kind low bits in this encoding; check by case
        if c["aperture"] != "Peer":
            assert kind == KIND_PITCH
        phys_shifted = int(c["phys"], 16) >> 12
        if c["aperture"] == "SystemCoherent":
            assert (got & (3 << 33)) == APERTURE_SYS_COHERENT
            assert ((got >> 4) & 0x0FFF_FFFF) == (phys_shifted & 0x0FFF_FFFF)
        elif c["aperture"] == "Video":
            assert (got & (3 << 33)) == APERTURE_VIDEO
            assert ((got >> 4) & 0x01FF_FFFF) == (phys_shifted & 0x01FF_FFFF)
        elif c["aperture"] == "Peer":
            assert (got & (3 << 33)) == APERTURE_PEER
            assert ((got >> 29) & 0x7) == c["peer_id"]
            assert ((got >> 4) & 0x01FF_FFFF) == (phys_shifted & 0x01FF_FFFF)
        else:
            raise AssertionError(c["aperture"])

        if c["prot"] == "ReadOnly":
            assert got & READ_ONLY
            assert got & WRITE_DISABLE
        else:
            assert not (got & READ_ONLY)
            assert not (got & WRITE_DISABLE)

        if c["cached"]:
            assert not (got & VOL)
        else:
            assert got & VOL


def test_pde_and_special_cases():
    fx = load()
    PDE_APERTURE_BIG_VIDEO = 1
    PDE_APERTURE_BIG_SYS_COHERENT = 2
    PDE_APERTURE_SMALL_VIDEO = 1 << 32
    PDE_APERTURE_SMALL_SYS_COHERENT = 2 << 32
    PDE_VOL_SMALL_TRUE = 1 << 34
    PDE_VOL_BIG_TRUE = 1 << 35

    by_name = {c["name"]: c for c in fx["pde_cases"]}
    empty = _u64(by_name["empty"]["expected"])
    assert empty == 0

    big_vid = _u64(by_name["big_only_vid"]["expected"])
    assert big_vid & PDE_VOL_BIG_TRUE
    assert (big_vid & 0x3) == PDE_APERTURE_BIG_VIDEO
    assert not (big_vid & PDE_VOL_SMALL_TRUE)

    small_sys = _u64(by_name["small_only_sys"]["expected"])
    assert small_sys & PDE_VOL_SMALL_TRUE
    assert ((small_sys >> 32) & 0x3) == (PDE_APERTURE_SMALL_SYS_COHERENT >> 32)
    assert not (small_sys & PDE_VOL_BIG_TRUE)

    both = _u64(by_name["big_vid_small_sys"]["expected"])
    assert both & PDE_VOL_BIG_TRUE
    assert both & PDE_VOL_SMALL_TRUE

    s = fx["special_cases"]
    assert _u64(s["sked_reflected_pte"]) == 0x00000CA000000001
    assert _u64(s["unmapped_pte_4k"]) == 0x0
    assert _u64(s["unmapped_pte_64k"]) == 0x2
    assert _u64(s["unmapped_pte_128k"]) == 0x2
    assert _u64(s["poisoned_pte"]) == 0x800000011BAD0007
