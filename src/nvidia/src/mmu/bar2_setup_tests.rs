extern crate std;
use super::*;
use std::collections::{BTreeMap, VecDeque};
use std::format;
use std::string::String;
use std::vec::Vec;

/// Inputs of 0000:b3:00.0 as the original driver used them in the transcript.
fn v100() -> Inputs {
    Inputs {
        visible_limit: 0x1ff_ffff,
        hidden_base: 0x200_0000,
        hidden_limit: 0xa09_0fff,
        rm_aperture_limit: 0xff_ffff,
        reserved_base: 0x7_fffa_0000,
        default_window: 0x7_fff0_0000,
        flush_page: 0x7_fdf7_f000,
        verify_page: 0x7_fdf7_e000,
    }
}

/// Framebuffer words behind PRAMIN and behind BAR2, the latter reached by
/// walking the page levels from the bound instance block as the GPU would.
struct Model {
    window: u32,
    block: u32,
    block_reads: VecDeque<u32>,
    fb: BTreeMap<u64, u32>,
    trace: Vec<String>,
    bind: VecDeque<u32>,
    bind_register_error: Option<NvStatus>,
    flush: VecDeque<u32>,
    mmu: VecDeque<u32>,
    checks: VecDeque<u32>,
    corrupt_bar2_read: usize,
    bar2_reads: usize,
    cache_status: Option<NvStatus>,
}
impl Model {
    fn new(window: u32) -> Self {
        Self {
            window,
            block: 0,
            block_reads: VecDeque::new(),
            fb: BTreeMap::new(),
            trace: Vec::new(),
            bind: VecDeque::new(),
            bind_register_error: None,
            flush: VecDeque::new(),
            mmu: VecDeque::new(),
            checks: VecDeque::new(),
            corrupt_bar2_read: 0,
            bar2_reads: 0,
            cache_status: None,
        }
    }
    fn word(&self, address: u64) -> u32 {
        self.fb.get(&address).copied().unwrap_or(0)
    }
    fn entry(&self, address: u64) -> u64 {
        u64::from(self.word(address)) | u64::from(self.word(address + 4)) << 32
    }
    fn translate(&self, offset: u32) -> Option<u64> {
        if self.block >> 30 != 3 {
            return None;
        }
        let va = u64::from(offset);
        let block = u64::from(self.block & 0x0fff_ffff) << 12;
        if va > self.entry(block + 0x208) {
            return None;
        }
        let mut table = self.entry(block + 0x200) & !0xfff;
        for (shift, bits) in [(47, 2), (38, 9), (29, 9)] {
            let entry = self.entry(table + ((va >> shift) & ((1 << bits) - 1)) * 8);
            if entry & 6 != 2 {
                return None;
            }
            table = (entry >> 8) << 12;
        }
        let entry = self.entry(table + ((va >> 21) & 0xff) * 16 + 8);
        if entry & 6 != 2 {
            return None;
        }
        let entry = self.entry(((entry >> 8) << 12) + ((va >> 12) & 0x1ff) * 8);
        (entry & 7 == 1).then_some(((entry >> 8) << 12) + (va & 0xfff))
    }
    fn pramin(&self, offset: u32) -> u64 {
        (u64::from(self.window & 0xff_ffff) << 16) + u64::from(offset - PRAMIN)
    }
    fn registers(&self) -> Vec<String> {
        self.trace
            .iter()
            .filter(|token| token.starts_with("r:") || token.starts_with("w:"))
            .cloned()
            .collect()
    }
}
impl Io for Model {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let value = match offset {
            WINDOW => self.window,
            BAR2_BLOCK => self.block_reads.pop_front().unwrap_or(self.block),
            BIND_STATUS => {
                if let Some(error) = self.bind_register_error {
                    return Err(error);
                }
                self.bind.pop_front().unwrap_or(0)
            }
            FLUSH => self.flush.pop_front().unwrap_or(0),
            MMU_CONTROL => self.mmu.pop_front().unwrap_or(0x20_8001),
            0x70_0000..=0x7f_ffff => self.word(self.pramin(offset)),
            _ => panic!("unexpected register {offset:x}"),
        };
        self.trace.push(format!("r:{offset:x}:{value:x}"));
        Ok(value)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        match offset {
            WINDOW => self.window = value,
            BAR2_BLOCK => self.block = value,
            FLUSH | MMU_INVALIDATE_PDB | MMU_INVALIDATE_PDB_HIGH | MMU_INVALIDATE => {}
            0x70_0000..=0x7f_ffff => {
                self.fb.insert(self.pramin(offset), value);
            }
            _ => panic!("unexpected register {offset:x}"),
        }
        self.trace.push(format!("w:{offset:x}:{value:x}"));
        Ok(())
    }
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let address = self
            .translate(offset)
            .expect("BAR2 read of an unmapped page");
        self.bar2_reads += 1;
        let mut value = self.word(address);
        if self.bar2_reads == self.corrupt_bar2_read {
            value ^= 0x100;
        }
        self.trace.push(format!("R:{offset:x}:{value:x}"));
        Ok(value)
    }
    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        let address = self
            .translate(offset)
            .expect("BAR2 write of an unmapped page");
        self.fb.insert(address, value);
        self.trace.push(format!("W:{offset:x}:{value:x}"));
        Ok(())
    }
    fn write_combine_flush(&mut self) {
        self.trace.push("f".into());
    }
    fn timeout_start(&mut self, wait: Wait) {
        self.trace.push(start_tokens(wait).into());
    }
    fn timeout_check(&mut self, wait: Wait) -> NvStatus {
        let status = self.checks.pop_front().unwrap_or(0);
        self.trace.push(format!("tc:{:x}:{status:x}", wait.line()));
        NvStatus(status)
    }
    fn l2_invalidate_evict(&mut self, flags: u32) -> Result<(), NvStatus> {
        self.trace.push(format!("L:{flags:x}"));
        self.cache_status.map_or(Ok(()), Err)
    }
}
fn start_tokens(wait: Wait) -> &'static str {
    match wait {
        Wait::Bind => "ts:0",
        Wait::Flush => "tr ts:0",
        Wait::InvalidateQueue => "ts:105",
        Wait::InvalidateAck => unreachable!(),
    }
}
fn primed(register: u32) -> pramin::Window {
    let mut window = pramin::Window::new();
    window.observe_window(register).unwrap();
    window
}

#[test]
fn v100_layout_is_the_one_in_the_physical_transcript() {
    let plan = Plan::new(v100()).unwrap();
    assert_eq!(plan.va_limit(), 0xa09_0fff);
    assert_eq!(plan.bar1_instance_block(), 0x7_fffa_0000);
    assert_eq!(plan.instance_block(), 0x7_fffa_1000);
    assert_eq!(plan.page_directory(), 0x7_fffa_2000);
    assert_eq!(plan.page_tables(), 0x7_fffa_6000);
    assert_eq!((plan.directory_count(), plan.table_count()), (4, 81));
    assert_eq!(plan.reserved_end_offset(), 0x5_7000);
    assert_eq!(plan.level_pages(), 85);
    assert_eq!(plan.page_levels_va(), 0xfa_a000);
    assert_eq!(plan.flush_va(), 0xfa_9000);
    assert_eq!(plan.bar2_mapping_bytes(), 0x100_0000);
    // Entry of the first page-level page: table 7 at 0x7fffad000, index 426.
    assert_eq!(plan.entry(0xfa_a000), Ok(0x7_fffa_dd50));
    assert_eq!(plan.entry(0xa09_0000), Ok(0x7_ffff_6480));
}

#[test]
fn v100_sequence_shape_and_working_translation() {
    let plan = Plan::new(v100()).unwrap();
    let mut model = Model::new(0x7fff0);
    let mut window = primed(0x7fff0);
    init_locked(&mut model, &mut window, &plan).unwrap();
    let registers = model.registers();
    assert_eq!(
        registers[..4],
        [
            "r:1700:7fff0",
            "w:1700:7fffa",
            "r:1700:7fffa",
            "w:1700:7fffa"
        ]
    );
    assert_eq!(registers[4], "w:702000:0");
    // 1,024 words clear the root directory; the instance block follows.
    assert_eq!(
        registers[1028..1032],
        [
            "w:701208:a090fff",
            "w:70120c:0",
            "w:701204:7",
            "w:701200:fffa2c00"
        ]
    );
    assert_eq!(registers[1032], "w:702000:7fffa302");
    assert_eq!(registers[1034], "w:703000:7fffa402");
    assert_eq!(registers[1036], "w:704000:7fffa502");
    assert_eq!(
        registers[1038..1042],
        [
            "w:705000:0",
            "w:705004:0",
            "w:705008:7fffa602",
            "w:70500c:0"
        ]
    );
    let sparse = registers
        .iter()
        .filter(|token| token.ends_with(":8") && token.starts_with("w:7"))
        .count();
    assert_eq!(sparse, 41_105);
    assert!(registers.contains(&"w:1714:c07fffa1".into()));
    assert!(registers.contains(&"w:70dd50:7fffa201".into()));
    assert!(registers.contains(&"w:70dff0:7ffff601".into()));
    assert_eq!(
        registers
            .iter()
            .filter(|token| *token == "w:100cbc:80000005")
            .count(),
        4
    );
    assert_eq!(model.window, 0x7fff0);
    // BAR2 accesses in the order of the full physical trace (which has no
    // values for the three entry stores).
    let through_bar2: Vec<&str> = model
        .trace
        .iter()
        .filter(|token| token.starts_with("R:") || token.starts_with("W:"))
        .map(String::as_str)
        .collect();
    assert_eq!(
        through_bar2,
        [
            "W:fb5d48:7fdf7f01",
            "W:fb5d4c:0",
            "W:fae000:7fdf7e01",
            "W:fae004:0",
            "R:fa9000:0",
            "W:0:abcdabcd",
            "W:4:abcdabcd",
            "W:8:abcdabcd",
            "W:c:abcdabcd",
            "R:fa9000:0",
            "R:0:abcdabdd",
            "R:4:abcdabdd",
            "R:8:abcdabdd",
            "R:c:abcdabdd",
            "R:fa9000:0",
            "W:fae000:8",
            "W:fae004:0",
            "R:fa9000:0"
        ]
    );
    // The page levels are visible through BAR2 and the test entry is sparse again.
    assert_eq!(model.translate(0xfa_a000), Some(0x7_fffa_2000));
    assert_eq!(model.translate(0xff_efff), Some(0x7_ffff_6fff));
    assert_eq!(model.translate(0xfa_9004), Some(0x7_fdf7_f004));
    assert_eq!(model.translate(0), None);
    assert_eq!(model.entry(plan.entry(0).unwrap()), SPARSE_PTE);
    assert_eq!(model.word(0x7_fdf7_e000), PATTERN + 0x10);
    // Physical mode again, window at its default.
    teardown(&mut model, &mut window, &plan).unwrap();
    assert_eq!(model.block, 0x407f_ffa1);
    assert_eq!(model.translate(0xfa_a000), None);
}

fn small() -> Inputs {
    Inputs {
        visible_limit: 0x3f_ffff,
        hidden_base: 0x40_0000,
        hidden_limit: 0x50_0fff,
        rm_aperture_limit: 0x3f_ffff,
        ..v100()
    }
}

#[test]
fn failed_comparison_removes_the_test_mapping_and_reports_the_stage() {
    let plan = Plan::new(small()).unwrap();
    // BAR2 reads: flush before the test, flush after the PRAMIN stores, then
    // the four readbacks.
    for (read, check) in [(3, 0), (6, 3)] {
        let mut model = Model::new(0x7fff0);
        model.corrupt_bar2_read = read;
        let mut window = primed(0x7fff0);
        assert_eq!(
            init_locked(&mut model, &mut window, &plan),
            Err(Error::Verify(Check::PraminToBar2(check)))
        );
        assert_eq!(model.translate(0), None);
        assert_eq!(model.trace.last().unwrap(), "r:100c80:208001");
    }
    let mut model = Model::new(0x7fff0);
    model.cache_status = Some(NvStatus(0x55));
    let mut window = primed(0x7fff0);
    assert_eq!(
        init_locked(&mut model, &mut window, &plan),
        Err(Error::Cache(NvStatus(0x55)))
    );
    assert_eq!(model.translate(0), None);
    // The original leaves the window at the test page on this path, with its
    // cached base still naming the default, so selecting the default is a no-op.
    assert_eq!(model.window, 0x7fdf7);
    set_default_window(&mut model, &mut window, &plan).unwrap();
    assert_eq!(model.window, 0x7fdf7);
    teardown(&mut model, &mut window, &plan).unwrap();
    assert_eq!(model.window, 0x7fff0);
}

#[test]
fn checked_unbind_waits_for_bar2_pending_and_outstanding() {
    for busy in [4, 8] {
        let mut model = Model::new(0x7fff0);
        model.block = 0x8000_0100;
        model.bind = [busy, busy].into();
        model.checks = [TIMEOUT.0].into();
        assert_eq!(unbind_checked(&mut model), Err(Error::Timeout(Wait::Bind)));
        assert_eq!(model.block, 0x100);

        model.bind = [busy, 3].into();
        assert_eq!(unbind_checked(&mut model), Ok(()));
    }

    let mut model = Model::new(0x7fff0);
    model.bind_register_error = Some(NvStatus::INVALID_ARGUMENT);
    assert_eq!(
        unbind_checked(&mut model),
        Err(Error::Register(NvStatus::INVALID_ARGUMENT))
    );
}

#[test]
fn checked_unbind_validates_both_bar2_block_reads() {
    let bound = 0x8000_0100;
    for invalid in [0xbad0_0000, 0xbadf_1230, u32::MAX] {
        let mut model = Model::new(0x7fff0);
        model.block = invalid;
        assert_eq!(
            unbind_checked(&mut model),
            Err(Error::Register(INVALID_STATE))
        );
        assert_eq!(model.trace, [format!("r:1714:{invalid:x}")]);

        let mut model = Model::new(0x7fff0);
        model.block_reads = [bound, invalid].into();
        assert_eq!(
            unbind_checked(&mut model),
            Err(Error::Register(INVALID_STATE))
        );
        assert_eq!(
            model.trace,
            [
                "r:1714:80000100".into(),
                "w:1714:100".into(),
                format!("r:1714:{invalid:x}")
            ]
        );
    }

    let mut model = Model::new(0x7fff0);
    model.block_reads = [bound, bound].into();
    assert_eq!(
        unbind_checked(&mut model),
        Err(Error::Register(NvStatus::STATE_IN_USE))
    );
}

#[test]
fn checked_unbind_rejects_pri_status_before_using_the_busy_mask() {
    for invalid in [0xbad0_0000, 0xbadf_1230, u32::MAX] {
        let mut model = Model::new(0x7fff0);
        model.block = 0x8000_0100;
        model.bind = [4, invalid, 3].into();
        assert_eq!(
            unbind_checked(&mut model),
            Err(Error::Register(crate::rmapi::status::INVALID_STATE))
        );
        assert_eq!(model.bind.front(), Some(&3));
        assert_eq!(unbind_checked(&mut model), Ok(()));
    }
}

#[test]
fn polling_loops_stop_as_the_original_does() {
    let plan = Plan::new(small()).unwrap();
    let run = |model: &mut Model| init_locked(model, &mut primed(0x7fff0), &plan);
    let mut model = Model::new(0x7fff0);
    model.bind = [4, 8].into();
    model.checks = [0x65].into();
    assert_eq!(run(&mut model), Err(Error::Timeout(Wait::Bind)));
    assert_eq!(
        model.trace[model.trace.len() - 3..],
        ["r:1710:4", "tc:15d8:65", "r:1710:8"]
    );
    // An expired check is only acted on when the next read is still busy.
    let mut model = Model::new(0x7fff0);
    model.bind = [4, 0].into();
    model.checks = [0x65].into();
    assert_eq!(run(&mut model), Ok(()));
    let mut model = Model::new(0x7fff0);
    model.flush = [1, 1].into();
    model.checks = [0x65].into();
    assert_eq!(run(&mut model), Err(Error::Timeout(Wait::Flush)));
    let mut model = Model::new(0x7fff0);
    model.mmu = [0x8000].into();
    model.checks = [0x10].into();
    assert_eq!(
        run(&mut model),
        Err(Error::Wait(Wait::InvalidateQueue, NvStatus(0x10)))
    );
    assert!(!model
        .trace
        .iter()
        .any(|token| token.starts_with("w:100cbc")));
    let mut model = Model::new(0x7fff0);
    model.mmu = [0x1_0000, 0].into();
    model.checks = [0x65].into();
    assert_eq!(
        run(&mut model),
        Err(Error::Wait(Wait::InvalidateAck, TIMEOUT))
    );
}

#[test]
fn inputs_outside_the_implemented_layouts_are_refused() {
    let with = |change: fn(&mut Inputs)| {
        let mut inputs = v100();
        change(&mut inputs);
        Plan::new(inputs)
    };
    assert_eq!(
        with(|i| i.hidden_limit = 0x2000_0fff),
        Err(Error::Unsupported)
    );
    assert_eq!(
        with(|i| i.rm_aperture_limit = 0x3ff_ffff),
        Err(Error::Layout)
    );
    assert_eq!(
        with(|i| i.reserved_base = 0x7_fffa_0800),
        Err(Error::Layout)
    );
    assert_eq!(with(|i| i.hidden_base = 0x100_0000), Err(Error::Layout));
    assert_eq!(with(|i| i.flush_page = 0x7_fffa_3000), Err(Error::Layout));
    assert_eq!(with(|i| i.verify_page = i.flush_page), Err(Error::Layout));
    assert_eq!(
        with(|i| i.reserved_base = 0x1f_ffff_0000),
        Err(Error::Address)
    );
    assert_eq!(
        with(|i| i.default_window = 0x7_fff0_8000),
        Err(Error::Layout)
    );
    assert!(with(|i| i.hidden_limit = 0).is_ok());
}

#[test]
fn board_plan_supplies_the_ranges() {
    let format = bar2::Formats::initialize_selected(crate::gpu::RuntimeVariant::PfMonolithic, 0)
        .unwrap()
        .default_format()
        .unwrap();
    let demand = bar2::HiddenDemand::from_actual(0x1000, 0x1000, &[], 0x808_f000).unwrap();
    let board = bar2::BoardPlan::from_actual(
        format,
        Some(bar2::Window::new(0, 0x200_0000).unwrap()),
        bar2::Window::new(0x200_0000, 0xa09_1000).unwrap(),
        demand,
        0,
    )
    .unwrap();
    let v = v100();
    let inputs = Inputs::from_board(
        &board,
        v.rm_aperture_limit,
        v.reserved_base,
        v.default_window,
        v.flush_page,
        v.verify_page,
    )
    .unwrap();
    assert_eq!(inputs, v);
}

/// Replays one oracle row: every access must be the next recorded one.
struct Replay<'a> {
    tokens: Vec<&'a str>,
    position: usize,
    name: &'a str,
}
impl<'a> Replay<'a> {
    fn is_access(token: &str) -> bool {
        !matches!(token.as_bytes()[0], b'm' | b'a' | b'v' | b'e' | b'D' | b'g')
    }
    fn new(name: &'a str, events: &'a str) -> Self {
        Self {
            // Mapping, allocation, diagnostic and cleanup markers are fixture events.
            tokens: events
                .split_whitespace()
                .filter(|token| Self::is_access(token))
                .collect(),
            position: 0,
            name,
        }
    }
    fn next(&mut self) -> &'a str {
        let token = self
            .tokens
            .get(self.position)
            .unwrap_or_else(|| panic!("{}: access after the recorded end", self.name));
        self.position += 1;
        token
    }
    fn expect(&mut self, token: &str) {
        let (position, recorded) = (self.position, self.next());
        assert_eq!(recorded, token, "{} event {position}", self.name);
    }
    fn read(&mut self, kind: &str, offset: u32) -> u32 {
        let (position, recorded) = (self.position, self.next());
        let prefix = format!("{kind}:{offset:x}:");
        let value = recorded.strip_prefix(prefix.as_str()).unwrap_or_else(|| {
            panic!("{} event {position}: {recorded} is not {prefix}", self.name)
        });
        u32::from_str_radix(value, 16).unwrap()
    }
    fn done(&self) -> bool {
        self.position == self.tokens.len()
    }
    fn last(&self) -> &str {
        self.tokens[self.position - 1]
    }
}
impl Io for Replay<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        Ok(self.read("r", offset))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.expect(&format!("w:{offset:x}:{value:x}"));
        Ok(())
    }
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        Ok(self.read("R", offset))
    }
    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.expect(&format!("W:{offset:x}:{value:x}"));
        Ok(())
    }
    fn write_combine_flush(&mut self) {
        self.expect("f");
    }
    fn timeout_start(&mut self, wait: Wait) {
        for token in start_tokens(wait).split(' ') {
            self.expect(token);
        }
    }
    fn timeout_check(&mut self, wait: Wait) -> NvStatus {
        NvStatus(self.read("tc", wait.line()))
    }
    fn l2_invalidate_evict(&mut self, flags: u32) -> Result<(), NvStatus> {
        self.expect(&format!("L:{flags:x}"));
        Ok(())
    }
}

#[test]
#[ignore = "requires the hash-pinned original BAR2 setup oracle"]
fn compare_original_bar2_setup() {
    let path = std::env::var_os("NV_RS_BAR2_SETUP_ORACLE").expect("generate the oracle first");
    let fixture = std::fs::read_to_string(path).unwrap();
    let (mut count, mut complete, mut stopped, mut accesses) = (0, 0, 0, 0usize);
    for line in fixture.lines() {
        let fields: Vec<&str> = line.split(';').collect();
        let [name, inputs, status, layout, events] = fields.as_slice() else {
            panic!("malformed BAR2 setup oracle");
        };
        let words = |text: &str| -> Vec<u64> {
            text.split_whitespace()
                .map(|word| u64::from_str_radix(word, 16).unwrap())
                .collect()
        };
        let status = u32::from_str_radix(status, 16).unwrap();
        count += 1;
        if *name == "teardown" {
            let mut replay = Replay::new(name, events);
            unbind(&mut replay).unwrap();
            assert!(replay.done(), "{line}");
            assert_eq!(replay.tokens.len(), 3);
            complete += 1;
            continue;
        }
        let [reserved_base, megabytes, visible_limit, hidden_base, hidden_limit, rm_aperture_limit, register, cache, flush_page, verify_page] =
            words(inputs)[..]
        else {
            panic!("malformed BAR2 setup oracle");
        };
        let plan = Plan::new(Inputs {
            visible_limit,
            hidden_base,
            hidden_limit,
            rm_aperture_limit,
            reserved_base,
            default_window: (megabytes << 20) - 0x10_0000,
            flush_page,
            verify_page,
        })
        .unwrap_or_else(|error| panic!("{name} {inputs}: {error:?}"));
        // Offsets from the original placement function, absolute bases, VA
        // limit, directory and table counts.
        assert_eq!(
            words(layout),
            [
                plan.directory_offset(),
                plan.table_offset(),
                plan.reserved_end_offset(),
                plan.instance_block(),
                plan.page_directory(),
                plan.page_tables(),
                plan.va_limit(),
                u64::from(plan.directory_count()),
                u64::from(plan.table_count()),
            ],
            "{name} {inputs}"
        );
        // Addresses the fixture's mapping policy chose, in mapping order.
        let chosen: Vec<&str> = events
            .split_whitespace()
            .filter(|token| token.starts_with("v:"))
            .collect();
        let policy = [
            format!(
                "v:{:x}:{:x}",
                plan.page_levels_va(),
                plan.level_pages() * 0x1000
            ),
            format!("v:{:x}:1000", plan.flush_va()),
            format!("v:{:x}:1000", plan.verify_va()),
        ];
        assert!(
            chosen.iter().zip(&policy).all(|(a, b)| a == b),
            "{name} {inputs}"
        );
        let mut window = pramin::Window::new();
        if cache != 0 {
            window.observe_window(register as u32).unwrap();
        }
        let mut replay = Replay::new(name, events);
        let outcome = init_locked(&mut replay, &mut window, &plan);
        accesses += replay.position;
        match outcome {
            Ok(()) => {
                assert_eq!(status, 0, "{name} {inputs}");
                assert!(replay.done(), "{name} {inputs}");
                complete += 1;
            }
            Err(Error::Verify(_)) => {
                assert_eq!(status, 0x72, "{name} {inputs}");
                assert!(replay.done(), "{name} {inputs}");
                complete += 1;
            }
            // The original returns here too and destroys BAR2.
            Err(Error::Timeout(Wait::Bind)) => {
                assert_eq!(status, 0x65, "{name} {inputs}");
                assert!(replay.done() && events.contains(" D"), "{name} {inputs}");
                stopped += 1;
            }
            // The original logs these and carries on; the executor stops at
            // the failing check.
            Err(Error::Timeout(Wait::Flush)) => {
                assert!(replay.last().starts_with("r:70000:"), "{name} {inputs}");
                assert_eq!(replay.tokens[replay.position - 2], "tc:2a3:65");
                stopped += 1;
            }
            Err(Error::Wait(wait, code)) => {
                assert_eq!(
                    replay.last(),
                    format!("tc:{:x}:{:x}", wait.line(), code.0),
                    "{name} {inputs}"
                );
                stopped += 1;
            }
            Err(error) => panic!("{name} {inputs}: {error:?}"),
        }
    }
    assert!(
        count >= 170 && complete >= 150 && stopped >= 10,
        "{count} {complete} {stopped}"
    );
    std::println!(
        "{count} cases, {complete} complete, {stopped} stopped early, {accesses} accesses"
    );
}

#[test]
#[ignore = "requires the physical BAR0 transcript of 0000:b3:00.0"]
fn reproduce_physical_v100_transcript() {
    let path = std::env::var_os("NV_RS_B3_BAR0_TRACE").expect("path of b3-bar0.txt");
    let text = std::fs::read_to_string(path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let plan = Plan::new(v100()).unwrap();
    let mut model = Model::new(0x7fff0);
    // The original's cached window base is already valid at this point.
    let mut window = primed(0x7fff0);
    init_locked(&mut model, &mut window, &plan).unwrap();
    // BAR0 accesses only; the level-2 cache service is a marker.
    let predicted: Vec<&String> = model
        .trace
        .iter()
        .filter(|token| matches!(token.as_bytes()[0], b'r' | b'w' | b'L'))
        .collect();
    // Lines 107728 to 138655: setup, commit, pattern test and its unmapping.
    let (first, last) = (107_728, 138_655);
    let (mut position, mut matched, mut service) = (0, 0, 0);
    let mut lost = None;
    let mut gaps = Vec::new();
    let mut number = first;
    while number <= last {
        let fields: Vec<&str> = lines[number - 1].split_whitespace().collect();
        number += 1;
        if fields[0] == "MARK" {
            assert_eq!((fields[2], fields[4]), ("Lost", "events."));
            lost = Some(fields[3].parse::<usize>().unwrap());
            continue;
        }
        let token = format!(
            "{}:{:x}:{:x}",
            fields[0].to_ascii_lowercase(),
            u32::from_str_radix(fields[1], 16).unwrap(),
            u32::from_str_radix(fields[2].trim_start_matches("0x"), 16).unwrap()
        );
        if predicted[position].starts_with("L:") {
            // 35 accesses of the memory system service: the LTC count, two
            // broadcast writes and sixteen reads after each.
            assert_eq!(token, "r:12006c:10", "line {}", number - 1);
            for (index, line) in lines[number - 1..number + 33].iter().enumerate() {
                let fields: Vec<&str> = line.split_whitespace().collect();
                let offset = u32::from_str_radix(fields[1], 16).unwrap();
                let group = if index < 17 { 0x2a4 } else { 0x2a0 };
                let expected = match index % 17 {
                    0 => (b'W', 0x17_e000 + group),
                    ltc => (b'R', 0x14_0000 + (ltc as u32 - 1) * 0x2000 + group),
                };
                assert_eq!((fields[0].as_bytes()[0], offset), expected, "{line}");
            }
            number += 34;
            service += 35;
            position += 1;
            continue;
        }
        if *predicted[position] != token {
            // Only where the tracer reported loss, and exactly as many as it lost.
            let skipped = predicted[position..]
                .iter()
                .position(|candidate| **candidate == token)
                .unwrap_or_else(|| panic!("line {} {token} is not predicted", number - 1));
            assert_eq!(lost.take(), Some(skipped), "line {}", number - 1);
            gaps.push(skipped);
            position += skipped;
        }
        position += 1;
        matched += 1;
    }
    assert_eq!(position, predicted.len());
    assert_eq!(lost, None);
    assert_eq!(gaps, [52_164, 828]);
    assert_eq!((matched, service), (30_821, 105));
    std::println!(
        "{matched} transcript accesses equal, {service} service accesses, {gaps:?} lost, {} predicted",
        predicted.len()
    );
}

// ---------------------------------------------------------------------------
// GP106 (chip HAL 0x20, Pascal). Measured with tools/gp106/bar2_setup.py, which
// runs the same original instructions as the GV100 harness: the only BAR2-path
// binding that changes is KernelBus+1c0, where 039578 (`return 0`) replaces the
// GV100 flush-pointer setup 039577.
// ---------------------------------------------------------------------------

/// The `small` case of the GP106 oracle: 32 MiB visible, 16 MiB hidden, 4 MiB
/// RM aperture at the measured reservation point. GP106 allocates one page, so
/// the test page is the first one and `flush_page` is never read.
fn gp106() -> Inputs {
    Inputs {
        visible_limit: 0x3f_ffff,
        hidden_base: 0x40_0000,
        hidden_limit: 0x50_0fff,
        rm_aperture_limit: 0x3f_ffff,
        reserved_base: 0x7_fffa_0000,
        default_window: 0x7_fff0_0000,
        // Ignored with FlushPointer::Absent; 039578 allocates no flush page.
        flush_page: 0,
        verify_page: 0x7_fdf7_e000,
    }
}

/// The GP106 6 GiB board class: 32 MiB visible, 16 MiB hidden, 16 MiB RM
/// aperture, default window at framebuffer end - 1 MiB.
fn gp106_6g() -> Inputs {
    Inputs {
        visible_limit: 0x1ff_ffff,
        hidden_base: 0x200_0000,
        hidden_limit: 0x200_0fff,
        rm_aperture_limit: 0xff_ffff,
        reserved_base: 0x0001_7ffa_0000,
        default_window: 0x0001_7ff0_0000,
        flush_page: 0,
        verify_page: 0x0001_7fdf_e000,
    }
}

#[test]
fn gp106_plan_never_needs_a_flush_page() {
    let plan = Plan::build(gp106(), FlushPointer::Absent).unwrap();
    assert_eq!(plan.flush_pointer(), FlushPointer::Absent);
    assert!(!plan.flush_pointer().present());
    assert_eq!(plan.flush_pointer_va(), None);
    // Same page levels as the GV100 `small` plan: the ranges are identical.
    let gv = Plan::new(small()).unwrap();
    assert_eq!(gv.flush_pointer_va(), Some(gv.flush_va()));
    assert_eq!(plan.page_directory(), gv.page_directory());
    assert_eq!(plan.page_tables(), gv.page_tables());
    assert_eq!(plan.level_pages(), gv.level_pages());
    assert_eq!(plan.page_levels_va(), gv.page_levels_va());
    // The VA limit and the reserved extent are unchanged by the chip.
    assert_eq!(plan.va_limit(), 0x50_0fff);
    assert_eq!(plan.reserved_end_offset(), gv.reserved_end_offset());
    // The flush page is not part of a plan without a flush pointer: an
    // unaligned or overlapping value is accepted because it is never used.
    let mut inputs = gp106();
    inputs.flush_page = 0x1234;
    assert!(Plan::build(inputs, FlushPointer::Absent).is_ok());
    assert_eq!(Plan::new(inputs), Err(Error::Layout));
    let mut inputs = gp106();
    inputs.flush_page = plan.page_tables();
    assert!(Plan::build(inputs, FlushPointer::Absent).is_ok());
    assert_eq!(Plan::new(inputs), Err(Error::Layout));
    // The test page is still validated.
    let mut inputs = gp106();
    inputs.verify_page = plan.page_tables();
    assert_eq!(
        Plan::build(inputs, FlushPointer::Absent),
        Err(Error::Layout)
    );
    // A six GiB plan keeps the 16 MiB aperture and the measured window.
    let six = Plan::build(gp106_6g(), FlushPointer::Absent).unwrap();
    assert_eq!(six.va_limit(), 0x200_0fff);
    assert!(six.level_pages() > gv.level_pages());
    assert_eq!(six.verify_va(), 0);
}

#[test]
fn gv100_plan_defaults_to_bus_flush_page() {
    assert_eq!(
        Plan::new(v100()).unwrap().flush_pointer(),
        FlushPointer::Present
    );
    assert_eq!(
        Plan::build(v100(), FlushPointer::Present).unwrap(),
        Plan::new(v100()).unwrap()
    );
}

#[test]
fn gp106_sequence_skips_the_flush_page_and_flushes_with_the_register() {
    let plan = Plan::build(gp106(), FlushPointer::Absent).unwrap();
    let mut model = Model::new(0x7fff0);
    let mut window = primed(0x7fff0);
    init_locked(&mut model, &mut window, &plan).unwrap();
    let trace = model.trace.clone();
    // Same opening as the GV100 sequence: the default window moves up by 1 MiB.
    assert_eq!(
        trace[..4],
        [
            "r:1700:7fff0",
            "w:1700:7fffa",
            "r:1700:7fffa",
            "w:1700:7fffa"
        ]
    );
    // No flush page is allocated and no flush page is ever read through BAR2.
    assert!(!trace.iter().any(|token| token.starts_with("R:3f7")));
    assert_eq!(
        trace.iter().filter(|token| token.as_str() == "f").count(),
        6
    );
    // Every flush after a mapping is the register flush; the commit tail that
    // 039577 implies (flush page + flush + invalidate) does not happen.
    assert_eq!(
        trace.iter().filter(|token| *token == "w:70000:1").count(),
        5
    );
    assert_eq!(
        trace
            .iter()
            .filter(|token| *token == "w:100cbc:80000005")
            .count(),
        3
    );
    // BAR2 accesses in the measured order: no flush-page entry stores.
    let through_bar2: Vec<&str> = trace
        .iter()
        .filter(|token| token.starts_with("R:") || token.starts_with("W:"))
        .map(String::as_str)
        .collect();
    assert_eq!(
        through_bar2,
        [
            "W:3fc000:7fdf7e01",
            "W:3fc004:0",
            "W:0:abcdabcd",
            "W:4:abcdabcd",
            "W:8:abcdabcd",
            "W:c:abcdabcd",
            "R:0:abcdabdd",
            "R:4:abcdabdd",
            "R:8:abcdabdd",
            "R:c:abcdabdd",
            "W:3fc000:8",
            "W:3fc004:0"
        ]
    );
    // The test entry is sparse again and the window is back at the default.
    assert_eq!(model.translate(0), None);
    assert_eq!(model.entry(plan.entry(0).unwrap()), SPARSE_PTE);
    assert_eq!(model.word(0x7_fdf7_e000), PATTERN + 0x10);
    assert_eq!(model.window, 0x7fff0);
    teardown(&mut model, &mut window, &plan).unwrap();
    assert_eq!(model.block, 0x407f_ffa1);
}

#[test]
fn gp106_polling_and_verify_failures_behave_as_the_original() {
    let plan = Plan::build(gp106(), FlushPointer::Absent).unwrap();
    // Bind timeout: the original returns 0x65 and destroys BAR2.
    let mut model = Model::new(0x7fff0);
    model.bind = [0x4u32, 0x4, 0x4].into_iter().collect();
    model.checks = [NvStatus(0x65).0; 3].into_iter().collect();
    let mut window = primed(0x7fff0);
    assert_eq!(
        init_locked(&mut model, &mut window, &plan),
        Err(Error::Timeout(Wait::Bind))
    );
    // Flush timeout after the page levels: the register flush is the one that
    // times out, and the run stops there.
    let mut model = Model::new(0x7fff0);
    model.flush = [1u32, 1].into_iter().collect();
    model.checks = [NvStatus(0x65).0].into_iter().collect();
    let mut window = primed(0x7fff0);
    assert_eq!(
        init_locked(&mut model, &mut window, &plan),
        Err(Error::Timeout(Wait::Flush))
    );
    // Invalidate queue timeout.
    let mut model = Model::new(0x7fff0);
    model.mmu = [0u32].into_iter().collect();
    model.checks = [NvStatus(0x10).0].into_iter().collect();
    let mut window = primed(0x7fff0);
    assert_eq!(
        init_locked(&mut model, &mut window, &plan),
        Err(Error::Wait(Wait::InvalidateQueue, NvStatus(0x10)))
    );
    // Pattern-test failure: the first BAR2 read is the first test word here,
    // because there is no flush read in front of it.
    for (read, check) in [(1, 0), (4, 3)] {
        let mut model = Model::new(0x7fff0);
        model.corrupt_bar2_read = read;
        let mut window = primed(0x7fff0);
        assert_eq!(
            init_locked(&mut model, &mut window, &plan),
            Err(Error::Verify(Check::PraminToBar2(check)))
        );
        assert_eq!(model.translate(0), None);
    }
    let mut model = Model::new(0x7fff0);
    model.cache_status = Some(NvStatus(0x55));
    let mut window = primed(0x7fff0);
    assert_eq!(
        init_locked(&mut model, &mut window, &plan),
        Err(Error::Cache(NvStatus(0x55)))
    );
}

/// Every GP106 oracle row must replay with no event left over.
#[test]
#[ignore = "requires the GP106 BAR2 setup oracle from tools/gp106/bar2_setup.py"]
fn compare_original_gp106_bar2_setup() {
    let value = std::env::var_os("NV_RS_GP106_BAR2_ORACLE")
        .unwrap_or_else(|| "target/gp106-bar2/original-bar2-setup.txt".into());
    let path = std::path::PathBuf::from(value);
    // Cargo runs the test with the package directory as the working directory.
    let path = if path.is_absolute() || path.exists() {
        path
    } else {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(path)
    };
    let fixture = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let (mut count, mut complete, mut stopped, mut accesses) = (0, 0, 0, 0usize);
    for line in fixture.lines() {
        let fields: Vec<&str> = line.split(';').collect();
        let [name, inputs, status, layout, events] = fields.as_slice() else {
            panic!("malformed GP106 BAR2 setup oracle");
        };
        let words = |text: &str| -> Vec<u64> {
            text.split_whitespace()
                .map(|word| u64::from_str_radix(word, 16).unwrap())
                .collect()
        };
        let status = u32::from_str_radix(status, 16).unwrap();
        count += 1;
        if *name == "teardown" {
            let mut replay = Replay::new(name, events);
            unbind(&mut replay).unwrap();
            assert_eq!(status, 0, "{line}");
            assert!(replay.done(), "{line}");
            assert_eq!(replay.tokens.len(), 3);
            complete += 1;
            continue;
        }
        let [reserved_base, megabytes, visible_limit, hidden_base, hidden_limit, rm_aperture_limit, register, cache, flush_page, verify_page] =
            words(inputs)[..]
        else {
            panic!("malformed GP106 BAR2 setup oracle");
        };
        let plan = Plan::build(
            Inputs {
                visible_limit,
                hidden_base,
                hidden_limit,
                rm_aperture_limit,
                reserved_base,
                default_window: (megabytes << 20) - 0x10_0000,
                flush_page,
                verify_page,
            },
            FlushPointer::Absent,
        )
        .unwrap_or_else(|error| panic!("{name} {inputs}: {error:?}"));
        assert_eq!(
            words(layout),
            [
                plan.directory_offset(),
                plan.table_offset(),
                plan.reserved_end_offset(),
                plan.instance_block(),
                plan.page_directory(),
                plan.page_tables(),
                plan.va_limit(),
                u64::from(plan.directory_count()),
                u64::from(plan.table_count()),
            ],
            "{name} {inputs}"
        );
        // The one fixture mapping below the page levels is the test page.
        let chosen: Vec<&str> = events
            .split_whitespace()
            .filter(|token| token.starts_with("v:"))
            .collect();
        let policy = [
            format!(
                "v:{:x}:{:x}",
                plan.page_levels_va(),
                plan.level_pages() * 0x1000
            ),
            format!("v:{:x}:1000", plan.verify_va()),
        ];
        let mut window = pramin::Window::new();
        if cache != 0 {
            window.observe_window(register as u32).unwrap();
        }
        let mut replay = Replay::new(name, events);
        let outcome = init_locked(&mut replay, &mut window, &plan);
        accesses += replay.position;
        let mut position = 0;
        let mut markers_in_prefix = 0;
        for token in events.split_whitespace() {
            if position == replay.position {
                break;
            }
            markers_in_prefix += usize::from(token.starts_with("v:"));
            position += usize::from(Replay::is_access(token));
        }
        let (recorded_markers, replayed_markers) = match outcome {
            Err(Error::Timeout(Wait::Bind)) => (0, 0),
            Err(Error::Timeout(Wait::Flush) | Error::Wait(_, _)) => {
                // GP106's first BAR2 store starts the verification mapping.
                let wrote_verify_pte = replay.tokens[..replay.position]
                    .iter()
                    .any(|token| token.starts_with("W:"));
                (2, 1 + usize::from(wrote_verify_pte))
            }
            _ => (2, 2),
        };
        assert_eq!(
            chosen.as_slice(),
            &policy[..recorded_markers],
            "{name} {inputs}"
        );
        assert_eq!(markers_in_prefix, replayed_markers, "{name} {inputs}");
        match outcome {
            Ok(()) => {
                assert_eq!(status, 0, "{name} {inputs}");
                assert!(replay.done(), "{name} {inputs}");
                complete += 1;
            }
            Err(Error::Verify(_)) => {
                assert_eq!(status, 0x72, "{name} {inputs}");
                assert!(replay.done(), "{name} {inputs}");
                complete += 1;
            }
            Err(Error::Timeout(Wait::Bind)) => {
                assert_eq!(status, 0x65, "{name} {inputs}");
                assert!(replay.done() && events.contains(" D"), "{name} {inputs}");
                stopped += 1;
            }
            Err(Error::Timeout(Wait::Flush)) => {
                // The native flush logs its timeout and InitLocked continues
                // to success. The Rust executor returns at the failing poll.
                assert_eq!(status, 0, "{name} {inputs}");
                assert!(replay.last().starts_with("r:70000:"), "{name} {inputs}");
                assert_eq!(replay.tokens[replay.position - 2], "tc:2a3:65");
                stopped += 1;
            }
            Err(Error::Wait(wait, code)) => {
                // InitLocked continues after the native invalidate diagnostic
                // in these rows. Compare the poll's status and the final OK.
                assert_eq!(status, 0, "{name} {inputs}");
                assert_eq!(
                    replay.last(),
                    format!("tc:{:x}:{:x}", wait.line(), code.0),
                    "{name} {inputs}"
                );
                stopped += 1;
            }
            Err(error) => panic!("{name} {inputs}: {error:?}"),
        }
    }
    assert!(
        count >= 110 && complete >= 90 && stopped >= 10,
        "{count} {complete} {stopped}"
    );
    std::println!(
        "{count} GP106 cases, {complete} complete, {stopped} stopped early, {accesses} accesses"
    );
}

#[test]
fn gv100_hidden_bar2_method_buffer_ptes_fit_inside_rm_aperture() {
    let plan = Plan::new(v100()).expect("V100 BAR2 plan");
    let mb_bytes = u64::from(super::super::placement::ce_fault_method_buffer_bytes(0x1ff));
    assert_eq!(mb_bytes, 0x4000);
    let hidden_base = plan.inputs().hidden_base;
    let hidden_limit = plan.inputs().hidden_limit;
    assert_eq!((hidden_base, hidden_limit), (0x0200_0000, 0x0a09_0fff));

    let rm_end = plan.bar2_mapping_bytes();
    let levels_start = plan.page_levels_va();
    // Sample first, middle, and final 16 KiB fault method buffer slots across hidden BAR2.
    let slots = [
        hidden_base,
        hidden_base + mb_bytes,
        hidden_base + 128 * mb_bytes,
        (hidden_limit + 1 - mb_bytes) & !0xfff,
    ];
    for base_va in slots {
        for page in 0..(mb_bytes / 0x1000) {
            let va = base_va + page * 0x1000;
            let bar2_off = u64::from(plan.entry_offset(va).expect("hidden BAR2 PTE offset"));
            assert!(
                bar2_off >= levels_start && bar2_off + 8 <= rm_end,
                "VA {va:#x} PTE BAR2 offset {bar2_off:#x} outside [{levels_start:#x}..{rm_end:#x})"
            );
            assert_eq!(bar2_off & 7, 0);
        }
    }
    // Past the final 2 MiB hidden page table must be rejected rather than aliasing another table.
    assert!(plan.entry_offset((hidden_limit | 0x1f_ffff) + 1).is_err());
}
