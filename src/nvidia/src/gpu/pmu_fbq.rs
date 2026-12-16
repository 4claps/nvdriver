//! GV100 PMU command and message transport over queues in the PMU surface.
//!
//! After the light-secure start the PMU and the driver exchange fixed-size
//! elements that live in the surface the driver allocated (framebuffer
//! memory, see `pmu_ls_start`), not in Falcon data memory:
//!
//! | queue | logical | position registers     | elements   | surface offset |
//! |-------|---------|------------------------|------------|----------------|
//! | HPQ   | 0       | head 0x10a800          | 16 x 0x800 | 0x200          |
//! | LPQ   | 1       | head 0x10a804          | 16 x 0x800 | 0x8200         |
//! | MSGQ  | 2       | head 0x10a4c8, tail 0x10a4cc | 16 x 0x40 | 0x10200  |
//!
//! Original functions reproduced: the transport's message function
//! _nv052433rm (INIT branch with _nv051847rm and _nv052416rm; reply branch
//! with _nv028644rm and the queue functions _nv013398rm, _nv013399rm,
//! _nv013410rm, _nv013403rm, _nv013384rm), the synchronous request
//! _nv052461rm with the post _nv052441rm, and the light-secure manager's
//! Falcon request _nv043191rm -> _nv016743rm (region command, bootstrap
//! command).  The wait is the polling wait of _nv052635rm: one interrupt
//! service pass per iteration, under the caller's locks.
//!
//! The reader applies the original's checks in the original's order (see
//! `Transport::receive`); a message the original rejects stays in the queue,
//! as it does there.  Event messages are classified and counted as in
//! `pmu_events` and handed to the provider (`Io::event`); a provider that
//! does not implement the two event functions refuses them.  Requests go to
//! either command queue (`execute_on`); with `interrupt_entry` set every
//! wait pass runs the PMU class's interrupt service (`pmu_irq_service`)
//! instead of the message function alone.
//!
//! Not reproduced, and refused when met: a reply for an unknown sequence, a
//! message with unit 0 or with a length the original never gets past (it
//! reads the same element again without end), command memory that is not
//! immediately available, and the callback form of a request.  A reply wait
//! of 0x65 cancels that sequence (`_nv028625rm`) and keeps its command
//! memory; a later request is a new sequence, and a late reply for the
//! cancelled one retires the slot without copying to the expired waiter.
//! The outer `Err` is a provider failure or one of these refusals; the inner
//! status is what the original returns.
use super::{
    pmu_command_memory::{Allocation, CommandMemory},
    pmu_events, pmu_irq_service,
    pmu_reply::firmware_status,
};
use nv_rs_abi::NvStatus;

pub const HPQ_OFFSET: u32 = 0x200;
pub const LPQ_OFFSET: u32 = 0x8200;
pub const MSGQ_OFFSET: u32 = 0x1_0200;
pub const COMMAND_ELEMENT: u32 = 0x800;
pub const MESSAGE_ELEMENT: u32 = 0x40;
pub const ELEMENTS: u32 = 16;
/// Messages one `Transport::receive` call takes before it refuses.
pub const RECEIVE_LIMIT: u32 = 2 * ELEMENTS;
/// Build identification the INIT handler reads: 0x34 bytes at 0x10610
/// (magic, 16 bytes, two further 16-byte fields).
pub const BUILD_FIELDS: [u32; 2] = [0x1_0624, 0x1_0634];
pub const BUILD_FIELD_BYTES: usize = 0x10;
pub const HPQ_HEAD: u32 = 0x10_a800;
pub const LPQ_HEAD: u32 = 0x10_a804;
pub const MSGQ_HEAD: u32 = 0x10_a4c8;
pub const MSGQ_TAIL: u32 = 0x10_a4cc;
pub const INIT_MESSAGE_BYTES: usize = 0x3c;
pub const UNIT_INIT: u8 = 0x0f;
pub const UNIT_ACR: u8 = 0x0a;
/// Units are numbered below this (first byte of the queue information).
pub const UNIT_LIMIT: u8 = 0x22;
pub const MESSAGE_BYTES_LIMIT: u8 = 0x30;
/// Offset of the request inside a command element.
pub const REQUEST_OFFSET: u32 = 0x14;
pub const REQUEST_BYTES_LIMIT: usize = 0x7f0;
pub const SEQUENCES: u8 = 64;
pub const REPLY_CHECK_LINE: u32 = 0x3d7;
/// Preset of the request's status word.
pub const STATUS_PRESET: u8 = 0x1b;

pub const TIMEOUT: NvStatus = NvStatus(0x65);
pub const NOT_READY: NvStatus = NvStatus(0x55);
pub const INVALID_STATE: NvStatus = NvStatus(0x40);
pub const NO_MEMORY: NvStatus = NvStatus(0x1a);
pub const TOO_LARGE: NvStatus = NvStatus(0x3f);
pub const NO_CALLBACK: NvStatus = NvStatus(0x3d);
pub const OUT_OF_RANGE: NvStatus = NvStatus(0x3b);
pub const NOT_SUPPORTED: NvStatus = NvStatus(0x56);
pub const GENERIC: NvStatus = NvStatus(0xffff);

pub const FALCON_PMU: u32 = 0;
pub const FALCON_FECS: u32 = 2;
pub const FALCON_GPCCS: u32 = 3;
pub const FALCON_SEC2: u32 = 7;
pub const ACR_FUNCTION_REGION: u8 = 0;
pub const ACR_FUNCTION_BOOTSTRAP: u8 = 2;
pub const ACR_REQUEST_BYTES: usize = 0x18;

/// The two command queues (the last argument of _nv052461rm).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Queue {
    High,
    Low,
}

impl Queue {
    pub const fn head(self) -> u32 {
        match self {
            Self::High => HPQ_HEAD,
            Self::Low => LPQ_HEAD,
        }
    }

    pub const fn offset(self) -> u32 {
        match self {
            Self::High => HPQ_OFFSET,
            Self::Low => LPQ_OFFSET,
        }
    }
}

pub trait Io {
    type Timeout;
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus>;
    /// Write a 32-bit BAR0 register. An `Err` guarantees no hardware store
    /// (`writel`) was issued (e.g. removed device, alignment, or range check
    /// failed pre-store); `Ok(())` means the store was issued.
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus>;
    /// Copy out of the mapped surface.
    fn surface_read(&mut self, offset: u32, out: &mut [u8]) -> Result<(), NvStatus>;
    /// Copy into the mapped surface.
    fn surface_write(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus>;
    /// Copy a command element into the mapped surface: `header`, then
    /// `request`, then zeros up to `COMMAND_ELEMENT` bytes. The original
    /// makes one 0x800-byte copy, and so does this default; a provider that
    /// cannot hold an element on its stack writes the three parts itself.
    fn surface_write_command(
        &mut self,
        offset: u32,
        header: &[u8; REQUEST_OFFSET as usize],
        request: &[u8],
    ) -> Result<(), NvStatus> {
        let mut element = [0u8; COMMAND_ELEMENT as usize];
        let end = header.len() + request.len();
        element[..header.len()].copy_from_slice(header);
        element
            .get_mut(header.len()..end)
            .ok_or(INVALID_STATE)?
            .copy_from_slice(request);
        self.surface_write(offset, &element)
    }
    /// KernelBus+4a8 with argument 3 after a command element was written.
    fn bus_flush(&mut self) -> Result<(), NvStatus>;
    fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus>;
    fn timeout_check(
        &mut self,
        timeout: &mut Self::Timeout,
        line: u32,
    ) -> Result<NvStatus, NvStatus>;
    /// One interrupt service pass; true when the PMU message interrupt was
    /// pending (the caller then runs the message function).
    fn interrupt_pass(&mut self) -> Result<bool, NvStatus>;
    /// _nv053004rm(…, 0x2d) and the client notifications after INIT.
    fn init_done(&mut self) -> Result<(), NvStatus>;
    fn gpu_section(&mut self, begin: bool) -> Result<(), NvStatus>;
    /// The light-secure manager's Falcon lookup (_nv043198rm): `None` when the
    /// Falcon is unknown, else its byte +3ac.
    fn falcon_lookup(&mut self, falcon: u32) -> Result<Option<bool>, NvStatus>;
    /// The timer value _nv052459rm reads for an event (_nv059599rm).
    fn event_time(&mut self) -> Result<u32, NvStatus> {
        Err(NOT_SUPPORTED)
    }
    /// The function _nv052457rm selects for an event (`None`: the original
    /// records a diagnostic and drops the message).  The status is reported,
    /// not acted on.
    fn event(
        &mut self,
        _handler: Option<&'static pmu_events::Handler>,
        _message: &[u8; MESSAGE_ELEMENT as usize],
    ) -> Result<NvStatus, NvStatus> {
        Err(NOT_SUPPORTED)
    }
    /// The class's state dump (vtable +508) of the interrupt service.
    fn state_dump(&mut self, _kind: u32) -> Result<(), NvStatus> {
        Err(NOT_SUPPORTED)
    }
    /// The halt interrupt's function PMU+2a0 (_nv052476rm), not reproduced.
    fn halted(&mut self) -> Result<(), NvStatus> {
        Err(NOT_SUPPORTED)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InitMessage {
    /// Command memory the PMU hands out: offset and bytes (message +0x20, +0x22).
    pub memory_offset: u16,
    pub memory_bytes: u16,
    /// Stored at Falcon+5d0 (message +0x24).
    pub falcon_value: u16,
    /// Firmware status (message +0x26).
    pub status: u8,
}

impl InitMessage {
    /// The checks of _nv052433rm on the first message: unit 0x0f, type 0.
    pub fn parse(bytes: &[u8; INIT_MESSAGE_BYTES]) -> Option<Self> {
        if bytes[0] != UNIT_INIT || bytes[6] != 0 {
            return None;
        }
        Some(Self {
            memory_offset: u16::from_le_bytes([bytes[0x20], bytes[0x21]]),
            memory_bytes: u16::from_le_bytes([bytes[0x22], bytes[0x23]]),
            falcon_value: u16::from_le_bytes([bytes[0x24], bytes[0x25]]),
            status: bytes[0x26],
        })
    }
}

/// A reply message element as the original's queue reader interprets it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MessageElement {
    pub unit: u8,
    pub bytes: u8,
    /// 16-bit length at +0xa, message number at +0xc.
    pub length: u16,
    pub number: u16,
    /// The 16-bit words of the first (length + 7) & !3 bytes sum to zero.
    pub checksum_ok: bool,
    pub is_reply: bool,
    pub sequence: u8,
    pub flags: u8,
}

impl MessageElement {
    pub fn parse(element: &[u8; MESSAGE_ELEMENT as usize]) -> Self {
        let length = u16::from_le_bytes([element[0xa], element[0xb]]);
        let covered = ((usize::from(length) + 7) & !3).min(element.len());
        let sum = element[..covered]
            .as_chunks::<2>()
            .0
            .iter()
            .fold(0u16, |sum, word| {
                sum.wrapping_add(u16::from_le_bytes(*word))
            });
        let class = u32::from_le_bytes([element[4], element[5], element[6], element[7]]);
        Self {
            unit: element[0],
            bytes: element[1],
            length,
            number: u16::from_le_bytes([element[0xc], element[0xd]]),
            checksum_ok: sum == 0,
            is_reply: class & 0x00ff_ff00 == 0x0004_0f00,
            sequence: element[0x14],
            flags: element[0x15],
        }
    }
}

/// The first 0x14 bytes of the command element the original builds for a
/// request, and the bytes it takes from the PMU's command memory.
pub fn command_header(
    index: u32,
    heap_offset: u16,
    sequence: u8,
    request: &[u8],
) -> Option<([u8; REQUEST_OFFSET as usize], u16)> {
    command_header_with_scratch(index, heap_offset, sequence, request, 0)
}

/// Same as `command_header`, adding `scratch_bytes` (`_nv052441rm` `param_5`) to
/// the DMEM heap allocation size `(request.len() + scratch_bytes + 0x17) & !3`.
pub fn command_header_with_scratch(
    index: u32,
    heap_offset: u16,
    sequence: u8,
    request: &[u8],
    scratch_bytes: usize,
) -> Option<([u8; REQUEST_OFFSET as usize], u16)> {
    let heap_bytes = (request.len().checked_add(scratch_bytes)? + 0x17) & !3;
    if request.len() < 4 || heap_bytes >= COMMAND_ELEMENT as usize {
        return None;
    }
    let mut element = [0u8; REQUEST_OFFSET as usize];
    element[..4].copy_from_slice(&index.to_le_bytes());
    element[4..6].copy_from_slice(&(heap_bytes as u16).to_le_bytes());
    element[6..8].copy_from_slice(&heap_offset.to_le_bytes());
    // The 12-byte command: unit, size, control flags, sequence; flags byte of
    // the request; the request's address in command memory.
    element[8] = request[1];
    element[9] = 0x0c;
    element[0xa] = 1;
    element[0xb] = sequence;
    element[0xd] = request[0];
    element[0x10..0x14].copy_from_slice(&(u32::from(heap_offset) + REQUEST_OFFSET).to_le_bytes());
    Some((element, heap_bytes as u16))
}

/// The command element the original builds for a request: the header, the
/// request and zeros.
pub fn command_element(
    index: u32,
    heap_offset: u16,
    sequence: u8,
    request: &[u8],
) -> Option<([u8; COMMAND_ELEMENT as usize], u16)> {
    let (header, heap_bytes) = command_header(index, heap_offset, sequence, request)?;
    let mut element = [0u8; COMMAND_ELEMENT as usize];
    element[..REQUEST_OFFSET as usize].copy_from_slice(&header);
    element[REQUEST_OFFSET as usize..REQUEST_OFFSET as usize + request.len()]
        .copy_from_slice(request);
    Some((element, heap_bytes))
}

/// The region request (function 0) of the ACR unit.
pub fn region_request(region: u32, offset: u32) -> [u8; ACR_REQUEST_BYTES] {
    let mut request = [0u8; ACR_REQUEST_BYTES];
    request[1] = UNIT_ACR;
    request[2] = ACR_FUNCTION_REGION;
    request[0x10..0x14].copy_from_slice(&region.to_le_bytes());
    request[0x14..0x18].copy_from_slice(&offset.to_le_bytes());
    request
}

/// The bootstrap request (function 2) of the ACR unit.
pub fn bootstrap_request(falcon: u32, reset: bool) -> [u8; ACR_REQUEST_BYTES] {
    let mut request = [0u8; ACR_REQUEST_BYTES];
    request[1] = UNIT_ACR;
    request[2] = ACR_FUNCTION_BOOTSTRAP;
    request[0x10..0x14].copy_from_slice(&falcon.to_le_bytes());
    request[0x14] = u8::from(reset);
    request
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Pending {
    queue: Queue,
    sequence: u8,
    index: u32,
    heap_offset: u16,
    bytes: usize,
    done: bool,
}

pub struct Transport {
    memory: Option<CommandMemory>,
    ready: bool,
    failed: bool,
    falcon_value: u16,
    last_sequence: u8,
    next_number: u16,
    /// Messages whose number or checksum the original would report.
    pub irregular_messages: u32,
    pending: Option<Pending>,
    /// Sequences `_nv028625rm` cancelled after a 0x65 wait (bit i = sequence i).
    /// Firmware still owns that reservation until a late reply runs
    /// `_nv028653rm` / `_nv028656rm`.
    cancelled_mask: u64,
    /// Command-heap offset of each cancelled sequence, indexed by sequence
    /// id like stock's 64 slots: every id that can be cancelled has a place
    /// for its offset, so a late reply always returns the memory. An entry
    /// means something only while its bit in `cancelled_mask` is set.
    cancelled_off: [u16; SEQUENCES as usize],
    /// The region command was accepted (OBJACR+37d).
    region_sent: bool,
    pub build: [[u8; BUILD_FIELD_BYTES]; 2],
    /// The original's message buffer (transport +1a8).  A message shorter
    /// than the previous one leaves the previous bytes behind it, and the
    /// original classifies it by them.
    message: [u8; MESSAGE_ELEMENT as usize],
    pub statistics: pmu_events::Statistics,
    /// Messages the original's reader rejected and left in the queue.
    pub rejected_messages: u32,
    /// PMU+f70: set by the unload's detach command, cleared by its event.
    pub detach_pending: bool,
    /// When set, a wait pass that sees the PMU interrupt runs the class's
    /// interrupt service with this gate.
    pub interrupt_entry: Option<pmu_irq_service::Gate>,
    /// True when the most recent `execute*` call completed the queue-head
    /// doorbell store (`queue.head()`), false when it returned before the store.
    last_execute_published: bool,
}

impl Default for Transport {
    fn default() -> Self {
        Self {
            memory: None,
            ready: false,
            failed: false,
            falcon_value: 0,
            last_sequence: 0,
            next_number: 1,
            irregular_messages: 0,
            pending: None,
            cancelled_mask: 0,
            // An opaque zero: a constant fill this long sits next to the
            // other zeroed fields and the in-place initialiser would become
            // a memset call, which check_kernel_module.py refuses.
            cancelled_off: [core::hint::black_box(0); SEQUENCES as usize],
            region_sent: false,
            build: [[0; BUILD_FIELD_BYTES]; 2],
            message: [0; MESSAGE_ELEMENT as usize],
            statistics: pmu_events::Statistics::default(),
            rejected_messages: 0,
            detach_pending: false,
            interrupt_entry: None,
            last_execute_published: false,
        }
    }
}

impl Transport {
    pub fn is_ready(&self) -> bool {
        self.ready
    }

    pub fn falcon_value(&self) -> u16 {
        self.falcon_value
    }

    pub fn region_sent(&self) -> bool {
        self.region_sent
    }

    pub fn has_failed(&self) -> bool {
        self.failed
    }

    /// Returns whether the most recent `execute*` call completed its queue-head
    /// doorbell store (`Io::write32` returned `Ok(())`), so the PMU may have observed it.
    pub fn last_execute_published(&self) -> bool {
        self.last_execute_published
    }

    /// Mask bit of a sequence id. A reply byte of 64 or more has no bit; the
    /// shift only runs once the range check has passed, so it can't overflow.
    fn cancelled_bit(sequence: u8) -> Option<u64> {
        if sequence < SEQUENCES {
            1u64.checked_shl(u32::from(sequence))
        } else {
            None
        }
    }

    /// Command-heap offset still held for a sequence cancelled by a 0x65 wait.
    #[cfg(test)]
    fn cancelled_offset(&self, sequence: u8) -> Option<u16> {
        let bit = Self::cancelled_bit(sequence)?;
        if self.cancelled_mask & bit == 0 {
            return None;
        }
        self.cancelled_off.get(usize::from(sequence)).copied()
    }

    /// The transport's teardown at unload (_nv052443rm with the kernel-side
    /// object's _nv051831rm): nothing is ready or pending afterwards.
    pub fn shut_down(&mut self) {
        self.ready = false;
        self.pending = None;
        self.cancelled_mask = 0;
        self.memory = None;
    }

    /// The first message: _nv052433rm with the PMU not yet initialised.
    pub fn receive_init<S: Io>(&mut self, io: &mut S) -> Result<NvStatus, NvStatus> {
        if self.ready || self.failed {
            return Err(INVALID_STATE);
        }
        let tail = io.read32(MSGQ_TAIL)?;
        if tail != 0 {
            return Ok(INVALID_STATE);
        }
        let mut bytes = [0u8; INIT_MESSAGE_BYTES];
        io.surface_read(MSGQ_OFFSET, &mut bytes)?;
        self.message[..INIT_MESSAGE_BYTES].copy_from_slice(&bytes);
        let Some(message) = InitMessage::parse(&bytes) else {
            return Ok(INVALID_STATE);
        };
        io.write32(MSGQ_TAIL, tail + 1)?;
        let status = firmware_status(message.status);
        if status != NvStatus::OK {
            self.failed = true;
            return Ok(status);
        }
        for (field, offset) in self.build.iter_mut().zip(BUILD_FIELDS) {
            io.surface_read(offset, field)?;
        }
        self.memory = CommandMemory::new(
            u32::from(message.memory_offset),
            u32::from(message.memory_bytes),
        )
        .ok();
        self.falcon_value = message.falcon_value;
        self.ready = true;
        io.init_done()?;
        Ok(NvStatus::OK)
    }

    /// The message loop of _nv052433rm: every message present.
    ///
    /// Per message, in the original's order (_nv028644rm, _nv013410rm,
    /// _nv013403rm, _nv013384rm): head and tail (equal: done); tail again;
    /// head; the 0x40-byte element.  The 16-bit number at +0xc and the
    /// 16-bit sum are compared and only reported.  Then:
    ///
    /// * length (+0xa) + 4 >= 0x40: rejected;
    /// * unit (byte 0) at or above 0x22: rejected;
    /// * size (byte 1) above 0x30: rejected;
    /// * size below 5: only the four header bytes are taken;
    /// * otherwise head is read once more and bytes 4..size are taken.
    ///
    /// A rejected message ends the loop with the tail written back
    /// unchanged, so it stays in the queue (`rejected_messages`).  An
    /// accepted one advances the tail only when length + 4 does not exceed
    /// the bytes taken; the original would read any other element again
    /// without end, and so it would for unit 0, which it takes for a rewind
    /// mark.  A zero length with a size above 4 makes it take the body from
    /// the next element.  These three are refused here, after accesses the
    /// original also makes.
    ///
    /// Replacement-only bound: the original's loop has none. One call takes at
    /// most `RECEIVE_LIMIT` messages (twice the queue) and then refuses with
    /// `INVALID_STATE`, after the same accesses the original made for them, so
    /// a PMU that posts as fast as the reader consumes cannot hold the caller
    /// here; every caller checks its own deadline between calls.
    pub fn receive<S: Io>(&mut self, io: &mut S, reply: &mut [u8]) -> Result<(), NvStatus> {
        let mut taken_messages = 0u32;
        loop {
            let head = io.read32(MSGQ_HEAD)?;
            if head == io.read32(MSGQ_TAIL)? {
                return Ok(());
            }
            if taken_messages >= RECEIVE_LIMIT {
                return Err(INVALID_STATE);
            }
            taken_messages += 1;
            let position = io.read32(MSGQ_TAIL)?;
            if position >= ELEMENTS {
                return Err(INVALID_STATE);
            }
            io.read32(MSGQ_HEAD)?;
            let mut element = [0u8; MESSAGE_ELEMENT as usize];
            io.surface_read(MSGQ_OFFSET + position * MESSAGE_ELEMENT, &mut element)?;
            let message = MessageElement::parse(&element);
            if message.number != self.next_number || !message.checksum_ok {
                self.irregular_messages += 1;
            }
            self.next_number = message.number.wrapping_add(1);
            let rejected = u32::from(message.length) + 4 >= MESSAGE_ELEMENT
                || message.unit >= UNIT_LIMIT
                || (message.unit != 0 && message.bytes > MESSAGE_BYTES_LIMIT);
            if rejected {
                io.write32(MSGQ_TAIL, position)?;
                self.rejected_messages += 1;
                return Ok(());
            }
            if message.unit == 0 {
                return Err(NOT_SUPPORTED);
            }
            let taken = usize::from(message.bytes).max(4);
            if message.length == 0 && taken > 4 {
                // The original is done with the element after the header
                // and takes the body from the element that follows.
                return Err(NOT_SUPPORTED);
            }
            if taken > 4 {
                io.read32(MSGQ_HEAD)?;
            }
            // Byte by byte through opaque values: the kernel module cannot
            // call the compiler's copy routine.
            for (kept, byte) in self.message[..taken].iter_mut().zip(&element[..taken]) {
                *kept = core::hint::black_box(*byte);
            }
            if usize::from(message.length) + 4 > taken {
                io.write32(MSGQ_TAIL, position)?;
                return Err(NOT_SUPPORTED);
            }
            io.write32(MSGQ_TAIL, (position + 1) % ELEMENTS)?;
            if !pmu_events::is_reply(&self.message) {
                let now = io.event_time()?;
                self.statistics.record(now, &self.message);
                let key = (self.message[5], self.message[6]);
                if key == pmu_events::DETACHED {
                    self.detach_pending = false;
                }
                io.event(pmu_events::handler(key.0, key.1), &self.message)?;
                continue;
            }
            let (sequence, flags) = (self.message[0x14], self.message[0x15]);
            let pending = match self.pending {
                Some(pending) if sequence == pending.sequence && !pending.done => pending,
                _ => {
                    // Phase 3 (`_nv052433rm` 0xa07689): retire without
                    // copying into the caller's buffer.
                    if let Some(offset) = self.take_cancelled(sequence) {
                        if let Some(memory) = self.memory.as_mut() {
                            memory
                                .release(u32::from(offset))
                                .map_err(|_| INVALID_STATE)?;
                        }
                        continue;
                    }
                    return Err(NOT_SUPPORTED);
                }
            };
            // With flags bit 1 the original copies 0x10 bytes into a buffer
            // of its own: the caller's request keeps what was posted.
            let source = pending.queue.offset() + pending.index * COMMAND_ELEMENT + REQUEST_OFFSET;
            if flags & 2 != 0 {
                let mut short = [0u8; 0x10];
                io.surface_read(source, &mut short)?;
            } else {
                // A caller's buffer shorter than the pending request is a
                // refusal, never an index past its end.
                let target = reply.get_mut(..pending.bytes).ok_or(INVALID_STATE)?;
                io.surface_read(source, target)?;
            }
            io.read32(pending.queue.head())?;
            if let Some(memory) = self.memory.as_mut() {
                memory
                    .release(u32::from(pending.heap_offset))
                    .map_err(|_| INVALID_STATE)?;
            }
            self.pending = Some(Pending {
                done: true,
                ..pending
            });
        }
    }

    /// What a wait pass runs when the PMU interrupt was pending.
    fn pass<S: Io>(&mut self, io: &mut S, reply: &mut [u8]) -> Result<(), NvStatus> {
        match self.interrupt_entry {
            Some(gate) => pmu_irq_service::service(io, self, &gate, reply).map(|_| ()),
            None => self.receive(io, reply),
        }
    }

    /// Polling wait of _nv052635rm for a condition on the transport: one
    /// interrupt service pass per iteration, one more after expiry.
    pub fn wait<S: Io>(
        &mut self,
        io: &mut S,
        line: u32,
        scratch: &mut [u8],
        done: fn(&Self) -> bool,
    ) -> Result<NvStatus, NvStatus> {
        if done(self) {
            return Ok(NvStatus::OK);
        }
        let mut timeout = io.timeout_start()?;
        loop {
            if io.interrupt_pass()? {
                self.pass(io, scratch)?;
            }
            if done(self) {
                return Ok(NvStatus::OK);
            }
            let status = io.timeout_check(&mut timeout, line)?;
            if status == TIMEOUT {
                if io.interrupt_pass()? {
                    self.pass(io, scratch)?;
                }
                return Ok(if done(self) { NvStatus::OK } else { TIMEOUT });
            }
            if status != NvStatus::OK {
                return Err(NOT_SUPPORTED);
            }
        }
    }

    /// _nv052461rm: one synchronous request on the low-priority queue.  The
    /// reply overwrites `request`.
    pub fn execute<S: Io>(&mut self, io: &mut S, request: &mut [u8]) -> Result<NvStatus, NvStatus> {
        self.execute_on(io, Queue::Low, request)
    }

    /// _nv052461rm with its queue argument.
    pub fn execute_on<S: Io>(
        &mut self,
        io: &mut S,
        queue: Queue,
        request: &mut [u8],
    ) -> Result<NvStatus, NvStatus> {
        self.execute_with_scratch(io, queue, request, 0)
    }

    /// _nv052461rm with explicit DMEM `scratch_bytes` (`param_5`, required by
    /// `BOARDOBJ_GRP_CMD` `_nv012207rm`).
    pub fn execute_with_scratch<S: Io>(
        &mut self,
        io: &mut S,
        queue: Queue,
        request: &mut [u8],
        scratch_bytes: usize,
    ) -> Result<NvStatus, NvStatus> {
        self.last_execute_published = false;
        if self.failed {
            return Err(INVALID_STATE);
        }
        if request.len() < 0x10 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if !self.ready {
            return Ok(NOT_READY);
        }
        if request.len() > REQUEST_BYTES_LIMIT {
            return Ok(TOO_LARGE);
        }
        request[0xc..0x10].fill(0);
        request[4] = STATUS_PRESET;
        match request[0] & 3 {
            0 => {}
            1 => return Ok(NO_CALLBACK),
            _ => return Err(NOT_SUPPORTED),
        }
        let Some(sequence) = self.next_sequence() else {
            return Ok(NO_MEMORY);
        };
        let mut timeout = io.timeout_start()?;
        let heap_bytes = (request.len().saturating_add(scratch_bytes) + 0x17) & !3;
        if heap_bytes >= COMMAND_ELEMENT as usize {
            return Ok(NO_MEMORY);
        }
        let memory = self.memory.as_mut().ok_or(NOT_SUPPORTED)?;
        let reserved = match memory.allocate(heap_bytes as u16) {
            Allocation::Allocated { offset } => offset,
            _ => return Err(NOT_SUPPORTED),
        };
        self.last_sequence = sequence;
        // Until the queue-head store the PMU cannot see the command, and no
        // pending or cancelled record holds its memory: an exit before the
        // store gives the reservation back. `Io::write32` returning `Err`
        // means the store was not issued. After the store the PMU may own
        // the memory and only its reply releases it.
        let (index, heap_offset) =
            match Self::publish(io, queue, reserved, sequence, request, scratch_bytes) {
                Ok(published) => published,
                Err(status) => {
                    // `reserved` is the start `allocate` just returned.
                    let _ = memory.release(reserved);
                    return Err(status);
                }
            };
        self.last_execute_published = true;
        self.pending = Some(Pending {
            queue,
            sequence,
            index,
            heap_offset,
            bytes: request.len(),
            done: false,
        });
        // The pending record ends with this call on every exit: a provider
        // failure inside the wait must not leave it for a later caller's
        // shorter buffer.
        let waited = self.wait_reply(io, request, &mut timeout);
        // `_nv028625rm` (0x5726f2): phase = 3, DMEM kept. `_nv052441rm`
        // (0xa07258) returns 0x65 without a transport-wide failed flag.
        // An `Err` exit with the reply still outstanding is cancelled the
        // same way: the PMU may still own the command, so its sequence and
        // memory stay reserved until the late reply retires them.
        if let Some(pending) = self.pending.take().filter(|pending| !pending.done) {
            self.cancel_published(pending);
        }
        let status = waited?;
        if status != NvStatus::OK {
            return Ok(status);
        }
        Ok(match firmware_status(request[5]) {
            NvStatus(0x2a) => NOT_SUPPORTED,
            status => status,
        })
    }

    /// The post of `_nv052441rm` up to and including the queue-head store:
    /// the element index and the command-heap offset of the published
    /// command. On `Err` the store was not issued.
    fn publish<S: Io>(
        io: &mut S,
        queue: Queue,
        reserved: u32,
        sequence: u8,
        request: &[u8],
        scratch_bytes: usize,
    ) -> Result<(u32, u16), NvStatus> {
        let heap_offset = u16::try_from(reserved).map_err(|_| INVALID_STATE)?;
        let index = io.read32(queue.head())?;
        io.read32(queue.head())?;
        io.read32(queue.head())?;
        if index >= ELEMENTS {
            return Err(INVALID_STATE);
        }
        let (header, _) =
            command_header_with_scratch(index, heap_offset, sequence, request, scratch_bytes)
                .ok_or(INVALID_STATE)?;
        io.surface_write_command(queue.offset() + index * COMMAND_ELEMENT, &header, request)?;
        io.bus_flush()?;
        io.write32(queue.head(), (index + 1) % ELEMENTS)?;
        Ok((index, heap_offset))
    }

    fn sequence_in_use(&self, sequence: u8) -> bool {
        self.pending
            .is_some_and(|pending| pending.sequence == sequence)
            || Self::cancelled_bit(sequence).is_some_and(|bit| self.cancelled_mask & bit != 0)
    }

    /// `_nv028648rm`: successor of the last allocated index, wrapping, skipping
    /// any slot that is not free (including phase 3).
    fn next_sequence(&self) -> Option<u8> {
        let mut sequence = self.last_sequence;
        for _ in 0..SEQUENCES {
            sequence = (sequence + 1) % SEQUENCES;
            if !self.sequence_in_use(sequence) {
                return Some(sequence);
            }
        }
        None
    }

    /// The command-heap offset of a cancelled sequence, which the caller
    /// releases; `None` when the sequence was not cancelled. The slot is free
    /// for the id's next use afterwards.
    fn take_cancelled(&mut self, sequence: u8) -> Option<u16> {
        let bit = Self::cancelled_bit(sequence)?;
        if self.cancelled_mask & bit == 0 {
            return None;
        }
        let offset = self.cancelled_off.get(usize::from(sequence)).copied()?;
        self.cancelled_mask &= !bit;
        Some(offset)
    }

    /// `_nv028625rm`: the sequence stays reserved and keeps its command
    /// memory. The mask bit and the offset are stored together or not at all.
    fn cancel_published(&mut self, pending: Pending) {
        let (Some(bit), Some(slot)) = (
            Self::cancelled_bit(pending.sequence),
            self.cancelled_off.get_mut(usize::from(pending.sequence)),
        ) else {
            return;
        };
        *slot = pending.heap_offset;
        self.cancelled_mask |= bit;
    }

    /// The wait of `execute_on` for the reply of the pending request.
    fn wait_reply<S: Io>(
        &mut self,
        io: &mut S,
        request: &mut [u8],
        timeout: &mut S::Timeout,
    ) -> Result<NvStatus, NvStatus> {
        let done = |transport: &Self| transport.pending.is_some_and(|pending| pending.done);
        loop {
            if io.interrupt_pass()? {
                self.pass(io, request)?;
            }
            if done(self) {
                return Ok(NvStatus::OK);
            }
            let status = io.timeout_check(timeout, REPLY_CHECK_LINE)?;
            if status == TIMEOUT {
                if io.interrupt_pass()? {
                    self.pass(io, request)?;
                }
                return Ok(if done(self) { NvStatus::OK } else { TIMEOUT });
            }
            if status != NvStatus::OK {
                return Err(NOT_SUPPORTED);
            }
        }
    }

    /// _nv043191rm -> _nv016743rm for a GPU without SEC2-managed bootstrap:
    /// ask the PMU to start a light-secure Falcon from its authenticated image.
    pub fn falcon_request<S: Io>(
        &mut self,
        io: &mut S,
        falcon: u32,
        flags: u32,
        region: (u32, u32),
    ) -> Result<NvStatus, NvStatus> {
        io.gpu_section(true)?;
        let status = self.falcon_request_body(io, falcon, flags, region);
        io.gpu_section(false)?;
        status
    }

    fn falcon_request_body<S: Io>(
        &mut self,
        io: &mut S,
        falcon: u32,
        flags: u32,
        region: (u32, u32),
    ) -> Result<NvStatus, NvStatus> {
        if falcon > 0x1e {
            return Ok(OUT_OF_RANGE);
        }
        if falcon == FALCON_FECS || falcon == FALCON_GPCCS {
            if flags > 7 {
                return Ok(OUT_OF_RANGE);
            }
        } else if flags != 0 {
            return Ok(OUT_OF_RANGE);
        } else if falcon == FALCON_PMU {
            return Ok(NOT_SUPPORTED);
        }
        if !self.region_sent {
            if !self.ready {
                return Err(NOT_READY);
            }
            let mut request = region_request(region.0, region.1);
            if self.execute(io, &mut request)? != NvStatus::OK {
                return Ok(GENERIC);
            }
            self.region_sent = true;
        }
        let Some(skip_reset) = io.falcon_lookup(falcon)? else {
            return Ok(GENERIC);
        };
        let mut request = bootstrap_request(falcon, !skip_reset);
        Ok(if self.execute(io, &mut request)? == NvStatus::OK {
            NvStatus::OK
        } else {
            GENERIC
        })
    }
}

#[cfg(test)]
#[path = "pmu_fbq_tests.rs"]
mod tests;
