//! Unpublished 49-bit page-table construction using real device-visible backing.
//! This module never programs a GPU root or reports TLB completion. A table tree
//! must remain unpublished while edited. Freeze pins every backing allocation;
//! subsequent edits are refused until the owner quiesces GPU use and thaws it.
use super::{
    encode_pte, encode_volta_dual, encode_volta_pde, leaf_entry_offset, level_entry_offset,
    Aperture, Architecture, Error as MmuError, Pte, K4, LEVEL_SHIFTS,
};
use crate::dma::{self, CpuAccessBackend, Handle, Manager, Pin, PinKind};
use core::sync::atomic::{AtomicU64, Ordering};
static NEXT_TREE: AtomicU64 = AtomicU64::new(1);
pub(super) static ZERO_PAGE: [u8; 4096] = [0; 4096];
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Mmu(MmuError),
    Dma(dma::Error),
    Capacity,
    NotInitialized,
    UnsupportedArchitecture,
    Busy,
    RecoveryRequired,
    Conflict,
}
impl From<dma::Error> for Error {
    fn from(e: dma::Error) -> Self {
        Self::Dma(e)
    }
}
impl From<MmuError> for Error {
    fn from(e: MmuError) -> Self {
        Self::Mmu(e)
    }
}
#[derive(Clone, Copy)]
struct Node {
    handle: Handle,
    level: u8,
    prefix: u64,
}
#[derive(Clone, Copy)]
struct Edit {
    handle: Handle,
    offset: u64,
    old: u64,
    new: u64,
}
#[must_use = "retain pins until GPU no longer references this tree"]
pub struct TablePins<const N: usize> {
    owner: u64,
    pins: [Option<Pin>; N],
}
pub struct PinFailure<const N: usize> {
    pub error: Error,
    pub pins: TablePins<N>,
}
pub struct ShutdownFailure<S> {
    pub error: Error,
    pub store: S,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Uninitialized,
    Editable,
    Frozen,
    RecoveryRequired,
    Closing,
}
#[derive(Clone, Copy)]
enum LeafChange {
    Map(Pte),
    Unmap,
    Sparse,
}
pub struct TableStore<B: CpuAccessBackend, const N: usize> {
    owner: u64,
    dma: Manager<B, N>,
    arch: Architecture,
    ats_enabled: bool,
    nodes: [Option<Node>; N],
    root: Option<usize>,
    state: State,
    edits: [Option<Edit>; 5],
    attempted: usize,
    new_nodes: [bool; N],
}
impl<B: CpuAccessBackend, const N: usize> TableStore<B, N> {
    pub fn new(dma: Manager<B, N>, arch: Architecture) -> Self {
        Self {
            owner: 0,
            dma,
            arch,
            ats_enabled: false,
            nodes: [None; N],
            root: None,
            state: State::Uninitialized,
            edits: [None; 5],
            attempted: 0,
            new_nodes: [false; N],
        }
    }
    #[inline(always)]
    pub fn new_with_ats(dma: Manager<B, N>, arch: Architecture, ats_enabled: bool) -> Self {
        Self {
            owner: 0,
            dma,
            arch,
            ats_enabled,
            nodes: [None; N],
            root: None,
            state: State::Uninitialized,
            edits: [None; 5],
            attempted: 0,
            new_nodes: [false; N],
        }
    }
    /// In-place cleanup avoids copying a large table owner on the kernel stack.
    /// Failure leaves Closing; the next operation must retry drain/shutdown.
    pub fn drain(&mut self) -> Result<(), Error> {
        if self.state == State::Frozen {
            return Err(Error::Busy);
        }
        self.state = State::Closing;
        self.dma.release_all()?;
        self.nodes.fill(None);
        self.root = None;
        self.edits.fill(None);
        self.attempted = 0;
        self.new_nodes.fill(false);
        self.state = State::Uninitialized;
        Ok(())
    }
    pub fn backend_mut_if_empty(&mut self) -> Result<&mut B, Error> {
        if self.state != State::Uninitialized {
            return Err(Error::Busy);
        }
        self.dma.backend_mut_if_empty().map_err(Error::Dma)
    }
    /// Platform ATS policy must be configured before allocating a root. Pascal
    /// never sets Volta's NO_ATS field; Volta/Turing/Ampere set it at PDE depth2.
    pub fn set_ats_enabled(&mut self, enabled: bool) -> Result<(), Error> {
        if self.state != State::Uninitialized {
            return Err(Error::Busy);
        }
        self.ats_enabled = enabled;
        Ok(())
    }
    pub const fn state(&self) -> State {
        self.state
    }
    pub fn table_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_some()).count()
    }
    fn supported(&self) -> bool {
        matches!(
            self.arch,
            Architecture::Pascal
                | Architecture::Volta
                | Architecture::VoltaIntegrated
                | Architecture::Turing
                | Architecture::Ampere
        )
    }
    fn allocate_node(&mut self, level: u8, prefix: u64) -> Result<usize, Error> {
        let i = self
            .nodes
            .iter()
            .position(Option::is_none)
            .ok_or(Error::Capacity)?;
        let h = match self.dma.allocate(K4, K4) {
            Ok(h) => h,
            Err(e) => {
                if let Some(h) = e.retained {
                    self.nodes[i] = Some(Node {
                        handle: h,
                        level,
                        prefix,
                    });
                    self.new_nodes[i] = true;
                    self.state = State::RecoveryRequired;
                }
                return Err(Error::Dma(e.error));
            }
        };
        self.nodes[i] = Some(Node {
            handle: h,
            level,
            prefix,
        });
        self.new_nodes[i] = true;
        self.dma.write_cpu(h, 0, &ZERO_PAGE)?;
        Ok(i)
    }
    pub fn initialize(&mut self) -> Result<(), Error> {
        if !self.supported() {
            return Err(Error::UnsupportedArchitecture);
        }
        if self.state != State::Uninitialized {
            return Err(Error::Busy);
        }
        match self.allocate_node(0, 0) {
            Ok(i) => {
                self.root = Some(i);
                self.new_nodes.fill(false);
                self.state = State::Editable;
                Ok(())
            }
            Err(e) => {
                if self.recover().is_err() {
                    self.state = State::RecoveryRequired;
                }
                Err(e)
            }
        }
    }
    fn node(&self, i: usize) -> Result<Node, Error> {
        self.nodes.get(i).and_then(|v| *v).ok_or(Error::Conflict)
    }
    fn address(&self, i: usize) -> Result<u64, Error> {
        self.dma
            .info(self.node(i)?.handle)?
            .mapping
            .map(|m| m.address)
            .ok_or(Error::Conflict)
    }
    /// Numerical DMA identity only; it has not been installed into any GPU.
    pub fn unpublished_root_address(&self) -> Result<u64, Error> {
        if !matches!(self.state, State::Editable | State::Frozen) {
            return Err(Error::NotInitialized);
        }
        self.address(self.root.ok_or(Error::NotInitialized)?)
    }
    fn read_word(&mut self, h: Handle, offset: u64) -> Result<u64, Error> {
        let mut b = [0u8; 8];
        self.dma.read_cpu(h, offset, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn store_word(&mut self, e: Edit, restore: bool) -> Result<(), Error> {
        self.dma.write_cpu(
            e.handle,
            e.offset,
            &if restore { e.old } else { e.new }.to_le_bytes(),
        )?;
        Ok(())
    }
    #[inline(never)]
    fn path(
        &mut self,
        va: u64,
        create: bool,
        path: &mut [usize; 5],
        links: &mut [Option<Edit>; 4],
    ) -> Result<(), Error> {
        path[0] = self.root.ok_or(Error::NotInitialized)?;
        for level in 0..4 {
            let parent = self.node(path[level])?;
            let prefix = va >> LEVEL_SHIFTS[level];
            let offset = level_entry_offset(va, level);
            if level == 3 && self.read_word(parent.handle, offset - 8)? != 0 {
                return Err(Error::Conflict);
            }
            let old = self.read_word(parent.handle, offset)?;
            let found = self.nodes.iter().position(|n| {
                n.is_some_and(|n| n.level as usize == level + 1 && n.prefix == prefix)
            });
            let child = match found {
                Some(i) => i,
                None => {
                    if !create {
                        return Err(Error::Mmu(MmuError::NotMapped));
                    }
                    if old != 0 {
                        return Err(Error::Conflict);
                    }
                    self.allocate_node((level + 1) as u8, prefix)?
                }
            };
            let address = self.address(child)?;
            let expected = if level == 3 {
                encode_volta_dual(None, Some((address, Aperture::SystemCoherent)))?[1]
            } else {
                encode_volta_pde(
                    address,
                    Aperture::SystemCoherent,
                    level as u8,
                    self.ats_enabled && self.arch != Architecture::Pascal,
                )?
            };
            if found.is_some() && old == 0 || old != 0 && old != expected {
                return Err(Error::Conflict);
            }
            if old == 0 {
                links[level] = Some(Edit {
                    handle: parent.handle,
                    offset,
                    old,
                    new: expected,
                });
            }
            path[level + 1] = child;
        }
        Ok(())
    }
    /// Diagnostic readback while unpublished. Returns root through leaf words,
    /// using the same actual backing copies as construction; never GPU execution.
    pub fn inspect_4k(&mut self, va: u64) -> Result<[u64; 5], Error> {
        if self.state != State::Editable {
            return Err(Error::Busy);
        }
        let va = self.validate_va(va)?;
        let mut path = [0; 5];
        let mut links = core::array::from_fn(|_| core::hint::black_box(None));
        self.path(va, false, &mut path, &mut links)?;
        let mut result = [0; 5];
        for i in 0..5 {
            let offset = if i == 4 {
                leaf_entry_offset(va)
            } else {
                level_entry_offset(va, i)
            };
            result[i] = self.read_word(self.node(path[i])?.handle, offset)?;
        }
        Ok(result)
    }
    /// Actual backing DMA identities for unpublished-tree diagnostics.
    pub fn inspect_addresses_4k(&mut self, va: u64) -> Result<[u64; 5], Error> {
        if self.state != State::Editable {
            return Err(Error::Busy);
        }
        let va = self.validate_va(va)?;
        let mut path = [0; 5];
        let mut links = core::array::from_fn(|_| core::hint::black_box(None));
        self.path(va, false, &mut path, &mut links)?;
        let mut addresses = [0; 5];
        for (i, node) in path.into_iter().enumerate() {
            addresses[i] = self.address(node)?;
        }
        Ok(addresses)
    }
    fn validate_va(&self, va: u64) -> Result<u64, Error> {
        if va & (K4 - 1) != 0 {
            return Err(Error::Mmu(MmuError::Alignment));
        }
        let high = va >> 49;
        if high != 0 && (high != 0x7fff || va & (1 << 48) == 0) {
            return Err(Error::Mmu(MmuError::AddressWidth));
        }
        Ok(va & ((1u64 << 49) - 1))
    }
    /// Constructs one 4KiB mapping while the complete tree is unpublished.
    /// Required child tables are zeroed before bottom-up parent publication.
    pub fn map_4k(&mut self, va: u64, pte: Pte) -> Result<(), Error> {
        self.edit(va, LeafChange::Map(pte))
    }
    pub fn unmap_4k(&mut self, va: u64) -> Result<(), Error> {
        self.edit(va, LeafChange::Unmap)
    }
    /// Reserve the4KiB leaf and write original format2 sparse encoding: valid0,
    /// volatile1. Only unpublished trees are editable; live mappings are refused.
    pub fn sparsify_4k(&mut self, va: u64) -> Result<(), Error> {
        self.edit(va, LeafChange::Sparse)
    }
    fn edit(&mut self, va: u64, change: LeafChange) -> Result<(), Error> {
        if self.state != State::Editable {
            return Err(if self.state == State::RecoveryRequired {
                Error::RecoveryRequired
            } else {
                Error::Busy
            });
        }
        let va = self.validate_va(va)?;
        let new = match change {
            LeafChange::Map(p) => encode_pte(self.arch, p, K4)?,
            LeafChange::Unmap => 0,
            LeafChange::Sparse => 8,
        };
        self.edits.fill(None);
        self.attempted = 0;
        self.new_nodes.fill(false);
        let operation = (|| {
            let mut path = [0; 5];
            // Written in place: an array returned by value would be moved
            // with the compiler's copy routine, which the kernel module
            // must not call.
            let mut links = [None, None, None, None];
            self.path(
                va,
                !matches!(change, LeafChange::Unmap),
                &mut path,
                &mut links,
            )?;
            let leaf = self.node(path[4])?;
            let offset = ((va >> 12) & 511) * 8;
            let old = self.read_word(leaf.handle, offset)?;
            match change {
                LeafChange::Map(_) | LeafChange::Sparse if old != 0 && old != 8 => {
                    return Err(Error::Conflict)
                }
                LeafChange::Unmap if old & 1 == 0 => return Err(Error::Mmu(MmuError::NotMapped)),
                _ => {}
            }
            self.edits[0] = Some(Edit {
                handle: leaf.handle,
                offset,
                old,
                new,
            });
            let mut count = 1;
            for link in links.iter().rev().flatten() {
                self.edits[count] = Some(*link);
                count += 1;
            }
            for i in 0..count {
                let e = self.edits[i].ok_or(Error::Conflict)?;
                self.attempted = i + 1;
                self.store_word(e, false)?;
            }
            Ok(())
        })();
        match operation {
            Ok(()) => {
                self.edits.fill(None);
                self.attempted = 0;
                self.new_nodes.fill(false);
                Ok(())
            }
            Err(e) => {
                self.state = State::RecoveryRequired;
                if self.recover().is_err() {
                    self.state = State::RecoveryRequired;
                }
                Err(e)
            }
        }
    }
    /// Recovery never authorizes a live GPU update. Only unpublished stores reach
    /// this path; frozen trees cannot enter edit. If recovery fails, root access
    /// and further edits remain blocked while allocation ownership is retained.
    pub fn recover(&mut self) -> Result<(), Error> {
        if matches!(self.state, State::Frozen | State::Closing) {
            return Err(Error::Busy);
        }
        while self.attempted != 0 {
            let i = self.attempted - 1;
            let e = self.edits[i].ok_or(Error::Conflict)?;
            self.store_word(e, true)?;
            self.attempted -= 1;
        }
        for i in (0..N).rev() {
            if self.new_nodes[i] {
                if let Some(n) = self.nodes[i] {
                    self.dma.free(n.handle)?;
                    self.nodes[i] = None;
                }
                self.new_nodes[i] = false;
            }
        }
        self.edits.fill(None);
        self.state = if self.root.is_some_and(|i| self.nodes[i].is_some()) {
            State::Editable
        } else {
            self.root = None;
            State::Uninitialized
        };
        Ok(())
    }
    /// Pins every table and blocks CPU editing. The returned pins must be kept
    /// until GPU references, invalidates and work completion are all drained.
    /// Pin into caller-retained storage without returning/copying a complete
    /// pin array through a large Result. On partial pin failure the destination
    /// remains Some and must be used for explicit quiesced recovery.
    pub fn freeze_retaining(&mut self, target: &mut Option<TablePins<N>>) -> Result<(), Error> {
        if self.state != State::Editable || target.is_some() {
            return Err(Error::Busy);
        }
        if self.owner == 0 {
            self.owner = NEXT_TREE
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
                .map_err(|_| Error::Capacity)?;
        }
        *target = Some(TablePins {
            owner: self.owner,
            pins: [const { None }; N],
        });
        let pins = target.as_mut().ok_or(Error::Conflict)?;
        // Initialize each retained slot in its final owner. The repeated enum
        // tag otherwise becomes a large memset on the production kernel target.
        for slot in &mut pins.pins {
            *slot = core::hint::black_box(None);
        }
        self.state = State::Frozen;
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(node) = node {
                pins.pins[i] = Some(self.dma.pin(node.handle, PinKind::GpuMapping)?);
            }
        }
        Ok(())
    }
    pub fn freeze(&mut self) -> Result<TablePins<N>, PinFailure<N>> {
        let mut pins = TablePins {
            owner: 0,
            pins: [const { None }; N],
        };
        if self.state != State::Editable {
            return Err(PinFailure {
                error: Error::Busy,
                pins,
            });
        }
        if self.owner == 0 {
            self.owner = match NEXT_TREE
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            {
                Ok(v) => v,
                Err(_) => {
                    return Err(PinFailure {
                        error: Error::Capacity,
                        pins,
                    })
                }
            };
        }
        pins.owner = self.owner;
        self.state = State::Frozen;
        for (i, n) in self.nodes.iter().enumerate() {
            if let Some(n) = n {
                match self.dma.pin(n.handle, PinKind::GpuMapping) {
                    Ok(p) => pins.pins[i] = Some(p),
                    Err(e) => {
                        return Err(PinFailure {
                            error: Error::Dma(e),
                            pins,
                        })
                    }
                }
            }
        }
        Ok(pins)
    }
    /// Caller must prove no GPU references to this tree remain before thawing.
    pub fn thaw(&mut self, mut pins: TablePins<N>) -> Result<(), PinFailure<N>> {
        if self.state != State::Frozen || self.owner == 0 || pins.owner != self.owner {
            return Err(PinFailure {
                error: Error::Conflict,
                pins,
            });
        }
        for i in 0..N {
            if let Some(pin) = pins.pins[i].take() {
                if let Err(e) = self.dma.unpin(pin) {
                    pins.pins[i] = Some(e.pin);
                    return Err(PinFailure {
                        error: Error::Dma(e.error),
                        pins,
                    });
                }
            }
        }
        self.state = State::Editable;
        Ok(())
    }
    // no_std/no allocator: returning the owner preserves every backing token
    // after fallible cleanup. Boxing would require an unavailable heap runtime.
    #[allow(clippy::result_large_err)]
    pub fn shutdown(self) -> Result<B, ShutdownFailure<Self>> {
        if self.state == State::Frozen {
            return Err(ShutdownFailure {
                error: Error::Busy,
                store: self,
            });
        }
        // Consume an unpublished tree. Parent/child pointers need no GPU clear
        // because no hardware root is installed; Manager owns all backing.
        let Self {
            owner,
            dma,
            arch,
            ats_enabled,
            nodes,
            root,
            state: _,
            edits,
            attempted,
            new_nodes,
        } = self;
        match dma.shutdown() {
            Ok(b) => Ok(b),
            Err(e) => Err(ShutdownFailure {
                error: Error::Dma(e.error),
                store: Self {
                    owner,
                    dma: e.manager,
                    arch,
                    ats_enabled,
                    nodes,
                    root,
                    state: State::Closing,
                    edits,
                    attempted,
                    new_nodes,
                },
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::dma::{
        Backend, BackendError, Backing, Constraints, CpuAccess, CpuAccessBackend, DeviceMapping,
    };
    use std::{cell::RefCell, collections::BTreeMap, rc::Rc, vec, vec::Vec};
    struct Allocation {
        data: Vec<u8>,
        mapped: bool,
    }
    #[derive(Default)]
    struct Observed {
        next: u64,
        allocations: BTreeMap<u64, Allocation>,
        writes: Vec<(u64, u64, usize)>,
        fail_write: usize,
        fail_release: bool,
    }
    struct Memory(Rc<RefCell<Observed>>);
    impl Backend for Memory {
        fn allocate(&mut self, bytes: u64, alignment: u64) -> Result<Backing, BackendError> {
            let mut s = self.0.borrow_mut();
            s.next += 1;
            let token = s.next;
            s.allocations.insert(
                token,
                Allocation {
                    data: vec![0xab; bytes as usize],
                    mapped: false,
                },
            );
            Ok(Backing {
                token,
                cpu_token: token,
                bytes,
                alignment,
                coherent: true,
            })
        }
        fn map(&mut self, b: &Backing) -> Result<DeviceMapping, BackendError> {
            self.0
                .borrow_mut()
                .allocations
                .get_mut(&b.token)
                .unwrap()
                .mapped = true;
            Ok(DeviceMapping {
                token: b.token,
                address: 0x100000 + b.token * 4096,
                bytes: b.bytes,
            })
        }
        fn sync_for_device(
            &mut self,
            _: &Backing,
            _: &DeviceMapping,
            _: u64,
            _: u64,
        ) -> Result<(), BackendError> {
            Ok(())
        }
        fn sync_for_cpu(
            &mut self,
            _: &Backing,
            _: &DeviceMapping,
            _: u64,
            _: u64,
        ) -> Result<(), BackendError> {
            Ok(())
        }
        fn unmap(&mut self, b: &Backing, _: &DeviceMapping) -> Result<(), BackendError> {
            self.0
                .borrow_mut()
                .allocations
                .get_mut(&b.token)
                .unwrap()
                .mapped = false;
            Ok(())
        }
        fn release(&mut self, b: &Backing) -> Result<(), BackendError> {
            let mut s = self.0.borrow_mut();
            if s.fail_release {
                return Err(BackendError(-5));
            }
            assert!(!s.allocations[&b.token].mapped);
            s.allocations.remove(&b.token);
            Ok(())
        }
    }
    impl CpuAccessBackend for Memory {
        fn read_cpu(&mut self, a: CpuAccess<'_>, o: u64, b: &mut [u8]) -> Result<(), BackendError> {
            let s = self.0.borrow();
            b.copy_from_slice(
                &s.allocations[&a.backing().token].data[o as usize..o as usize + b.len()],
            );
            Ok(())
        }
        fn write_cpu(&mut self, a: CpuAccess<'_>, o: u64, b: &[u8]) -> Result<(), BackendError> {
            let mut s = self.0.borrow_mut();
            s.writes.push((a.backing().token, o, b.len()));
            let fail = s.writes.len() == s.fail_write;
            let count = if fail { b.len() / 2 } else { b.len() };
            s.allocations.get_mut(&a.backing().token).unwrap().data[o as usize..o as usize + count]
                .copy_from_slice(&b[..count]);
            if fail {
                Err(BackendError(-5))
            } else {
                Ok(())
            }
        }
    }
    fn new<const N: usize>() -> (TableStore<Memory, N>, Rc<RefCell<Observed>>) {
        let observed = Rc::new(RefCell::new(Observed::default()));
        let m = Manager::new(
            Memory(observed.clone()),
            Constraints {
                dma_bits: 40,
                max_segment_bytes: 4096,
                segment_boundary_mask: u64::MAX,
            },
        )
        .unwrap();
        (TableStore::new(m, Architecture::Volta), observed)
    }
    fn pte() -> Pte {
        Pte {
            address: 0x800000,
            aperture: Aperture::Video,
            protection: super::super::Protection::ReadWriteAtomic,
            cached: true,
            access_counters_disabled: false,
        }
    }
    #[test]
    fn satisfies_page_table_contract() {
        let (mut table, _) = new::<8>();
        crate::mmu::page_table::exercise(&mut table, 0x1000, pte()).unwrap();
        crate::mmu::page_table::exercise_transitions(&mut table, 0x2000, pte());
    }
    #[test]
    fn bottom_up_published_tree_and_adjacent_mapping() {
        let (mut t, s) = new::<8>();
        t.initialize().unwrap();
        t.map_4k(0, pte()).unwrap();
        assert_eq!(t.table_count(), 5);
        let words = t.inspect_4k(0).unwrap();
        assert_eq!(
            words[4],
            encode_pte(Architecture::Volta, pte(), K4).unwrap()
        );
        let observed = s.borrow();
        let links: Vec<_> = observed
            .writes
            .iter()
            .filter(|(_, _, n)| *n == 8)
            .copied()
            .collect();
        assert_eq!(
            links.iter().map(|(token, _, _)| *token).collect::<Vec<_>>(),
            vec![5, 4, 3, 2, 1]
        );
        drop(observed);
        let before = t.table_count();
        t.map_4k(
            4096,
            Pte {
                address: 0x801000,
                ..pte()
            },
        )
        .unwrap();
        assert_eq!(t.table_count(), before);
        assert_eq!(t.map_4k(0, pte()), Err(Error::Conflict));
        t.unmap_4k(0).unwrap();
        assert_eq!(t.inspect_4k(0).unwrap()[4], 0);
        assert_eq!(t.unmap_4k(0), Err(Error::Mmu(MmuError::NotMapped)));
    }
    #[test]
    fn rollback_each_partial_write_and_free_created_backing() {
        for failure in 2..=10 {
            let (mut t, s) = new::<8>();
            t.initialize().unwrap();
            s.borrow_mut().fail_write = failure;
            assert!(t.map_4k(0, pte()).is_err(), "failure={failure}");
            assert_eq!(t.state(), State::Editable);
            assert_eq!(t.table_count(), 1);
            assert_eq!(s.borrow().allocations.len(), 1);
            s.borrow_mut().fail_write = 0;
            t.map_4k(0, pte()).unwrap();
            assert_eq!(t.table_count(), 5);
        }
    }
    #[test]
    fn cleanup_failure_blocks_root_and_retains_allocations() {
        let (mut t, s) = new::<8>();
        t.initialize().unwrap();
        {
            let mut o = s.borrow_mut();
            o.fail_write = 6;
            o.fail_release = true;
        }
        assert!(t.map_4k(0, pte()).is_err());
        assert_eq!(t.state(), State::RecoveryRequired);
        assert!(t.unpublished_root_address().is_err());
        assert_eq!(t.map_4k(0, pte()), Err(Error::RecoveryRequired));
        assert_eq!(s.borrow().allocations.len(), 5);
        s.borrow_mut().fail_release = false;
        t.recover().unwrap();
        assert_eq!(s.borrow().allocations.len(), 1);
        assert_eq!(t.state(), State::Editable);
    }
    #[test]
    fn capacity_and_architecture_fail_without_dangling_links() {
        let (mut t, s) = new::<3>();
        t.initialize().unwrap();
        assert_eq!(t.map_4k(0, pte()), Err(Error::Capacity));
        assert_eq!(t.table_count(), 1);
        assert_eq!(s.borrow().allocations.len(), 1);
        let (mut t, s) = new::<8>();
        t.arch = Architecture::Hopper;
        assert_eq!(t.initialize(), Err(Error::UnsupportedArchitecture));
        assert_eq!(s.borrow().allocations.len(), 0);
    }
    #[test]
    fn pin_set_identity_prevents_foreign_and_empty_thaw() {
        let (mut a, _) = new::<8>();
        let (mut b, _) = new::<8>();
        a.initialize().unwrap();
        b.initialize().unwrap();
        a.map_4k(0, pte()).unwrap();
        let pins = match a.freeze() {
            Ok(p) => p,
            Err(_) => panic!("freeze"),
        };
        assert_eq!(a.map_4k(4096, pte()), Err(Error::Busy));
        let failed = match a.freeze() {
            Err(f) => f,
            Ok(_) => panic!("already frozen"),
        };
        assert!(a.thaw(failed.pins).is_err());
        let failed = match b.thaw(pins) {
            Err(f) => f,
            Ok(_) => panic!("foreign"),
        };
        assert_eq!(failed.error, Error::Conflict);
        assert!(a.thaw(failed.pins).is_ok());
        a.map_4k(
            4096,
            Pte {
                address: 0x801000,
                ..pte()
            },
        )
        .unwrap();
    }
    #[test]
    fn valid_va_and_address_boundaries_reject_before_allocating() {
        let (mut t, s) = new::<8>();
        t.initialize().unwrap();
        assert_eq!(t.map_4k(1, pte()), Err(Error::Mmu(MmuError::Alignment)));
        assert_eq!(
            t.map_4k(1 << 49, pte()),
            Err(Error::Mmu(MmuError::AddressWidth))
        );
        assert_eq!(
            t.map_4k(
                0,
                Pte {
                    address: 1 << 47,
                    ..pte()
                }
            ),
            Err(Error::Mmu(MmuError::AddressWidth))
        );
        assert_eq!(s.borrow().allocations.len(), 1);
    }
    #[test]
    fn shutdown_failure_cannot_resume_table_editing() {
        let (mut t, s) = new::<8>();
        t.initialize().unwrap();
        t.map_4k(0, pte()).unwrap();
        s.borrow_mut().fail_release = true;
        let failed = match t.shutdown() {
            Ok(_) => panic!("cleanup must fail"),
            Err(f) => f,
        };
        let mut t = failed.store;
        assert_eq!(t.state(), State::Closing);
        assert_eq!(t.recover(), Err(Error::Busy));
        assert!(t.map_4k(4096, pte()).is_err());
        s.borrow_mut().fail_release = false;
        assert!(t.shutdown().is_ok());
        assert_eq!(s.borrow().allocations.len(), 0);
    }
    #[test]
    fn sparse_replacement_rolls_back_to_sparse_and_never_discards_live_pte() {
        let (mut tree, observed) = new::<8>();
        tree.initialize().unwrap();
        tree.sparsify_4k(0).unwrap();
        assert_eq!(tree.inspect_4k(0).unwrap()[4], 8);
        let next = observed.borrow().writes.len() + 1;
        observed.borrow_mut().fail_write = next;
        assert!(tree.map_4k(0, pte()).is_err());
        assert_eq!(tree.state(), State::Editable);
        assert_eq!(tree.inspect_4k(0).unwrap()[4], 8);
        observed.borrow_mut().fail_write = 0;
        tree.map_4k(0, pte()).unwrap();
        let mapped = tree.inspect_4k(0).unwrap()[4];
        assert_eq!(tree.sparsify_4k(0), Err(Error::Conflict));
        assert_eq!(tree.inspect_4k(0).unwrap()[4], mapped);
        tree.sparsify_4k(4096).unwrap();
        assert_eq!(tree.unmap_4k(4096), Err(Error::Mmu(MmuError::NotMapped)));
        tree.drain().unwrap();
        assert!(observed.borrow().allocations.is_empty());
    }
    #[test]
    fn retained_pin_storage_cannot_be_replaced_or_used_for_foreign_tree() {
        let (mut tree, _) = new::<5>();
        tree.initialize().unwrap();
        tree.map_4k(0, pte()).unwrap();
        let mut pins = None;
        tree.freeze_retaining(&mut pins).unwrap();
        assert!(pins.is_some());
        assert_eq!(tree.freeze_retaining(&mut pins), Err(Error::Busy));
        assert_eq!(tree.map_4k(4096, pte()), Err(Error::Busy));
        let (mut other, _) = new::<5>();
        other.initialize().unwrap();
        assert_eq!(other.freeze_retaining(&mut pins), Err(Error::Busy));
        assert_eq!(other.state(), State::Editable);
        assert!(tree.thaw(pins.take().unwrap()).is_ok());
        tree.drain().unwrap();
        other.drain().unwrap();
    }
    #[test]
    fn partial_freeze_retaining_recovers_by_thawing_the_retained_pins() {
        let (mut tree, _) = new::<5>();
        tree.initialize().unwrap();
        tree.map_4k(0, pte()).unwrap();
        // Replace the leaf's handle with one from another manager so the pin loop
        // fails after pinning the upper levels: the documented partial state.
        let leaf = tree.nodes.iter().rposition(|n| n.is_some()).unwrap();
        let original = tree.nodes[leaf].as_ref().unwrap().handle;
        let (mut other, _) = new::<5>();
        other.initialize().unwrap();
        let foreign = other.nodes.iter().find_map(|n| n.as_ref()).unwrap().handle;
        tree.nodes[leaf].as_mut().unwrap().handle = foreign;

        let mut pins = None;
        assert!(tree.freeze_retaining(&mut pins).is_err());
        assert!(pins.is_some(), "the partial pins stay retained");
        assert_eq!(tree.state(), State::Frozen);
        // Thawing the retained set releases the pins that were taken and returns
        // the tree to editable.
        assert!(tree.thaw(pins.take().unwrap()).is_ok());
        assert_eq!(tree.state(), State::Editable);

        tree.nodes[leaf].as_mut().unwrap().handle = original;
        tree.drain().unwrap();
    }

    #[test]
    fn thaw_partial_failure_retains_the_remaining_pins_for_retry() {
        let (mut table, _) = new::<5>();
        table.initialize().unwrap();
        table.map_4k(0, pte()).unwrap();
        let mut pins = match table.freeze() {
            Ok(pins) => pins,
            Err(_) => panic!("freeze"),
        };
        let last = pins.pins.iter().rposition(|p| p.is_some()).unwrap();
        let original = pins.pins[last].take().unwrap();

        let (mut other, _) = new::<5>();
        other.initialize().unwrap();
        other.map_4k(0, pte()).unwrap();
        let mut other_pins = match other.freeze() {
            Ok(pins) => pins,
            Err(_) => panic!("freeze"),
        };
        let foreign_idx = other_pins.pins.iter().position(|p| p.is_some()).unwrap();
        let foreign = other_pins.pins[foreign_idx].take().unwrap();
        pins.pins[last] = Some(foreign);

        // Unpinning the foreign pin fails after the earlier pins were released:
        // the state stays Frozen and the remaining pins are returned for retry.
        let mut failure = match table.thaw(pins) {
            Ok(()) => panic!("thaw must fail"),
            Err(failure) => failure,
        };
        assert!(matches!(failure.error, Error::Dma(_)));
        assert_eq!(table.state(), State::Frozen);

        let foreign = failure.pins.pins[last].take().unwrap();
        other_pins.pins[foreign_idx] = Some(foreign);
        failure.pins.pins[last] = Some(original);
        assert!(other.thaw(other_pins).is_ok());
        assert!(table.thaw(failure.pins).is_ok());
        assert_eq!(table.state(), State::Editable);
        table.drain().unwrap();
        other.drain().unwrap();
    }
}
