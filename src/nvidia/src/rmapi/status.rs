//! NV_STATUS values the RM API paths of this module return (nvstatuscodes.h names).
use nv_rs_abi::NvStatus;

pub const OK: NvStatus = NvStatus(0);
pub const BUFFER_TOO_SMALL: NvStatus = NvStatus(0x02);
pub const BUSY_RETRY: NvStatus = NvStatus(0x03);
pub const INSERT_DUPLICATE_NAME: NvStatus = NvStatus(0x19);
pub const INSUFFICIENT_RESOURCES: NvStatus = NvStatus(0x1a);
pub const INSUFFICIENT_PERMISSIONS: NvStatus = NvStatus(0x1b);
pub const ILLEGAL_ACTION: NvStatus = NvStatus(0x16);
/// What `NV_ESC_REGISTER_FD` answers when the calling file already has another role.
pub const IN_USE: NvStatus = NvStatus(0x17);
pub const INVALID_ADDRESS: NvStatus = NvStatus(0x1e);
pub const INVALID_ARGUMENT: NvStatus = NvStatus(0x1f);
pub const INVALID_CHANNEL: NvStatus = NvStatus(0x21);
pub const INVALID_CLASS: NvStatus = NvStatus(0x22);
pub const INVALID_CLIENT: NvStatus = NvStatus(0x23);
pub const INVALID_DATA: NvStatus = NvStatus(0x25);
pub const INVALID_DEVICE: NvStatus = NvStatus(0x26);
pub const INVALID_OBJECT_HANDLE: NvStatus = NvStatus(0x33);
pub const INVALID_OBJECT_PARENT: NvStatus = NvStatus(0x36);
pub const INVALID_PARAM_STRUCT: NvStatus = NvStatus(0x3a);
pub const INVALID_PARAMETER: NvStatus = NvStatus(0x3b);
pub const INVALID_POINTER: NvStatus = NvStatus(0x3d);
pub const INVALID_REQUEST: NvStatus = NvStatus(0x3f);
pub const INVALID_STATE: NvStatus = NvStatus(0x40);
pub const NO_MEMORY: NvStatus = NvStatus(0x51);
pub const NOT_READY: NvStatus = NvStatus(0x55);
pub const NOT_SUPPORTED: NvStatus = NvStatus(0x56);
pub const OBJECT_NOT_FOUND: NvStatus = NvStatus(0x57);
pub const OUT_OF_RANGE: NvStatus = NvStatus(0x5b);
pub const PROTECTION_FAULT: NvStatus = NvStatus(0x5f);
pub const STATE_IN_USE: NvStatus = NvStatus(0x63);
pub const TIMEOUT: NvStatus = NvStatus(0x65);
pub const TIMEOUT_RETRY: NvStatus = NvStatus(0x66);
/// A control on a resource that was invalidated because a resource it depends on went away.
pub const RESOURCE_LOST: NvStatus = NvStatus(0x6e);
/// What the FINN deserializer returns for a serialized request on these interfaces.
pub const LIB_RM_VERSION_MISMATCH: NvStatus = NvStatus(0x6a);
/// Return value of `_nv000800rm` for an escape number it does not know.
pub const UNKNOWN_ESCAPE: NvStatus = NvStatus(0xffff);
pub const INVALID_BASE: NvStatus = NvStatus(0x20);
pub const INVALID_FLAGS: NvStatus = NvStatus(0x29);
pub const INVALID_LIMIT: NvStatus = NvStatus(0x2e);
pub const INVALID_OBJECT: NvStatus = NvStatus(0x31);
pub const INVALID_OWNER: NvStatus = NvStatus(0x39);
/// `NV_ESC_FREE_OS_EVENT` for a (client, descriptor) pair without a record.
pub const INVALID_EVENT: NvStatus = NvStatus(0x28);
/// No channel group id is left (`kfifoChidMgrAllocChannelGroupHwID`).
pub const NO_FREE_FIFOS: NvStatus = NvStatus(0x4f);
