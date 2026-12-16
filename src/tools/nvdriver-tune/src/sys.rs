//! Minimal Linux FFI declarations (zero external crates).

use std::ffi::{c_char, c_int, c_void};

pub const RTLD_LAZY: c_int = 0x00001;
pub const RTLD_LOCAL: c_int = 0x00000;
pub const LOCK_EX: c_int = 2;
pub const LOCK_UN: c_int = 8;

unsafe extern "C" {
    pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    pub fn dlclose(handle: *mut c_void) -> c_int;
    pub fn flock(fd: c_int, operation: c_int) -> c_int;
    pub fn getpid() -> c_int;
}

/// Returns the current process ID as `u32`.
pub fn current_pid() -> u32 {
    unsafe { getpid() as u32 }
}
