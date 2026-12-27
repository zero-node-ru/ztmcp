//! Library target shared by the `ztmcp` binary and the `libztmcp.so` C ABI.
//!
//! The binary (`src/main.rs`) imports these modules from the library instead of
//! declaring its own copies, so both targets compile the same code once.

pub mod bm25;
pub mod guard;
pub mod gui;
#[cfg(feature = "web-rag")]
pub mod obscura;
pub mod protocol;
#[cfg(feature = "web-rag")]
pub mod rag;
pub mod fs_rag;
pub mod mcp_mux;
pub mod tools;
pub mod worker;
#[cfg(feature = "zero-text")]
pub mod zero_text;
