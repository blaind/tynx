//! The constructors of the module, with which crates like CubeCL register their parts.
//!
//! A linker that sees nobody call them takes every export for the only call that the module will
//! ever get, and lets each one run them all first. With CubeCL that takes milliseconds, for every
//! call from JavaScript. The build script exports them, which tells the linker to stay out of it.

use js_sys::{Function, Reflect};
use wasm_bindgen::prelude::*;

/// Run them all, once, before anything else.
pub(crate) fn run() {
    let name = JsValue::from_str("__wasm_call_ctors");
    // The tests of this crate are linked without the export, so the linker still does it there.
    if let Ok(constructors) = Reflect::get(&wasm_bindgen::exports(), &name)
        && let Some(constructors) = constructors.dyn_ref::<Function>()
    {
        let ran = constructors.call0(&JsValue::NULL);
        ran.expect("the constructors do not throw");
    }
}
