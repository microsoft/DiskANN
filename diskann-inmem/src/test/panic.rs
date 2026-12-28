/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::any::Any;

/// Attempt to retrieve the contents of `err` as a `&str` or `String` and return the payload.
///
/// This is used when inspecting the payload of internal panic messages.
///
/// # Panics
///
/// Panics if `err` is not a `&str` or `String`.
pub(crate) fn panic_message(err: &Box<dyn Any + Send>) -> &str {
    if let Some(message) = err.downcast_ref::<&str>() {
        message
    } else if let Some(message) = err.downcast_ref::<String>() {
        message
    } else {
        panic!("panic payload is not a string");
    }
}
