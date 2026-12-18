/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{path::Path, sync::LazyLock};

/// Normalize a string for comparison.
///
/// Steps taken:
///
/// 1. All leading trailing whitespace is removed.
/// 2. Windows line-endings `\r\n` are replaced with `\n`.
#[doc(hidden)]
pub fn normalize(s: String) -> String {
    let trimmed = s.trim().to_string();
    trimmed.replace("\r\n", "\n")
}

/// Replace all occurrences of `path` in `s` with `replacement`.
///
/// This is useful for scrubbing non-deterministic paths (e.g. temp directories) from test
/// output before comparison.
#[doc(hidden)]
pub fn scrub_path(s: String, path: &std::path::Path, replacement: &str) -> String {
    s.replace(&path.display().to_string(), replacement)
        .replace("\\", "/")
}

/// Replace an absolute path prefix in JSON string values, matching whole path components.
///
/// Nonempty suffixes are written with a leading `/` and `/` separators. Relative prefixes,
/// unmatched strings, and object keys are left unchanged.
#[doc(hidden)]
pub fn scrub_all(value: &mut serde_json::Value, path: &Path, replacement: &str) {
    use serde_json::Value;

    if !path.is_absolute() {
        return;
    }

    let mut pending = vec![value];
    while let Some(value) = pending.pop() {
        match value {
            Value::String(s) => {
                if let Ok(suffix) = Path::new(s.as_str()).strip_prefix(path)
                    && let Some(suffix) = suffix.to_str()
                {
                    let mut scrubbed = String::with_capacity(replacement.len() + suffix.len() + 1);
                    scrubbed.push_str(replacement);
                    if !suffix.is_empty() {
                        for component in suffix.split(std::path::is_separator) {
                            scrubbed.push('/');
                            scrubbed.push_str(component);
                        }
                    }
                    *s = scrubbed;
                }
            }
            Value::Array(values) => pending.extend(values),
            Value::Object(object) => pending.extend(object.values_mut()),
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }
}

// There does not appear to be a supported was of checking whether backtraces are
// enabled without first actually capturing a backtrace.
static BACKTRACE_ENABLED: LazyLock<bool> = LazyLock::new(|| {
    use std::backtrace::{Backtrace, BacktraceStatus};
    Backtrace::capture().status() == BacktraceStatus::Captured
});

/// Strip the backtrace from the string representation of an [`anyhow::Error`] debug
/// diagnostic if running with backtraces enabled.
///
/// This works even if multiple [`anyhow::Error`]s are present.
#[doc(hidden)]
pub fn strip_backtrace(s: String) -> String {
    if !*BACKTRACE_ENABLED {
        return s;
    }

    // Prints with stack traces will looks something like
    // ```
    // while processing input 2 of 2
    //
    // Caused by:
    //     unknown variant `f32`, expected one of `float64`, `float32`, <snip>
    //
    // Stack backtrace:
    //    0: somestuff
    //        more stuff
    // maybe a note
    //
    // ```
    // Importantly, there is an empty line before the stacktrace starts.
    //
    // The loop simply looks for the `Stack backtrace:` line and then ignores lines from
    // that point on until an empty line is observed.
    //
    // When `Stack backtrace:` is observed and a previous empty line exists - that line is
    // removed.
    //
    // This seems to handle cases where printouts have multiple errors just fine.
    let mut in_stacktrace = false;
    let mut lines = Vec::new();
    for line in s.lines() {
        if in_stacktrace {
            if line.is_empty() {
                in_stacktrace = false;
                lines.push(line)
            }
        } else if line == "Stack backtrace:" {
            in_stacktrace = true;

            // Remove a previous empty line (if any).
            if let Some(previous) = lines.last()
                && previous.is_empty()
            {
                lines.pop();
            }
        } else {
            lines.push(line);
        }
    }

    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use std::path::Path;

    #[test]
    fn scrub_all_matches_absolute_path_prefixes_in_values_only() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("machine");
        let key = root.join("dataset");
        let nested = root.join("files").join("second");
        let sibling = root.with_file_name("machine-old").join("file");
        let embedded = format!("loaded {}", nested.display());
        let mut value = json!({
            key.to_str().unwrap(): [
                root.to_str().unwrap(),
                {"file": nested.to_str().unwrap()},
                sibling.to_str().unwrap(),
                embedded,
                r"\d+\.\d+",
                null,
            ],
        });

        super::scrub_all(&mut value, &root, "$ROOT");

        assert_eq!(
            value,
            json!({
                key.to_str().unwrap(): [
                    "$ROOT",
                    {"file": "$ROOT/files/second"},
                    sibling.to_str().unwrap(),
                    embedded,
                    r"\d+\.\d+",
                    null,
                ],
            })
        );
    }

    #[test]
    fn scrub_all_ignores_relative_prefixes() {
        let expected = json!(["v1.2", "./relative/file"]);
        let mut value = expected.clone();
        super::scrub_all(&mut value, Path::new("."), "");
        assert_eq!(value, expected);
    }
}
