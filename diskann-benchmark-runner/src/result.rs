/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A utility for providing incremental saving of results.

use std::path::Path;

use serde::{Deserialize, Serialize, Serializer, ser::SerializeSeq};

use crate::runner::{Sink, Source};

/// A helper to generate incremental snapshots of data while a benchmark is progressing.
///
/// Benchmark implementations may use this to save results as they become available rather
/// than waiting until the end.
#[derive(Debug, Clone, Copy)]
pub struct Checkpoint<'a> {
    current: &'a [RawResult],
    next_input: &'a serde_json::Value,
    path: Option<&'a Path>,
}

impl<'a> Checkpoint<'a> {
    /// Create a new check-point that serializes `current` with a raw result consisting of
    /// `next_input` and whatever is passed to [`Self::checkpoint`].
    ///
    /// This is meant to be used in context where we wish to incrementally save new results
    /// along with all the results generated so far.
    pub(crate) fn new(
        current: &'a [RawResult],
        next_input: &'a serde_json::Value,
        sink: Sink<'a>,
    ) -> Self {
        let path = match sink {
            Sink::Null => None,
            Sink::File(path) => Some(path),
        };

        Self {
            current,
            next_input,
            path,
        }
    }

    /// Treat `partial` as a new partial result for the current contents of the checkpoint.
    ///
    /// All previously generated results will be saved and `partial` will be grouped at
    /// the current input stored in the checkpoint.
    pub fn checkpoint<T: Serialize + ?Sized>(&self, partial: &T) -> anyhow::Result<()> {
        match self.path {
            Some(path) => atomic_save(path, &self.appended(partial)?),
            None => Ok(()),
        }
    }

    /// Return the value that [`Self::checkpoint`] would save for `partial`.
    #[cfg(test)]
    pub(crate) fn snapshot<T: Serialize + ?Sized>(
        &self,
        partial: &T,
    ) -> anyhow::Result<serde_json::Value> {
        Ok(serde_json::to_value(self.appended(partial)?)?)
    }

    fn appended<T: Serialize + ?Sized>(&self, partial: &T) -> anyhow::Result<Appended<'a>> {
        Ok(Appended {
            current: self.current,
            next_input: self.next_input,
            partial: serde_json::to_value(partial)?,
        })
    }
}

/// Atomically save the serializable `object` to a JSON file at `path`.
///
/// This function works by first serializing to `format!("{}.temp", path)` and then using
/// `std::fs::rename`, making the operation safe from interrupts.
///
/// This can fail for a number of reasons:
///
/// 1. `path` is not an valid file path.
/// 2. The temporary file `format!("{}.temp", path)` already exists.
/// 3. Serialization fails.
/// 4. Renaming fails.
pub(crate) fn atomic_save<T>(path: &Path, object: &T) -> anyhow::Result<()>
where
    T: Serialize + ?Sized,
{
    let temp = format!("{}.temp", path.display());
    if Path::new(&temp).exists() {
        return Err(anyhow::Error::msg(format!(
            "Temporary file {} already exists. Aborting!",
            temp
        )));
    }

    let buffer = std::fs::File::create(&temp)?;
    serde_json::to_writer_pretty(buffer, object)?;
    std::fs::rename(&temp, path)?;
    Ok(())
}

/// A utility for loading results previously saved via [`Checkpoint::checkpoint`].
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct RawResult {
    pub(crate) input: serde_json::Value,
    pub(crate) results: serde_json::Value,
}

impl RawResult {
    pub(crate) fn new(input: serde_json::Value, results: serde_json::Value) -> Self {
        Self { input, results }
    }

    pub(crate) fn load(source: Source<'_>) -> anyhow::Result<Vec<Self>> {
        source.load()
    }

    fn as_single_result(&self) -> SingleResult<'_> {
        SingleResult {
            input: &self.input,
            results: &self.results,
        }
    }
}

////////////////////////////
// Implementation Details //
////////////////////////////

// The serialized form of a single `{ input, results }` pair.
#[derive(Debug, Serialize)]
struct SingleResult<'a> {
    input: &'a serde_json::Value,
    results: &'a serde_json::Value,
}

/// A lazily appended partial data result.
///
/// Note: this must be kept in-sync with [`crate::runner::Results`].
struct Appended<'a> {
    current: &'a [RawResult],
    next_input: &'a serde_json::Value,
    partial: serde_json::Value,
}

impl Serialize for Appended<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut seq = serializer.serialize_seq(Some(self.current.len() + 1))?;
        let appended = SingleResult {
            input: self.next_input,
            results: &self.partial,
        };

        self.current
            .iter()
            .map(|raw| raw.as_single_result())
            .chain(std::iter::once(appended))
            .try_for_each(|single| seq.serialize_element(&single))?;

        seq.end()
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use serde::Deserialize;
    use serde_json::value::Value;

    use super::*;
    use crate::{test::TypeInput, utils::datatype::DataType};

    fn load_from_file<T>(path: &std::path::Path) -> T
    where
        T: for<'a> Deserialize<'a>,
    {
        let file = std::fs::File::open(path).unwrap();
        let reader = std::io::BufReader::new(file);
        serde_json::from_reader(reader).unwrap()
    }

    // Check that each result has the form:
    // ```
    // {
    //     input: <input-object>,
    //     results: <result-object>,
    // }
    // ```
    fn check_results(results: &[Value], inputs: &[TypeInput], expected: &[Value]) {
        assert_eq!(results.len(), inputs.len());
        assert_eq!(results.len(), expected.len());

        for i in 0..results.len() {
            match &results[i] {
                Value::Object(map) => {
                    assert_eq!(
                        map.len(),
                        2,
                        "Each serialized result should only have two top level entries"
                    );
                    let input = TypeInput::deserialize(&map["input"]).unwrap();
                    assert_eq!(input, inputs[i].clone());
                    assert_eq!(map["results"], expected[i]);
                }
                _ => panic!("incorrect formatting for output {}", i),
            }
        }
    }

    #[test]
    fn test_atomic_save() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();

        let message: &str = "hello world";
        let full = path.join("file.json");
        assert!(!full.exists());
        assert!(atomic_save(&full, message).is_ok());
        assert!(full.exists());

        // Deserialize
        let deserialized: String = load_from_file(&full);
        assert_eq!(deserialized, message);

        // Atomic save should fail if the temp file already exists.
        std::fs::File::create(path.join("file.json.temp")).unwrap();

        let err = atomic_save(&full, message).unwrap_err();
        let message = format!("{:?}", err);
        assert!(message.contains("Temporary file"));
        assert!(message.contains("already exists"));
    }

    #[test]
    fn test_checkpoint_snapshot() {
        let inputs = [
            TypeInput::new(DataType::Float32, 1),
            TypeInput::new(DataType::Float16, 2),
        ];

        let serialized: Vec<_> = inputs
            .iter()
            .map(|i| serde_json::to_value(i).unwrap())
            .collect();

        // No completed results: only the partial result is present.
        {
            let checkpoint = Checkpoint::new(&[], &serialized[0], Sink::Null);
            let snapshot = checkpoint.snapshot("some string").unwrap();
            check_results(
                snapshot.as_array().unwrap(),
                &inputs[0..1],
                &[Value::String("some string".into())],
            );
        }

        // One completed result: the partial result is appended after it.
        {
            let current = [RawResult::new(
                serialized[0].clone(),
                serde_json::to_value("some result").unwrap(),
            )];
            let checkpoint = Checkpoint::new(&current, &serialized[1], Sink::Null);
            let snapshot = checkpoint.snapshot("another result").unwrap();
            check_results(
                snapshot.as_array().unwrap(),
                &inputs,
                &[
                    Value::String("some result".into()),
                    Value::String("another result".into()),
                ],
            );
        }
    }

    #[test]
    fn test_checkpoint_writes_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let savepath = dir.path().join("output.json");
        let input = serde_json::to_value(TypeInput::new(DataType::Float32, 1)).unwrap();

        // A null sink writes nothing.
        Checkpoint::new(&[], &input, Sink::Null)
            .checkpoint("ignored")
            .unwrap();
        assert!(!savepath.exists());

        // A file sink writes the snapshot, and repeated calls replace the partial result.
        let checkpoint = Checkpoint::new(&[], &input, Sink::File(&savepath));
        for partial in ["first", "second"] {
            checkpoint.checkpoint(partial).unwrap();
            let reloaded: Value = load_from_file(&savepath);
            assert_eq!(reloaded, checkpoint.snapshot(partial).unwrap());
        }
    }
}
