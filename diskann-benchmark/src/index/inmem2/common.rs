/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    fmt::{self, Display, Formatter},
    io::Write,
    sync::Arc,
};

use diskann_benchmark_runner::{
    self as dbr,
    files::InputFile,
    report::Report,
    utils::{
        datatype::{AsDataType, DataType},
        fmt::KeyValue,
    },
};
use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_vector::distance::Metric;

use crate::utils::{datafiles::check_data_type_load, SimilarityMeasure};

/// Parse from a raw DTO with a [`dbr::Checker`].
///
/// The checker is optional to allow for tests to check that examples parse correctly, even
/// if their associated files don't exist.
pub(super) trait FromRawWith: Sized {
    type Raw: ?Sized;
    fn from_raw_with(raw: &Self::Raw, checker: Option<&mut dbr::Checker>) -> anyhow::Result<Self>;
}

impl<T> FromRawWith for Vec<T>
where
    T: FromRawWith<Raw: Sized>,
{
    type Raw = [T::Raw];

    fn from_raw_with(
        raw: &[T::Raw],
        mut checker: Option<&mut dbr::Checker>,
    ) -> anyhow::Result<Self> {
        raw.iter()
            .map(|r| T::from_raw_with(r, checker.as_deref_mut()))
            .collect()
    }
}

/// A tolerance checking trait.
///
/// Checks should follow the requested mode since unit tests cannot validate timed performance
/// but can timing independent values like recall.
pub(super) trait RegressionCheck<T>
where
    T: ?Sized,
{
    fn regression_check(&self, old: &T, new: &T, options: RegressionOptions) -> Report;
}

impl<T, U> RegressionCheck<[T]> for [U]
where
    U: RegressionCheck<T>,
{
    fn regression_check(&self, old: &[T], new: &[T], options: RegressionOptions) -> Report {
        if self.len() != old.len() {
            Report::error(format!(
                "cannot match {} regression checks against {} old values",
                self.len(),
                old.len()
            ))
        } else if self.len() != new.len() {
            Report::error(format!(
                "cannot match {} regression checks against {} new values",
                self.len(),
                new.len()
            ))
        } else {
            let mut builder = Report::builder();
            let iter =
                std::iter::zip(self.iter(), std::iter::zip(old.iter(), new.iter())).enumerate();

            iter.for_each(|(i, (check, (old, new)))| {
                builder.push(i, check.regression_check(old, new, options));
            });

            builder.finish()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RegressionOptions {
    /// Set to `true` if timed operations should be included.
    pub(super) timed: bool,
}

pub(super) mod dto {
    use super::*;

    use serde::{Deserialize, Serialize};

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(in crate::index::inmem2) struct Data {
        pub(super) data_type: DataType,
        pub(super) data: InputFile,
        pub(super) distance: SimilarityMeasure,
    }

    impl Data {
        pub(in crate::index::inmem2) fn example() -> Self {
            Self {
                data_type: DataType::Float32,
                data: InputFile::new("path/to/data"),
                distance: SimilarityMeasure::SquaredL2,
            }
        }
    }
}

/// A handle to a data-set living somewhere on disk.
///
/// Datasets are characterized by their data type, their source file, and their distance
/// metric.
#[derive(Debug)]
pub(super) struct Data {
    data_type: DataType,
    data: InputFile,
    distance: Metric,
}

impl Data {
    /// Create a new [`Data`].
    pub(super) fn new(data_type: DataType, data: InputFile, distance: Metric) -> Self {
        Self {
            data_type,
            data,
            distance,
        }
    }

    /// Return the [`Metric`] used for the dataset.
    pub(super) fn distance(&self) -> Metric {
        self.distance
    }

    /// Return the [`DataType`] for the dataset.
    pub(super) fn data_type(&self) -> DataType {
        self.data_type
    }

    /// Load the dataset into memory.
    ///
    /// Returns an error if `T` does not match [`Self::data_type`], or if the load fails
    /// for any other reason (missing file, corrupt file etc).
    pub(super) fn load<T>(
        &self,
        output: Option<&mut dyn dbr::Output>,
    ) -> anyhow::Result<rowmajor::Owned<T>>
    where
        T: AsDataType + bytemuck::Pod,
    {
        check_data_type_load::<T>(self.data_type)?;

        let data =
            crate::utils::datafiles::load_dataset(crate::utils::datafiles::BinFile(&self.data))?;

        if let Some(mut output) = output {
            writeln!(
                output,
                "Loaded {} points of dim {} as type {} from {}\n",
                data.nrows(),
                data.ncols(),
                T::DATA_TYPE,
                self.data.display(),
            )?;
        }

        Ok(data)
    }

    /// Load the dataset and packaged it into an [`Arc`].
    ///
    /// See: [`Self::load`].
    pub(super) fn load_arc<T>(
        &self,
        output: Option<&mut dyn dbr::Output>,
    ) -> anyhow::Result<Arc<rowmajor::Owned<T>>>
    where
        T: AsDataType + bytemuck::Pod,
    {
        self.load(output).map(Arc::new)
    }
}

impl FromRawWith for Data {
    type Raw = dto::Data;
    fn from_raw_with(raw: &dto::Data, checker: Option<&mut dbr::Checker>) -> anyhow::Result<Self> {
        let dto::Data {
            data_type,
            data,
            distance,
        } = raw;

        let mut data = data.clone();
        if let Some(checker) = checker {
            data.resolve(checker)?;
        }

        Ok(Self::new(*data_type, data, (*distance).into()))
    }
}

impl Display for Data {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let mut kv = KeyValue::new();
        kv.push("data_type", &self.data_type);
        kv.push("data", &self.data);
        kv.push("distance", &self.distance);
        write!(f, "{}", kv)
    }
}

///////////
// tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_data_example() {
        assert!(Data::from_raw_with(&dto::Data::example(), None).is_ok());
    }
}
