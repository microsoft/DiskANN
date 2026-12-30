/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{fmt, fmt::Display, num::NonZeroUsize, str::FromStr};

use diskann_quantization::num::Positive;
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{self, Visitor},
};
use thiserror::Error;

const EXPECTED_QUANTIZATION_TEMPLATE: &str = "Expected 'PQ_N', 'SQ_NBITS'(STDDEV=2.0 by default), 'SQ_NBITS_STDDEV', or 'SPHERICAL_NBITS', got: ";

/// Quantization used during Vamana graph construction, not disk search.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum Quantization {
    /// Product Quantization (PQ)
    PQ {
        /// Number of PQ chunks
        num_chunks: NonZeroUsize,
    },
    /// Scalar Quantization (SQ)
    SQ {
        /// Number of bits per dimension (wire format accepts other widths; training requires 1).
        nbits: usize,
        /// The number of maximal standard deviations to use for the
        /// encoding's dynamic range. This number **must** be positive, and generally should
        /// be greater than 1.0.
        standard_deviation: Option<Positive<f64>>,
    },
    /// Spherical quantization.
    Spherical(SphericalBits),
}

#[derive(Debug, Error)]
#[error("Invalid quantization type: {0:?}")]
pub struct QuantizationTypeParseError(String);

/// Supported spherical quantization bit widths.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum SphericalBits {
    One,
}

impl SphericalBits {
    pub const fn as_usize(self) -> usize {
        match self {
            Self::One => 1,
        }
    }
}

impl FromStr for SphericalBits {
    type Err = QuantizationTypeParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "1" => Ok(Self::One),
            _ => Err(QuantizationTypeParseError(format!(
                "Unsupported spherical quantization bit width: {}",
                s
            ))),
        }
    }
}

impl Display for SphericalBits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_usize().fmt(f)
    }
}

impl FromStr for Quantization {
    type Err = QuantizationTypeParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let invalid =
            || QuantizationTypeParseError(format!("{} {}", EXPECTED_QUANTIZATION_TEMPLATE, s));
        let clean = s.trim().to_lowercase();
        let parts = clean.split('_').collect::<Vec<_>>();
        match parts.as_slice() {
            ["pq", chunks] => {
                let chunks = chunks.parse().map_err(|_| invalid())?;
                let num_chunks = NonZeroUsize::new(chunks).ok_or_else(|| {
                    QuantizationTypeParseError("The num_chunks should be more than 0 for PQ".into())
                })?;
                Ok(Self::PQ { num_chunks })
            }
            ["sq", bits] | ["sq", bits, _] => {
                let nbits = bits.parse().map_err(|_| invalid())?;
                let standard_deviation = parts
                    .get(2)
                    .map(|s| {
                        let value = s.parse().map_err(|_| invalid())?;
                        Positive::new(value).map_err(|_| invalid())
                    })
                    .transpose()?;
                Ok(Self::SQ {
                    nbits,
                    standard_deviation,
                })
            }
            ["spherical", bits] => Ok(Self::Spherical(bits.parse()?)),
            _ => Err(invalid()),
        }
    }
}

impl Display for Quantization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PQ { num_chunks } => write!(f, "PQ_{num_chunks}"),
            Self::Spherical(nbits) => write!(f, "SPHERICAL_{nbits}"),
            Self::SQ {
                nbits,
                standard_deviation,
            } => match standard_deviation {
                Some(sd) => write!(f, "SQ_{nbits}_{}", sd.into_inner()),
                None => write!(f, "SQ_{nbits}"),
            },
        }
    }
}

struct QuantizationVisitor;

impl Visitor<'_> for QuantizationVisitor {
    type Value = Quantization;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a quantization string like \"PQ_192\"")
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Quantization, E> {
        value.parse().map_err(E::custom)
    }
}

impl Serialize for Quantization {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Quantization {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_str(QuantizationVisitor)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case("pq_64", Quantization::PQ { num_chunks: NonZeroUsize::new(64).unwrap() }, "PQ_64")]
    #[case("SQ_1", Quantization::SQ { nbits: 1, standard_deviation: None }, "SQ_1")]
    #[case("SQ_1_2.0", Quantization::SQ {
        nbits: 1,
        standard_deviation: Some(Positive::new(2.0).unwrap())
    }, "SQ_1_2")]
    #[case(" sq_8_2.98 ", Quantization::SQ {
        nbits: 8,
        standard_deviation: Some(Positive::new(2.98).unwrap())
    }, "SQ_8_2.98")]
    #[case(
        "Spherical_1",
        Quantization::Spherical(SphericalBits::One),
        "SPHERICAL_1"
    )]
    fn legacy_wire_format(
        #[case] input: &str,
        #[case] expected: Quantization,
        #[case] canonical: &str,
    ) {
        let old_bytes = bincode::serialize(canonical).unwrap();
        let input_bytes = bincode::serialize(input).unwrap();
        assert_eq!(input.parse::<Quantization>().unwrap(), expected);
        assert_eq!(expected.to_string(), canonical);
        assert_eq!(bincode::serialize(&expected).unwrap(), old_bytes);
        assert_eq!(
            bincode::deserialize::<Quantization>(&input_bytes).unwrap(),
            expected
        );
    }

    #[test]
    fn invalid_quantization() {
        for input in [
            "",
            "FP",
            " fP ",
            "FP_1",
            "invalid",
            "PQ_abc",
            "PQ128",
            "PQ_4_",
            "PQ_0",
            "SQ_2.0",
            "SQ_1_-1",
            "SQ_1_2.0_3",
            "SQ_1_abc",
            "SPHERICAL",
            "SPHERICAL_0",
            "SPHERICAL_2",
            "SPHERICAL_abc",
        ] {
            assert!(input.parse::<Quantization>().is_err(), "{input}");
        }
    }
}
