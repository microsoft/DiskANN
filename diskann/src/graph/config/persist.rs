/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_record::{Version, load, save};

use super::{
    Builder, Config, IntraBatchCandidates, MaxDegree, PruneKind, experimental::InsertRetry,
};

impl save::Save for PruneKind {
    const VERSION: Version = Version::new(0, 1);

    fn save(&self, _: save::Context<'_>) -> save::Result<save::Record<'_>> {
        match self {
            Self::TriangleInequality => save::Record::variant("TriangleInequality", ()),
            Self::Occluding => save::Record::variant("Occluding", ()),
        }
    }
}

impl load::Load<'_> for PruneKind {
    const VERSION: Version = <Self as save::Save>::VERSION;

    fn load(object: load::Object<'_>) -> load::Result<Self> {
        let (tag, payload) = object.variant()?;
        match tag {
            "TriangleInequality" => payload.load().map(|()| Self::TriangleInequality),
            "Occluding" => payload.load().map(|()| Self::Occluding),
            _ => Err(load::error::Kind::UnknownVariant.into()),
        }
    }

    fn load_legacy(_: load::Object<'_>) -> load::Result<Self> {
        Err(load::error::Kind::UnknownVersion.into())
    }
}

impl save::Save for IntraBatchCandidates {
    const VERSION: Version = Version::new(0, 1);

    fn save(&self, _: save::Context<'_>) -> save::Result<save::Record<'_>> {
        match self {
            Self::None => save::Record::variant("None", ()),
            Self::Max(max) => save::Record::variant("Max", *max),
            Self::All => save::Record::variant("All", ()),
        }
    }
}

impl load::Load<'_> for IntraBatchCandidates {
    const VERSION: Version = <Self as save::Save>::VERSION;

    fn load(object: load::Object<'_>) -> load::Result<Self> {
        let (tag, payload) = object.variant()?;
        match tag {
            "None" => payload.load().map(|()| Self::None),
            "Max" => payload.load().map(Self::Max),
            "All" => payload.load().map(|()| Self::All),
            _ => Err(load::error::Kind::UnknownVariant.into()),
        }
    }

    fn load_legacy(_: load::Object<'_>) -> load::Result<Self> {
        Err(load::error::Kind::UnknownVersion.into())
    }
}

impl save::Save for Config {
    const VERSION: Version = Version::new(0, 1);

    fn save(&self, context: save::Context<'_>) -> save::Result<save::Record<'_>> {
        Ok(diskann_record::save_fields!(
            self,
            context,
            [
                pruned_degree,
                max_degree,
                l_build,
                alpha,
                prune_kind,
                max_occlusion_size,
                max_backedges,
                max_minibatch_par,
                intra_batch_candidates,
                saturate_after_prune,
                experimental_insert_retry,
            ]
        ))
    }
}

impl load::Load<'_> for Config {
    const VERSION: Version = <Self as save::Save>::VERSION;

    fn load(object: load::Object<'_>) -> load::Result<Self> {
        let mut builder = Builder::new(
            object.field("pruned_degree")?,
            MaxDegree::new(object.field("max_degree")?),
            object.field("l_build")?,
            object.field("prune_kind")?,
        );
        builder
            .alpha(object.field("alpha")?)
            .max_occlusion_size(object.field("max_occlusion_size")?)
            .max_backedges(object.field("max_backedges")?)
            .max_minibatch_par(object.field("max_minibatch_par")?)
            .intra_batch_candidates(object.field("intra_batch_candidates")?)
            .saturate_after_prune(object.field("saturate_after_prune")?);
        if let Some(retry) = object.field("experimental_insert_retry")? {
            builder.insert_retry(retry);
        }
        builder.build().map_err(load::Error::new)
    }

    fn load_legacy(_: load::Object<'_>) -> load::Result<Self> {
        Err(load::error::Kind::UnknownVersion.into())
    }
}

impl save::Save for InsertRetry {
    const VERSION: Version = Version::new(0, 1);

    fn save(&self, _: save::Context<'_>) -> save::Result<save::Record<'_>> {
        let mut record = save::Record::empty();
        record.insert("max_retries", self.max_retries())?;
        record.insert(
            "retry_if_candidates_shorter_than",
            self.retry_if_candidates_shorter_than(),
        )?;
        record.insert("saturate_on_last_attempt", self.saturate_on_last_attempt())?;
        Ok(record)
    }
}

impl load::Load<'_> for InsertRetry {
    const VERSION: Version = <Self as save::Save>::VERSION;

    fn load(object: load::Object<'_>) -> load::Result<Self> {
        Ok(Self::new(
            object.field("max_retries")?,
            object.field("retry_if_candidates_shorter_than")?,
            object.field("saturate_on_last_attempt")?,
        ))
    }

    fn load_legacy(_: load::Object<'_>) -> load::Result<Self> {
        Err(load::error::Kind::UnknownVersion.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_config_is_rejected() {
        struct Invalid<'a>(&'a Config, fn(&mut save::Record<'_>));

        impl save::Save for Invalid<'_> {
            const VERSION: Version = <Config as save::Save>::VERSION;

            fn save(&self, context: save::Context<'_>) -> save::Result<save::Record<'_>> {
                let mut record = save::Save::save(self.0, context)?;
                (self.1)(&mut record);
                Ok(record)
            }
        }

        let config = Builder::new(16, MaxDegree::new(24), 50, PruneKind::TriangleInequality)
            .build()
            .unwrap();
        let corruptions: &[fn(&mut save::Record<'_>)] = &[
            |record| {
                record.insert("max_degree", 8u32).unwrap();
            },
            |record| {
                let unknown = save::Record::variant("Unknown", ()).unwrap();
                record
                    .insert(
                        "prune_kind",
                        unknown.into_value(<PruneKind as save::Save>::VERSION),
                    )
                    .unwrap();
            },
            |record| {
                let zero = save::Record::variant("Max", 0u32).unwrap();
                record
                    .insert(
                        "intra_batch_candidates",
                        zero.into_value(<IntraBatchCandidates as save::Save>::VERSION),
                    )
                    .unwrap();
            },
            |record| {
                record
                    .insert(
                        "experimental_insert_retry",
                        save::Record::empty().into_value(Version::new(9, 0)),
                    )
                    .unwrap();
            },
        ];
        for &corrupt in corruptions {
            let memory = save::save_to_memory(&Invalid(&config, corrupt)).unwrap();
            assert!(
                !load::load_from_memory::<Config>(&memory)
                    .unwrap_err()
                    .is_recoverable()
            );
        }
    }

    #[test]
    fn config_round_trip() {
        for candidates in [
            IntraBatchCandidates::All,
            IntraBatchCandidates::None,
            IntraBatchCandidates::new(u32::MAX),
        ] {
            let kind = if candidates.is_none() {
                PruneKind::TriangleInequality
            } else {
                PruneKind::Occluding
            };
            let mut builder = Builder::new(16, MaxDegree::slack(1.5), 50, kind);
            builder.intra_batch_candidates(candidates);
            if !candidates.is_none() {
                builder
                    .alpha(1.75)
                    .max_occlusion_size(100)
                    .backedge_ratio(0.5)
                    .max_minibatch_par(7)
                    .saturate_after_prune(true)
                    .insert_retry(InsertRetry::new(
                        2.try_into().unwrap(),
                        9.try_into().unwrap(),
                        true,
                    ));
            }
            let config = builder.build().unwrap();
            let memory = save::save_to_memory(&config).unwrap();
            assert_eq!(load::load_from_memory::<Config>(&memory).unwrap(), config);
        }
    }
}
