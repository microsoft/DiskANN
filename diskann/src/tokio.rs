/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use crate::{ANNError, ANNResult};

/// A hook for spawning futures.
///
/// Implementations should schedule the supplied future and return its corresponding
/// [`tokio::task::JoinHandle`]. The future may be wrapped for instrumentation, but the
/// returned handle must represent its completion and support cancellation.
pub trait Spawn {
    /// Spawn `fut` as a task.
    fn spawn<F>(&self, fut: F) -> tokio::task::JoinHandle<F::Output>
    where
        F: std::future::Future<Output: Send + 'static> + Send + 'static;
}

impl Spawn for tokio::runtime::Handle {
    fn spawn<F>(&self, future: F) -> tokio::task::JoinHandle<F::Output>
    where
        F: std::future::Future<Output: Send + 'static> + Send + 'static,
    {
        tokio::runtime::Handle::spawn(self, future)
    }
}

impl Spawn for tokio::runtime::Runtime {
    fn spawn<F>(&self, future: F) -> tokio::task::JoinHandle<F::Output>
    where
        F: std::future::Future<Output: Send + 'static> + Send + 'static,
    {
        tokio::runtime::Runtime::spawn(self, future)
    }
}

//--------//
// Errors //
//--------//

/// Aggregate of multiple errors.
///
/// Useful for reporting all errors from a collection of spawned tasks.
#[derive(Debug)]
pub(crate) struct AggregateError(Vec<ANNError>);

impl AggregateError {
    /// Check if `errors` is empty. If so, return `errors`.
    ///
    /// Otherwise, construct an [`AggregateError`] around all errors.
    pub(crate) fn check(errors: Vec<ANNError>) -> Result<Vec<ANNError>, Self> {
        if errors.is_empty() {
            Ok(errors)
        } else {
            Err(Self(errors))
        }
    }
}

impl std::fmt::Display for AggregateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} tasks failed", self.0.len())?;
        for error in self.0.iter() {
            write!(f, "\n* {}", error)?;
        }
        Ok(())
    }
}

impl std::error::Error for AggregateError {}

crate::convert_error!(AggregateError);

/// Aggregate error for errors when joining all tasks used for a batch operation.
#[derive(Debug)]
pub(crate) struct BatchError(BatchErrorInner);

impl BatchError {
    /// Join all tasks in `tasks` and merge the outcome with `overall`, returning `Ok`
    /// only if `overall` is `Ok` and no task join yields `tokio::task::JoinError`.
    ///
    /// This function should only be called if all entries in `tasks` are expected to be
    /// finishing or crashed. It will not pre-emptively abort any entry in `tasks`.
    ///
    /// Additionally, the guarantee that all entries in `tasks` are complete is only valid
    /// upon successful completion of the returned [`std::future::Future`].
    pub(crate) async fn join_all<T>(
        overall: ANNResult<T>,
        tasks: Vec<tokio::task::JoinHandle<()>>,
    ) -> Result<T, Self> {
        let mut errors = Vec::new();
        for (i, task) in tasks.into_iter().enumerate() {
            if let Err(err) = task.await {
                errors.push((i, err));
            }
        }

        match (overall, errors.is_empty()) {
            (Ok(v), true) => Ok(v),
            (Ok(_), false) => Err(Self(BatchErrorInner::TaskJoin(errors))),
            (Err(overall), true) => Err(Self(BatchErrorInner::Overall(overall))),
            (Err(overall), false) => Err(Self(BatchErrorInner::Both { overall, errors })),
        }
    }
}

impl std::fmt::Display for BatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for BatchError {}

crate::convert_error!(BatchError);

#[derive(Debug)]
enum BatchErrorInner {
    Overall(ANNError),
    TaskJoin(Vec<(usize, tokio::task::JoinError)>),
    Both {
        overall: ANNError,
        errors: Vec<(usize, tokio::task::JoinError)>,
    },
}

impl std::fmt::Display for BatchErrorInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn fmt_tasks(
            errors: &[(usize, tokio::task::JoinError)],
            f: &mut std::fmt::Formatter<'_>,
        ) -> std::fmt::Result {
            write!(f, "{} tasks failed", errors.len())?;
            for (i, task) in errors.iter() {
                write!(f, "\n* task {}: {}", i, task)?;
            }
            Ok(())
        }

        match self {
            Self::Overall(err) => write!(f, "{}", err),
            Self::TaskJoin(errors) => {
                writeln!(
                    f,
                    "Batch operation completed but not all tasks completed successfully"
                )?;
                fmt_tasks(errors, f)
            }
            Self::Both { overall, errors } => {
                writeln!(f, "{}", overall)?;
                fmt_tasks(errors, f)
            }
        }
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::assert_matches;

    use diskann_utils::assert_contains;

    #[test]
    fn test_aggregate_error_empty() {
        assert!(AggregateError::check(Vec::new()).unwrap().is_empty());
    }

    #[test]
    fn test_aggregate_error_single() {
        let error = ANNError::message("worker failed");
        let expected = format!("1 tasks failed\n* {error}");

        let aggregate = AggregateError::check(vec![error]).unwrap_err();
        assert_eq!(aggregate.to_string(), expected);
    }

    #[test]
    fn test_aggregate_error_multiple() {
        let first = ANNError::message("first worker failed");
        let second = ANNError::message("second worker failed");
        let third = ANNError::message("third worker failed");
        let expected = format!("3 tasks failed\n* {first}\n* {second}\n* {third}");

        let aggregate = AggregateError::check(vec![first, second, third]).unwrap_err();
        assert_eq!(aggregate.to_string(), expected);

        let error: ANNError = aggregate.into();
        assert_contains!(error.to_string(), expected);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_join_all_success() {
        let value = BatchError::join_all(Ok(String::from("result")), Vec::new())
            .await
            .unwrap();
        assert_eq!(value, "result");

        // Verify that the spawned tasks completes before `join_all` completes, so that
        // after `join_all`, we see the side-effect of the task.
        let (sender, mut receiver) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(async move {
            sender.send(()).unwrap();
        });
        BatchError::join_all(Ok(()), vec![task]).await.unwrap();

        assert_eq!(receiver.try_recv(), Ok(()));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_join_all_overall_error() {
        let overall = ANNError::message("operation failed");
        let expected = overall.to_string();
        let (sender, mut receiver) = tokio::sync::oneshot::channel();
        let tasks = vec![tokio::spawn(async move {
            sender.send(()).unwrap();
        })];

        let error = BatchError::join_all(Err::<(), _>(overall), tasks)
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), expected);
        assert_matches!(error.0, BatchErrorInner::Overall(_));
        assert_eq!(receiver.try_recv(), Ok(()));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_join_all_task_errors_drains_remaining_tasks() {
        let panicked = tokio::spawn(async { panic!("worker failed") });
        while !panicked.is_finished() {
            tokio::task::yield_now().await;
        }

        let succeeded = tokio::spawn(async {});
        let cancelled = tokio::spawn(std::future::pending::<()>());
        cancelled.abort();
        let (release, wait) = tokio::sync::oneshot::channel();
        let (finished, mut completion) = tokio::sync::oneshot::channel();
        let remaining = tokio::spawn(async move {
            wait.await.unwrap();
            finished.send(()).unwrap();
        });

        let mut joining = std::pin::pin!(BatchError::join_all(
            Ok(()),
            vec![panicked, succeeded, cancelled, remaining],
        ));
        assert!(futures_util::poll!(joining.as_mut()).is_pending());
        release.send(()).unwrap();
        let error = joining.await.unwrap_err();

        assert_eq!(completion.try_recv(), Ok(()));
        let message = error.to_string();
        assert!(!message.ends_with('\n'));
        assert!(!message.contains("\n\n"));
        assert_contains!(message, "\n2 tasks failed\n* task 0:");
        assert_contains!(message, "\n* task 2:");
        let BatchErrorInner::TaskJoin(errors) = error.0 else {
            panic!("expected task join errors");
        };
        assert_eq!(errors.len(), 2);
        assert_eq!(errors[0].0, 0);
        assert!(errors[0].1.is_panic());
        assert_eq!(errors[1].0, 2);
        assert!(errors[1].1.is_cancelled());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_join_all_combined_errors() {
        let overall = ANNError::message("operation failed");
        let expected = overall.to_string();
        let task = tokio::spawn(async { panic!("worker failed too") });
        let error = BatchError::join_all(Err::<(), _>(overall), vec![task])
            .await
            .unwrap_err();

        let message = error.to_string();
        assert_contains!(message, format!("{expected}\n1 tasks failed\n* task 0:"));
        assert!(!message.ends_with('\n'));
        let BatchErrorInner::Both { overall, errors } = error.0 else {
            panic!("expected overall and task join errors");
        };
        assert_eq!(overall.to_string(), expected);
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].0, 0);
        assert!(errors[0].1.is_panic());
    }
}
