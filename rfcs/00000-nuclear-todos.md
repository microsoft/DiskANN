# Nuclear migration TODOs

Audit snapshot: `f8bd8b26`, 2026-12-04. Migration base: `0fefb47f`.
This is the outstanding-work ledger; the original RFC's file list is a historical
review inventory, not a completion checklist. Deferred work is not automatically
required for this PR.

## Landing work

- [X] Resolve inmem2 streaming reclamation boundaries. BigANN storage is sized
  for maximum active points, but delete/reinsert and replacement can exhaust
  physical slots while retired slots await reclamation. A capacity-one
  insert/delete/reinsert probe failed without surviving caller guards and
  succeeded after explicit reclamation. Decide the maintenance contract without
  redesigning scratch or silently unpinning a live `Write`.
- [ ] Add focused streaming coverage for at-capacity replacement and repeated
  delete/reinsert cycles. Cover the internal delete-to-insert boundary of
  `replace`, not just maintenance between runbook stages.
- [X] Repair two filtered-search rustdoc links in
  `diskann-inmem/src/index/mod.rs` to use `search::filtered`.
- [X] Repair seven `InplaceDeleteMethod` links in
  `diskann-bftree/src/provider.rs`, using the appropriate compat or algorithm
  enum for each context.
- [X] Fix the old `Config::new` invocation in the
  `diskann/src/graph/test/index/mod.rs` doctest.
- [X] Fix the old `InlineFilterSearch` path in the inmem index quick-start.
- [X] Fix three `DefaultProvider` examples importing
  `diskann::provider::DefaultContext` in
  `diskann-providers/src/model/graph/provider/async_/inmem/provider.rs`.
- [X] Refresh `diskann/src/graph/search/knn.rs` examples and method documentation
  for the current accessor-based, parameter-receiver API. Remove obsolete
  arguments, unnecessary output preallocation requirements, and timing claims.
- [X] Remove stale constructor/parameter prose in
  `diskann/src/graph/search/scratch.rs` and obsolete `DiskANNIndex` references in
  graph test documentation.
- [X] Correct inmem `read`/`write` documentation: a guard permits one epoch
  advancement, then prevents further advancement while its epoch remains old.
  Short guard lifetimes alone do not ensure immediate slot reuse.
- [X] Measure matched old/new disk search QPS, latency, and allocation behavior.
  Provider/PQ scratch pooling remains; graph candidate/visited/beam reuse was
  lost for callers that enabled the old pool. Decide whether a narrow bridge is
  needed without importing the deferred workspace redesign.
- [X] Rerun strict workspace rustdoc and all workspace doctests after fixes;
  run tests with `DISKANN_TEST` unset to preserve committed baselines.
- [ ] Complete the normal CI matrix, including release checks, other platforms,
  architecture/SDE checks, and coverage; these were not all run locally.
- [ ] Decide whether to replace or remove the template RFC and stale filename
  inventory when preparing the PR narrative.

## Needs further study: batch deletion lifecycle

These are pre-existing classes of concern, not established new migration
blockers. Study candidate selection, logical deletion, data retention, and ID
reuse protection together before changing the lifecycle.

- [ ] Study batch-wide deletion discovery liveness. The generic driver's
  deleted set filters repair destinations, not discovery. The test index marks
  targets deleted after graph work, allowing other targets to consume limited
  replacement slots. On main, workers delete their own targets before discovery,
  but other targets can remain live depending on scheduling. Compat logically
  deletes each minibatch first and retains required TopK query data. Pre-deletion
  alone is not a sufficient fix: the integration must also prevent the internal
  ID from being recycled through discovery, repair, and final adjacency clearing.
  Otherwise a stale batch ID can refer to a newly inserted node. Define the
  protection contract and add focused regressions when resolving it; this audit
  did not reproduce corruption.
- [ ] Study whether to skip repairs whose source is in the deleted batch.
  `Workspace::apply_edge` and update application currently permit them, then
  clear those sources later. This can cause unnecessary work and avoidable
  failures; main also permits this work. Evaluate alongside the ID-reuse and
  lifecycle contract above, and add a focused regression if changing behavior.

## Other findings needing an explicit disposition

- [ ] Reject or explicitly support empty full-precision start-point sets.
  Configuration still accepts them; an earlier probe inserted successfully but
  returned no search results. This predates the migration and was not explicitly
  dispositioned with the accepted follow-ups.

## Explicit follow-ups

- [ ] Optimize streaming deletion only after this PR. Investigate guard
  amortization/reuse and bulk liveness filtering if profiling justifies them;
  current streaming performance was accepted by the author on 2026-12-04.
- [ ] Delete compat after this migration lands; retaining the facade is
  intentional for this PR.
- [ ] Introduce explicit reusable search workspaces after compat deletion.
  Retain the current search module organization. Bundling processor/output or
  exposing result streams is a separate API decision.
- [ ] Overhaul scratch storage, separating allocation reuse from fixed versus
  resizable candidate-queue semantics and preserving paging behavior.
- [ ] Redesign pruning and operation-specific configuration together.
- [ ] Address the existing concurrent read-modify-write prune race.
- [ ] Address pruning saturation potentially reintroducing candidates
  unavailable in the pruning view.
- [ ] Reconcile graph degree limits with representation storage capacity in
  inmem index construction.
- [ ] Add insertion rollback after mapping/data publication and define deletion
  failure behavior after unmapping/retirement, including accessor/guard failures.
- [ ] Validate builtin batch vector/ID lengths before publishing any entries,
  and define batch rollback behavior.
- [ ] Protect concurrent deletion/reinsertion of the same external ID.
- [ ] Relax query/receiver lifetime coupling where appropriate; retain the
  current restriction for this PR.
- [ ] Complete full-representation VisitedAndTopK support.
- [ ] Add proper paged-search postprocessing.
- [ ] Recover insertion allocations lost through workspace `mem::take` paths
  and per-backedge adjacency allocation.
- [ ] Revisit deterministic distance ties, `VectorId` size, and unnecessary
  bounds/lifetime constraints.

## Resolved or intentionally not required

- Further streaming performance optimization is not a landing requirement.
  Reclamation correctness and lifecycle regression coverage remain separate.
- Batch workers are joined and errors aggregated when operation futures are
  polled to completion. Cancellation safety beyond that contract remains
  outside the present guarantee.
- The retired provider-specific benchmark fixtures do not need wholesale
  restoration. Static inmem benchmark execution is covered; the important gap
  above is streaming lifecycle coverage.
- Earlier backedge, TwoHop, TopK filtering, compat minibatching, visited
  reservation, output-count, f16 query-dimension, and unused partition-output
  findings were resolved before this audit.

## Validation snapshot

Formatting, whitespace, license/dependency policy, default/all-feature workspace
strict Clippy, and nine isolated no-default-feature Clippy checks passed.
Default-feature workspace tests: 3,823 passed, 5 skipped.
All-feature workspace tests: 4,102 passed, 5 skipped.
Strict workspace rustdoc failed on nine links; doctests failed on five examples
across three crates. These are snapshot results, not current gate guarantees.
