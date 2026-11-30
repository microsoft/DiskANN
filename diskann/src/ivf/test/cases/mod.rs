/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

mod grid_insert;
mod helpers;
mod insert;
mod reassign;
mod split;

/// Set to `true` and regenerate grid baselines to include centroids and ordered members.
/// This only controls serialization; builds are always compared in full across modes.
const DUMP_IVF_STATE: bool = false;
