# Gate 0.3 - Training Export Callback

## Status

**Resolved and covered by isolated GUI tests.**

## Failure mechanism

The callback previously assumed every worker result included `result["path"]`. Two successful-path test doubles returned only `example_count`, causing a `KeyError` before status reporting and Developer-page disposal. A malformed worker response therefore could leave controls and deferred page lifecycle state unfinished.

## Implementation

`clip_labeler/app.py`, `_training_export_completed`, now checks the worker result before reporting success:

- The result must be an object.
- `path` must be a non-empty string.
- `example_count` must be a non-negative integer and not a boolean.
- Optional `task` must be a non-empty string when present.
- `warning` must be boolean.

Malformed results are surfaced as an explicit export failure; they are not converted into success-shaped defaults. A `finally` block clears the worker reference, re-enables export buttons, and schedules Developer-page disposal regardless of result validity. Valid exports retain the existing success UI and diagnostics.

## Regression coverage

The successful worker fakes now return the documented result shape. Tests cover malformed results, worker exceptions, long-running exports, and deferred Developer-page disposal. The worker-result checks do not start training.

## Risk

**Risk: Medium.** An invalid worker contract now fails visibly and completes cleanup rather than leaving stale UI state or raising an uncaught `KeyError`.
