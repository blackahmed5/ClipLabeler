# Phase 1.1 — Test Coverage Comparison

Date: 2026-11-30

## Results

| Run | Passed | Skipped | Deselected | Subtests |
|---|---:|---:|---:|---:|
| Gate 0 baseline | 271 | 1 | 4 | 32 |
| Phase 1 clean install, before synthetic fixture fallback | 190 | 82 | 4 | 16 |
| Phase 1.1 final safe suite | 263 | 10 | 4 | 32 |

The first Phase 1 run's 82 skips consisted of 72 video-workspace tests plus
eight real-media/feedback integrations, one real YOLO checkpoint test, and
one Windows symlink test. The 72 workspace tests all passed after the test
setup generated an isolated synthetic MP4. This restored the 16 subtests that
were absent from the sample-less run.

The final nine media/model skips correspond to deliberately excluded source
videos/JPGs and the absent Clip Labeler-owned YOLO checkpoint. The tenth skip
is the Windows symlink privilege limitation, also present in the Gate 0
baseline. Thus the remaining difference from Gate 0 is explained by eight
source-media tests and one checkpoint-inference test; the suite does not show
an unexpected dependency-related coverage loss.

## Final run details

Command used the dedicated interpreter, an isolated `CLIP_LABELER_HOME`, and
`QT_QPA_PLATFORM=offscreen`. Four safety-sensitive tests were explicitly
deselected (training, candidate activation, and broad abandoned-worker
cleanup). Result:

```text
263 passed, 10 skipped, 4 deselected, 32 subtests passed in 160.03s
```

The final count includes a regression test that verifies configured model and
class-map paths resolve beneath the independent Clip Labeler model root.

No model training, candidate activation, production dataset collection/export,
or migration against the original database was run. The two tests that would
train and activate were deselected; remaining integration skips were
short-circuited by missing source fixtures or model files.

## Synthetic fixture coverage

The 72 GUI tests now create a temporary 30-second, 160x90 MP4 through FFmpeg
when the private sample clip is absent. Assertions were not weakened or
rewritten. The fixture used the expected basename, was created outside the
project, and was removed at class teardown.

An earlier exploratory run put that low-resolution fixture at the repository
sample path while also running real-media integration tests. One such
integration test correctly rejected it because its assertions require the
original 1920x1080 metadata. That run is not the final result; the clean
independent suite above is authoritative, and the synthetic fixture is scoped
to `VideoWorkspaceTests`.

All tests used disposable databases and temporary application-data roots.
The final safe-suite command completed with exit code 0.
