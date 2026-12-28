# Package Windows only for rehearsals and tags

- **Date:** 2026-12-27
- **Status:** Accepted
- **Supersedes:** The per-push packaging and the single UI job in [the Windows packaging gate](2026-12-26-gate-windows-packaging-on-complete-ui-suites.md). Its gate and completeness checks remain.

## Context and evidence

Five ordinary CI runs on 2026-12-27 took 15.1 to 17.7 minutes. Two consecutive Windows jobs set that time: the UI suites (median 816 seconds) and then the package (median 173 seconds). The slowest other job was Intel macOS (median 416 seconds).

In the 69 completed CI and Release runs from 2026-12-22 to 2026-12-27:

- The package build and portable rollback steps ran 57 times without a failure. Ordinary runs never uploaded the result.
- The Windows UI step failed in 17 runs. In nine of them it was in the only failing job, so the suites stay.
- 20 of 65 CI runs were still running when a newer commit reached `main`. They used about 283 more minutes of run time after that.

## Decision and trade-offs

1. **Build, install and roll back the Windows package only with `stage-release`.** The macOS disk image already works this way. A rehearsal or tag still requires every Windows UI suite to pass first (`needs: windows-integration`).
2. **Run the Windows UI suites in two parallel legs.** One leg runs the HUD and settings modules, the other the isolated applications and the private Win32 checks. Each leg compares its report with its own independent collection. A repository test requires every opt-in module to appear in exactly one leg.
3. **Cancel an unfinished ordinary run when a newer commit arrives on the same ref.** Rehearsals and tags always finish.

From the measured module times (433 and 300 seconds) the longer leg should take 8 to 9 minutes. This is an estimate until the new workflow has run.

**Accepted costs:** A packaging fault surfaces in the rehearsal instead of on the push that caused it. The wheel replacement check still runs on three systems for each push. The second Windows leg repeats about a minute of setup. A commit that was replaced quickly may have no complete CI result, so rerun its workflow before you rehearse or bisect it.

**Alternatives rejected:**

- *Run packaging on each push in parallel with the UI suites:* it removes the wait but keeps a job that has not found a fault, and loses the gate on releases.
- *Trigger packaging by changed paths:* the package contains the client, renderer and Python sources, so most commits match.
- *Drop Python 3.10 or 3.14 on Linux:* neither ever failed alone, but they are the ends of the supported range and do not extend the run.

## Migration and rollback

No configuration, package, permission or publishing step changes. Run a rehearsal before tagging, as the [release guide](../RELEASE.md#rehearse-before-tagging) already requires. To roll back, revert `.github/workflows/ci.yml` together with its checks in `tests/test_release.py` and the release guide.
