# What it would take to resolve the open readings (2026-12-22)

Planning numbers, not measurements, from the runs logged in [RESEARCH_PROGRESS.md](RESEARCH_PROGRESS.md). No GPU was used to make
this page. It exists so that the next amendment can start from stated sizes and costs instead of guesses.

## Why most readings are "no difference shown"

A paired reading on N tasks with one attempt each resolves a difference only if it is larger than about
`2.8 x sqrt(p / N)`, where `p` is the share of tasks on which the two arms differ (the discordant share) and 2.8 is
1.96 + 0.84 (two-sided 95%, 80% power). The discordant shares observed so far:

| Comparison | Discordant tasks | Share p |
|---|---|---|
| Pi stratum A, joint against merge | 23 of 141 | 0.16 |
| Pi stratum B, joint against merge | 7 of 63 | 0.11 |
| OpenCode, joint against merge | 3 of 48 | 0.06 |
| OpenCode, `q4-oc1` against base (repeat) | 9 of 48 | 0.19 |

## Tasks needed per comparison (one attempt, 80% power, estimate)

`N = 7.84 x p / d^2`, rounded; `d` is the difference to detect.

| Comparison | d = 10 pp | d = 8 pp | d = 5 pp |
|---|---|---|---|
| Pi, joint against merge (p 0.11 to 0.16) | 87 to 128 | 136 to 200 | 349 to 512 |
| OpenCode, joint against merge (p 0.06) | 49 | 77 | 196 |
| OpenCode, `q4-oc1` against base (p 0.19) | 147 | 230 | 589 |

Only 141 Pi tasks (stratum A) and 63 (stratum B) are frozen, and only 48 OpenCode tasks. Resolving 8 pp on Pi needs about 200
tasks, more than A and B together; more attempts per task help only a little, because the sampling unit is the task. A second
or third Pi repository family, and more OpenCode tasks with built images, would be new frozen strata and need a new amendment.

## Cost per trial from earlier runs (estimate)

| Run | GPU-hours per trial |
|---|---|
| OpenCode, 96 trials in 3.3 GPU-hours (Amendment 22) | about 0.034 |
| Pi stratum B, 252 trials in 2.6 GPU-hours | about 0.010 |
| Pi stratum A, shared engines (Amendment 23) | about 0.02 |

Examples (evaluation only, two arms, one attempt, no training): 150 OpenCode tasks is 300 trials, about 10 GPU-hours; 200 Pi
tasks is 400 trials, about 4 to 8 GPU-hours. Image building is CPU time and not counted.

## What is not estimated here

Collecting and training on a larger OpenCode set. For the current set (157 rows on 59 tasks) the two trainings alone took about
17 GPU-hours, with the collection and the two pilots on top (Amendment 23 (g)); a set several times larger costs several times that. The remaining budget (cap 200; about 198 used
counting working time, about 218 counting engine uptime) covers none of these without a new amendment, and the question of
whether idle engine time counts against the cap is the owner's.

## Order that gives the most for the least

1. Settle the budget counting rule, and raise the cap by what the next amendment states.
2. Freeze a larger OpenCode evaluation set (150 tasks) and run `q4-joint1`, `q4-merge1` and base at the same time (about 450
   trials, about 15 GPU-hours): it resolves about 10 pp for joint against merge and shows whether the OpenCode instability is
   sampling noise.
3. Only then decide whether more OpenCode training data is worth its cost.
