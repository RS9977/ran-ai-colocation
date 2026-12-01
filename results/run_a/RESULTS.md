# SlotGuard results: 20261201-181819-matmul [valid for claims]

## 1. Setup

- device: NVIDIA GeForce RTX 3050 Ti Laptop GPU, 20 SMs; driver 596.08; kernel 6.18.40.1-microsoft-standard-WSL2; torch 2.4.1; git commit e648ed588b52d0bf872e3c8d772c47cc39556441
- RAN stand-in: preset XXS, - kernels per slot; T = 2000 us, D = 6000 us, D' = 2000 us (RELAXED timing)
- reference: one slot of 30 kHz subcarrier spacing is 500 us; T here is 4 times that
- keep-alive ON: a free-running filler kernel (n = 512) runs whenever no slot and no AI chunk is outstanding, so the GPU is never idle; the results describe this platform with that background load
- tenant matmul, rungs [16, 32, 64, 128, 256, 512, 1024, 2048]; blocks of 20.0 s measured (+ 2 s warm-up), 2 repetitions, soak 5.0 min per soak condition; block order randomised per repetition
- C_hat = 994 us, J_hat = 1642 us, bound at beta = 0: 2636 us; smallest W_hat 786 us, largest 9895 us
- disturbance rule: bounds are p99.9 of the calibration samples times (1 + rho), rho = 0.25; samples above the quantile: eps_C = 1.00e-03, eps_J = 9.42e-04 (declared 1.00e-03); stall-flagged samples excluded: 2115
- measurement-based bounds, not proven worst cases
- session status: OK
- excluded invalid baseline blocks: none

## 2. Interference (claim A: PASS, where in-process, cross-process)

| cond | slots | miss D | miss D' | dropped | R p50 | R p99.9 | AI thr |
|---|---|---|---|---|---|---|---|
| alone | 40000 | 0 / 40000 | 33 / 40000 | 0 | 315 | 2085 | - |
| naive | 20000 | 19990 / 20000 | 19997 / 20000 | 16047 | inf | inf | 1.07 |
| naive_xproc | 20000 | 3663 / 20000 | 3740 / 20000 | 3530 | 856 | inf | 0.22 |
| prio | 20000 | 20000 / 20000 | 20000 / 20000 | 5891 | 22669 | inf | 0.97 |

R in us; miss cells are misses / slots; AI throughput is relative to the AI tenant alone. Evaluation deadline D_eval: 6000.0 (naive breaks D).

## 3. Existing knobs (claim B: PASS)

prio (RAN stream at high priority, AI free-running): 20000 / 20000 slots missed D, 20000 / 20000 missed D', 5891 dropped, R p50 22669 us, R p99.9 inf us, AI throughput 0.97.

| rung | chunk p50 | miss D | miss D' | R p50 | R p99.9 | R max | AI thr |
|---|---|---|---|---|---|---|---|
| r16 | 330 | 0 / 20000 | 12 / 20000 | 574 | 1943 | 3508 | 0.16 |
| r32 | 356 | 0 / 20000 | 11 / 20000 | 441 | 1881 | 3950 | 0.29 |
| r64 | 335 | 0 / 20000 | 25 / 20000 | 572 | 2321 | 4774 | 0.61 |
| r128 | 548 | 0 / 20000 | 30 / 20000 | 851 | 2392 | 3210 | 0.75 |
| r256 | 1155 | 284 / 20000 | 4275 / 20000 | 1509 | 11400 | 15001 | 0.67 |
| r512 | 1998 | 0 / 20000 | 14965 / 20000 | 2345 | 5171 | 5976 | 0.84 |
| r1024 | 2856 | 5435 / 20000 | 16198 / 20000 | 3442 | inf | inf | 1.14 |
| r2048 | 6801 | 19683 / 20000 | 19992 / 20000 | 29322 | inf | inf | 0.98 |

largest rung without a miss at D: r512 (throughput 0.84, R max 5976 us)

largest rung without a miss at D': none

A-ii attribution: contention-dominated (slope of R p99.9 on the median chunk duration 2.38, r2 0.50, 6 rungs without drops)

## 4. Gated admission (claim C: FAIL; C-i PASS-relative, C-ii PASS-relative, C-iii FAIL, C-iv degenerate, C-v PASS)

| cond | bound | miss D | miss D' | miss D ns | viol ns | R p50 | R p99.9 | R max | max/bound | AI thr | chunks | overruns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b0 | 2636 | 0 / 20000 | 7 / 20000 | 0 / 20000 | 0 | 318 | 1697 | 2646 | 0.90 | 0.48 | 31217 | 10 (cross 6) |
| b250 | 2886 | 0 / 20000 | 11 / 20000 | 0 / 20000 | 3 | 325 | 1840 | 4461 | 1.55 | 0.56 | 42249 | 23 (cross 17) |
| b500 | 3136 | 0 / 20000 | 17 / 20000 | 0 / 20000 | 5 | 327 | 2003 | 4127 | 1.27 | 0.67 | 40889 | 13 (cross 7) |
| b1000 | 3636 | 0 / 20000 | 3 / 20000 | 0 / 20000 | 0 | 347 | 1387 | 2529 | 0.65 | 0.89 | 27700 | 0 (cross 0) |
| b2000 | 4636 | 79 / 20000 | 475 / 20000 | 46 / 20000 | 69 | 842 | 13772 | 20460 | 4.41 | 0.78 | 21224 | 0 (cross 0) |
| b3364 | 6000 | 190 / 20000 | 5579 / 20000 | 90 / 20000 | 90 | 1377 | 12403 | inf | inf | 0.79 | 14252 | 0 (cross 0) |
| static | 2636 | 0 / 20000 | 32 / 20000 | 0 / 20000 | 6 | 327 | 2323 | 4775 | 1.81 | 0.00 | 0 | 0 (cross 0) |
| alone-soak | 2636 | 12 / 150000 | 352 / 150000 | 12 / 150000 | 104 | 343 | 2646 | 13260 | 5.03 | - | 0 | 0 (cross 0) |
| slotguard-b0-soak | 2636 | 6 / 150000 | 264 / 150000 | 2 / 150000 | 83 | 299 | 2638 | 8559 | 2.81 | 0.42 | 155948 | 466 (cross 201) |

Bound = C_hat + beta + J_hat in us; `ns` = not stall-flagged; violations and max/bound over slots not stall-flagged; overruns = chunks longer than their W_hat (cross = ran past the next release). Soak rows follow the regular rows.

floor: RAN alone missed 12 of 190000 slots at D (12 not stall-flagged), 108 bound violations

reserve before each release at beta = 0: smallest W_hat 786 us = 39% of the period

throughput ceiling 1 - C_ran / T = 0.90

static reservation: gap -656 us, smallest W_hat 786 us, admitted 0 chunks; share of the period it could use at best 0%

C-iv pattern U: degenerate; the static reservation admitted no AI work (slotguard b0 throughput 0.48)

C-iv pattern DDDDU: degenerate; the static reservation admitted no AI work (slotguard b0 throughput 0.44)

C-iii audit: 476 of 187165 chunks above W_hat (limit 1.00e-03), 207 ran past the release, largest excess 4915 us

for comparison, chunk sweep: largest rung without a miss at D: r512 (throughput 0.84, R max 5976 us)

for comparison, chunk sweep: largest rung without a miss at D': none

## 5. Scope

- platform: laptop GPU under WSL2 (NVIDIA GeForce RTX 3050 Ti Laptop GPU), scheduled by the Windows display driver; no MIG, no MPS
- timing scale: reference: one slot of 30 kHz subcarrier spacing is 500 us; T here is 4 times that; the calibration relaxed the timing
- keep-alive background load ON: a filler kernel runs whenever the GPU would idle; the numbers describe the GPU with that load, not the bare GPU
- synthetic slot kernels (preset XXS) and one AI tenant (matmul)
- in-process scheduler; naive_xproc is only an observation (the scheduler does not control another process)
- host stalls: 57875 stall events, 34022 slots stall-flagged (counted as misses when late, excluded from bound checks)
- platform floor: RAN alone missed 12 of 190000 slots at D (12 not stall-flagged), R max 13260 us
- bounds are p99.9 of calibration samples times 1 + rho (rho = 0.25)
- slotguard b0 missed 6 of 170000 slots at D; N slots without a miss would bound the miss probability by 3 / N, nothing more
- valid for claims: full session, settings fixed before the run

## 6. All blocks

| order | cond_id | rep | valid | slots | miss | miss_tight | miss_nostall | bound_viol | drop | R p50 | R p99.9 | R max | ai_norm | fillers | stalls | overruns | overruns_cross |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | alone | 0 | 1 | 10000 | 0 | 6 | 0 | 2 | 0 | 284 | 1791 | 3271 | - | 110406 | 364 | 0 | 0 |
| 2 | naive | 0 | 1 | 10000 | 9996 | 9999 | 7860 | - | 7769 | inf | inf | inf | 1.19 | 0 | 1575 | 0 | 0 |
| 3 | chunk-r2048 | 0 | 1 | 10000 | 9979 | 9997 | 6817 | - | 4305 | 31870 | inf | inf | 0.93 | 0 | 946 | 0 | 0 |
| 4 | slotguard-b0-pDDDDU | 0 | 1 | 10000 | 0 | 1 | 0 | 0 | 0 | 261 | 1614 | 2124 | 0.43 | 34267 | 445 | 86 | 79 |
| 5 | slotguard-b500 | 0 | 1 | 10000 | 0 | 11 | 0 | 3 | 0 | 344 | 2003 | 4127 | 0.60 | 12338 | 814 | 10 | 6 |
| 6 | chunk-r128 | 0 | 1 | 10000 | 0 | 21 | 0 | - | 0 | 957 | 2392 | 3210 | 0.68 | 0 | 814 | 0 | 0 |
| 7 | static_tdm | 0 | 1 | 10000 | 0 | 24 | 0 | 6 | 0 | 334 | 2323 | 4775 | 0.00 | 82800 | 655 | 0 | 0 |
| 8 | slotguard-b3364 | 0 | 1 | 10000 | 190 | 1776 | 90 | 90 | 1 | 1296 | 12403 | inf | 0.76 | 1297 | 4567 | 0 | 0 |
| 9 | slotguard-b2000 | 0 | 1 | 10000 | 79 | 469 | 46 | 69 | 0 | 513 | 13772 | 20460 | 0.81 | 7325 | 1835 | 0 | 0 |
| 10 | slotguard-b1000 | 0 | 1 | 10000 | 0 | 1 | 0 | 0 | 0 | 321 | 1246 | 2125 | 0.93 | 9162 | 450 | 0 | 0 |
| 11 | naive_xproc | 0 | 1 | 10000 | 1650 | 1702 | 1560 | - | 1583 | 856 | inf | inf | 0.16 | 0 | 1002 | 0 | 0 |
| 12 | chunk-r1024 | 0 | 1 | 10000 | 2770 | 8338 | 2073 | - | 127 | 3631 | inf | inf | 1.16 | 0 | 1018 | 0 | 0 |
| 13 | prio | 0 | 1 | 10000 | 10000 | 10000 | 6846 | - | 2674 | 22220 | inf | inf | 1.01 | 0 | 993 | 0 | 0 |
| 14 | chunk-r16 | 0 | 1 | 10000 | 0 | 6 | 0 | - | 0 | 572 | 1943 | 3508 | 0.16 | 0 | 625 | 0 | 0 |
| 15 | chunk-r32 | 0 | 1 | 10000 | 0 | 4 | 0 | - | 0 | 422 | 1790 | 2636 | 0.31 | 0 | 587 | 0 | 0 |
| 16 | chunk-r256 | 0 | 1 | 10000 | 0 | 1407 | 0 | - | 0 | 1511 | 3249 | 5277 | 0.80 | 0 | 876 | 0 | 0 |
| 17 | ai_alone | 0 | 1 | 0 | - | - | - | - | - | - | - | - | 0.95 | 0 | 926 | 0 | 0 |
| 18 | chunk-r512 | 0 | 1 | 10000 | 0 | 7765 | 0 | - | 0 | 2474 | 5171 | 5976 | 0.84 | 0 | 1541 | 0 | 0 |
| 19 | slotguard-b250 | 0 | 1 | 10000 | 0 | 7 | 0 | 3 | 0 | 343 | 1840 | 4461 | 0.48 | 20098 | 868 | 18 | 14 |
| 20 | slotguard-b0 | 0 | 1 | 10000 | 0 | 4 | 0 | 0 | 0 | 336 | 1470 | 2646 | 0.42 | 31584 | 467 | 6 | 2 |
| 21 | chunk-r64 | 0 | 1 | 10000 | 0 | 16 | 0 | - | 0 | 629 | 2321 | 4774 | 0.55 | 0 | 635 | 0 | 0 |
| 22 | static_tdm-pDDDDU | 0 | 1 | 10000 | 0 | 6 | 0 | 1 | 0 | 264 | 1608 | 2961 | 0.00 | 83649 | 385 | 0 | 0 |
| 23 | alone | 0 | 1 | 10000 | 0 | 6 | 0 | 0 | 0 | 320 | 1853 | 4511 | - | 89373 | 335 | 0 | 0 |
| 24 | alone | 1 | 1 | 10000 | 0 | 10 | 0 | 1 | 0 | 311 | 1984 | 2999 | - | 95698 | 691 | 0 | 0 |
| 25 | static_tdm-pDDDDU | 1 | 1 | 10000 | 0 | 4 | 0 | 0 | 0 | 246 | 1830 | 3204 | 0.00 | 102166 | 519 | 0 | 0 |
| 26 | slotguard-b250 | 1 | 1 | 10000 | 0 | 4 | 0 | 0 | 0 | 307 | 1614 | 2701 | 0.63 | 24549 | 471 | 5 | 3 |
| 27 | slotguard-b1000 | 1 | 1 | 10000 | 0 | 2 | 0 | 0 | 0 | 373 | 1387 | 2529 | 0.84 | 8524 | 519 | 0 | 0 |
| 28 | chunk-r2048 | 1 | 1 | 10000 | 9704 | 9995 | 7439 | - | 3303 | 26775 | inf | inf | 1.04 | 0 | 692 | 0 | 0 |
| 29 | static_tdm | 1 | 1 | 10000 | 0 | 8 | 0 | 0 | 0 | 319 | 1898 | 2922 | 0.00 | 88228 | 535 | 0 | 0 |
| 30 | chunk-r128 | 1 | 1 | 10000 | 0 | 9 | 0 | - | 0 | 746 | 1849 | 2452 | 0.81 | 0 | 653 | 0 | 0 |
| 31 | chunk-r64 | 1 | 1 | 10000 | 0 | 9 | 0 | - | 0 | 516 | 1981 | 2728 | 0.66 | 0 | 535 | 0 | 0 |
| 32 | slotguard-b0 | 1 | 1 | 10000 | 0 | 3 | 0 | 0 | 0 | 301 | 1697 | 2375 | 0.54 | 38232 | 580 | 4 | 4 |
| 33 | slotguard-b500 | 1 | 1 | 10000 | 0 | 6 | 0 | 2 | 0 | 311 | 1890 | 3846 | 0.73 | 17862 | 509 | 3 | 1 |
| 34 | naive_xproc | 1 | 1 | 10000 | 2013 | 2038 | 1938 | - | 1947 | 856 | inf | inf | 0.28 | 0 | 1194 | 0 | 0 |
| 35 | chunk-r1024 | 1 | 1 | 10000 | 2665 | 7860 | 2082 | - | 229 | 3253 | inf | inf | 1.11 | 0 | 678 | 0 | 0 |
| 36 | ai_alone | 1 | 1 | 0 | - | - | - | - | - | - | - | - | 1.05 | 0 | 454 | 0 | 0 |
| 37 | slotguard-b3364 | 1 | 1 | 10000 | 0 | 3803 | 0 | 0 | 0 | 1457 | 3011 | 4087 | 0.82 | 597 | 446 | 0 | 0 |
| 38 | slotguard-b0-pDDDDU | 1 | 1 | 10000 | 0 | 6 | 0 | 0 | 0 | 271 | 1794 | 2543 | 0.44 | 31839 | 656 | 54 | 48 |
| 39 | slotguard-b2000 | 1 | 1 | 10000 | 0 | 6 | 0 | 0 | 0 | 1172 | 1876 | 2494 | 0.75 | 1054 | 472 | 0 | 0 |
| 40 | chunk-r512 | 1 | 1 | 10000 | 0 | 7200 | 0 | - | 0 | 2216 | 4377 | 5575 | 0.84 | 0 | 579 | 0 | 0 |
| 41 | chunk-r32 | 1 | 1 | 10000 | 0 | 7 | 0 | - | 0 | 461 | 1881 | 3950 | 0.27 | 0 | 457 | 0 | 0 |
| 42 | prio | 1 | 1 | 10000 | 10000 | 10000 | 8169 | - | 3217 | 23117 | inf | inf | 0.93 | 0 | 482 | 0 | 0 |
| 43 | chunk-r16 | 1 | 1 | 10000 | 0 | 6 | 0 | - | 0 | 575 | 1702 | 2823 | 0.15 | 0 | 377 | 0 | 0 |
| 44 | chunk-r256 | 1 | 1 | 10000 | 284 | 2868 | 140 | - | 0 | 1507 | 11400 | 15001 | 0.53 | 0 | 3207 | 0 | 0 |
| 45 | naive | 1 | 1 | 10000 | 9994 | 9998 | 8005 | - | 8278 | inf | inf | inf | 0.95 | 0 | 5896 | 0 | 0 |
| 46 | alone | 1 | 1 | 10000 | 0 | 11 | 0 | 1 | 0 | 365 | 2085 | 3058 | - | 72210 | 672 | 0 | 0 |
| 47 | alone-soak | 0 | 1 | 150000 | 12 | 352 | 12 | 104 | 0 | 343 | 2646 | 13260 | - | 1105622 | 9230 | 0 | 0 |
| 48 | slotguard-b0-soak | 0 | 1 | 150000 | 6 | 264 | 2 | 83 | 0 | 299 | 2638 | 8559 | 0.42 | 531492 | 4648 | 466 | 201 |

## 7. Chunk audit detail

Reported only: no claim and no check uses this section. Durations are issue to completion detection, in us; chunks with a host-stall flag are counted apart.

### 7a. Per rung

slotguard-b0-pDDDDU: 2 block(s), 26180 chunks, 140 above W_hat (0.53%), 127 past the next release

| rung | W_hat | chunks | dur p50 | dur p99 | dur p99.9 | dur max | launch p50 | overruns | rate | cross | excess p50 | excess max | launch p50 (overruns) | planned cross | past budget | stall-flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r32 | 786 | 1416 | 378 | 1686 | 3908 | 4589 | 58.9 | 16 | 1.1% | 16 | 2314 | 3803 | 51.6 | 0 | 0 | 11 |
| r64 | 843 | 2291 | 332 | 2013 | 2182 | 2477 | 66.0 | 31 | 1.4% | 31 | 1249 | 1634 | 57.7 | 0 | 0 | 20 |
| r128 | 977 | 1381 | 478 | 4289 | 4722 | 4920 | 62.9 | 69 | 5.0% | 68 | 2067 | 3943 | 53.6 | 0 | 0 | 43 |
| r256 | 1396 | 21092 | 1026 | 1206 | 1418 | 4257 | 67.5 | 24 | 0.11% | 12 | 248 | 2861 | 65.8 | 0 | 0 | 587 |

slotguard-b500: 2 block(s), 40889 chunks, 13 above W_hat (0.062%), 7 past the next release

| rung | W_hat | chunks | dur p50 | dur p99 | dur p99.9 | dur max | launch p50 | overruns | rate | cross | excess p50 | excess max | launch p50 (overruns) | planned cross | past budget | stall-flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r128 | - | 12506 | - | - | - | - | - | 0 | - | 0 | - | - | - | 12506 | 35 | 215 |
| r256 | 1396 | 28383 | 825 | 1188 | 1312 | 2710 | 63.7 | 13 | 0.062% | 7 | 166 | 1314 | 631 | 7439 | 5 | 742 |

slotguard-b3364: 2 block(s), 14252 chunks, 0 above W_hat (-), 0 past the next release

| rung | W_hat | chunks | dur p50 | dur p99 | dur p99.9 | dur max | launch p50 | overruns | rate | cross | excess p50 | excess max | launch p50 (overruns) | planned cross | past budget | stall-flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r512 | - | 8031 | - | - | - | - | - | 0 | - | 0 | - | - | - | 8031 | 77 | 1855 |
| r1024 | - | 6221 | - | - | - | - | - | 0 | - | 0 | - | - | - | 6221 | 25 | 1053 |

slotguard-b2000: 2 block(s), 21224 chunks, 0 above W_hat (-), 0 past the next release

| rung | W_hat | chunks | dur p50 | dur p99 | dur p99.9 | dur max | launch p50 | overruns | rate | cross | excess p50 | excess max | launch p50 (overruns) | planned cross | past budget | stall-flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r256 | - | 2644 | - | - | - | - | - | 0 | - | 0 | - | - | - | 2644 | 7 | 65 |
| r512 | - | 18580 | - | - | - | - | - | 0 | - | 0 | - | - | - | 18580 | 52 | 1345 |

slotguard-b1000: 2 block(s), 27700 chunks, 0 above W_hat (0%), 0 past the next release

| rung | W_hat | chunks | dur p50 | dur p99 | dur p99.9 | dur max | launch p50 | overruns | rate | cross | excess p50 | excess max | launch p50 (overruns) | planned cross | past budget | stall-flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r128 | - | 2010 | - | - | - | - | - | 0 | - | 0 | - | - | - | 2010 | 2 | 8 |
| r256 | 1396 | 6817 | 910 | 1236 | 1299 | 1371 | 72.0 | 0 | 0% | 0 | - | - | - | 5300 | 3 | 165 |
| r512 | - | 18873 | - | - | - | - | - | 0 | - | 0 | - | - | - | 18873 | 4 | 580 |

slotguard-b250: 2 block(s), 42249 chunks, 23 above W_hat (0.091%), 17 past the next release

| rung | W_hat | chunks | dur p50 | dur p99 | dur p99.9 | dur max | launch p50 | overruns | rate | cross | excess p50 | excess max | launch p50 (overruns) | planned cross | past budget | stall-flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r32 | - | 2705 | - | - | - | - | - | 0 | - | 0 | - | - | - | 2705 | 6 | 64 |
| r64 | - | 8693 | - | - | - | - | - | 0 | - | 0 | - | - | - | 8693 | 11 | 178 |
| r128 | 977 | 9261 | 418 | 699 | 1909 | 2621 | 58.1 | 14 | 0.34% | 14 | 896 | 1644 | 59.4 | 5089 | 28 | 110 |
| r256 | 1396 | 21590 | 992 | 1179 | 1309 | 2485 | 60.9 | 9 | 0.043% | 3 | 189 | 1088 | 680 | 544 | 5 | 508 |

slotguard-b0: 2 block(s), 31217 chunks, 10 above W_hat (0.032%), 6 past the next release

| rung | W_hat | chunks | dur p50 | dur p99 | dur p99.9 | dur max | launch p50 | overruns | rate | cross | excess p50 | excess max | launch p50 (overruns) | planned cross | past budget | stall-flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r32 | 786 | 1220 | 361 | 578 | 718 | 1084 | 60.0 | 1 | 0.082% | 1 | 298 | 298 | 637 | 0 | 0 | 22 |
| r64 | 843 | 3983 | 313 | 483 | 719 | 2005 | 62.9 | 1 | 0.025% | 1 | 1162 | 1162 | 1364 | 0 | 0 | 34 |
| r128 | 977 | 5173 | 416 | 725 | 865 | 2087 | 62.2 | 3 | 0.058% | 2 | 250 | 1110 | 852 | 0 | 0 | 72 |
| r256 | 1396 | 20841 | 912 | 1169 | 1281 | 2684 | 61.8 | 5 | 0.024% | 2 | 210 | 1287 | 69.8 | 0 | 0 | 349 |

slotguard-b0-soak: 1 block(s), 155948 chunks, 466 above W_hat (0.30%), 201 past the next release

| rung | W_hat | chunks | dur p50 | dur p99 | dur p99.9 | dur max | launch p50 | overruns | rate | cross | excess p50 | excess max | launch p50 (overruns) | planned cross | past budget | stall-flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r32 | 786 | 639 | 332 | 1458 | 4175 | 4175 | 30.9 | 16 | 2.5% | 12 | 635 | 3389 | 536 | 0 | 0 | 14 |
| r64 | 843 | 987 | 310 | 1524 | 5758 | 5758 | 43.1 | 34 | 3.4% | 13 | 64.8 | 4915 | 696 | 0 | 0 | 33 |
| r128 | 977 | 8506 | 433 | 1089 | 1899 | 2946 | 31.0 | 173 | 2.0% | 51 | 102 | 1970 | 574 | 0 | 0 | 316 |
| r256 | 1396 | 145816 | 1002 | 1196 | 1581 | 2736 | 40.6 | 243 | 0.17% | 125 | 292 | 1339 | 46.3 | 0 | 0 | 1880 |

rate = overruns / chunks not planned to cross; past budget = chunks planned to cross a release that ended after r_next + beta (check C-iii does not judge them); W_hat is the median of the chunks' limits.

### 7b. Soak blocks in 10 s bins

alone-soak: 10 s bins

| t s | slots | miss D | miss D' | stall slots | R p50 | GPU span p50 | chunks | overruns | cross | chunk p50 | fillers |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 5000 | 0 | 5 | 76 | 322 | 223 | - | - | - | - | 50704 |
| 10 | 5000 | 0 | 9 | 79 | 339 | 244 | - | - | - | - | 37842 |
| 20 | 5000 | 5 | 106 | 277 | 438 | 288 | - | - | - | - | 27850 |
| 30 | 5000 | 7 | 58 | 189 | 401 | 266 | - | - | - | - | 31211 |
| 40 | 5000 | 0 | 11 | 87 | 334 | 236 | - | - | - | - | 38856 |
| 50 | 5000 | 0 | 0 | 78 | 344 | 256 | - | - | - | - | 37118 |
| 60 | 5000 | 0 | 6 | 97 | 328 | 241 | - | - | - | - | 38953 |
| 70 | 5000 | 0 | 40 | 209 | 377 | 253 | - | - | - | - | 32987 |
| 80 | 5000 | 0 | 35 | 188 | 380 | 269 | - | - | - | - | 31800 |
| 90 | 5000 | 0 | 5 | 73 | 352 | 258 | - | - | - | - | 35449 |
| 100 | 5000 | 0 | 3 | 83 | 344 | 258 | - | - | - | - | 36565 |
| 110 | 5000 | 0 | 6 | 129 | 358 | 258 | - | - | - | - | 34848 |
| 120 | 5000 | 0 | 1 | 82 | 343 | 257 | - | - | - | - | 36405 |
| 130 | 5000 | 0 | 7 | 83 | 346 | 258 | - | - | - | - | 36384 |
| 140 | 5000 | 0 | 17 | 77 | 341 | 244 | - | - | - | - | 36859 |
| 150 | 5000 | 0 | 1 | 61 | 338 | 247 | - | - | - | - | 37462 |
| 160 | 5000 | 0 | 3 | 53 | 338 | 257 | - | - | - | - | 36903 |
| 170 | 5000 | 0 | 5 | 57 | 324 | 247 | - | - | - | - | 39495 |
| 180 | 5000 | 0 | 6 | 68 | 326 | 246 | - | - | - | - | 39512 |
| 190 | 5000 | 0 | 6 | 61 | 344 | 265 | - | - | - | - | 35810 |
| 200 | 5000 | 0 | 3 | 69 | 357 | 279 | - | - | - | - | 34126 |
| 210 | 5000 | 0 | 0 | 70 | 348 | 260 | - | - | - | - | 35807 |
| 220 | 5000 | 0 | 3 | 60 | 323 | 250 | - | - | - | - | 39611 |
| 230 | 5000 | 0 | 2 | 38 | 324 | 248 | - | - | - | - | 39322 |
| 240 | 5000 | 0 | 3 | 44 | 327 | 249 | - | - | - | - | 39064 |
| 250 | 5000 | 0 | 1 | 85 | 336 | 249 | - | - | - | - | 37940 |
| 260 | 5000 | 0 | 1 | 46 | 329 | 249 | - | - | - | - | 38827 |
| 270 | 5000 | 0 | 1 | 64 | 331 | 249 | - | - | - | - | 38587 |
| 280 | 5000 | 0 | 0 | 61 | 349 | 271 | - | - | - | - | 35207 |
| 290 | 5000 | 0 | 8 | 91 | 361 | 260 | - | - | - | - | 34118 |

slotguard-b0-soak: 10 s bins; chunk p50 is of rung r256

| t s | slots | miss D | miss D' | stall slots | R p50 | GPU span p50 | chunks | overruns | cross | chunk p50 | fillers |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 5000 | 1 | 3 | 8 | 225 | 195 | 11783 | 4 | 2 | 652 | 30742 |
| 10 | 5000 | 0 | 0 | 3 | 271 | 237 | 4997 | 8 | 5 | 988 | 19769 |
| 20 | 5000 | 0 | 0 | 5 | 273 | 239 | 4997 | 5 | 3 | 987 | 19943 |
| 30 | 5000 | 0 | 0 | 4 | 264 | 230 | 4998 | 12 | 11 | 987 | 19668 |
| 40 | 5000 | 0 | 4 | 26 | 291 | 252 | 4994 | 6 | 2 | 1000 | 17993 |
| 50 | 5000 | 0 | 1 | 31 | 290 | 251 | 4999 | 6 | 1 | 1000 | 18126 |
| 60 | 5000 | 0 | 1 | 42 | 299 | 257 | 4998 | 9 | 5 | 1006 | 17523 |
| 70 | 5000 | 0 | 0 | 47 | 299 | 260 | 4988 | 3 | 2 | 1001 | 18040 |
| 80 | 5000 | 0 | 3 | 44 | 296 | 256 | 4994 | 13 | 8 | 1002 | 17623 |
| 90 | 5000 | 0 | 1 | 34 | 298 | 258 | 4993 | 11 | 5 | 1003 | 17428 |
| 100 | 5000 | 0 | 0 | 33 | 292 | 255 | 5001 | 5 | 3 | 1000 | 18001 |
| 110 | 5000 | 0 | 0 | 37 | 302 | 259 | 5001 | 10 | 7 | 1006 | 17484 |
| 120 | 5000 | 0 | 1 | 41 | 298 | 260 | 5000 | 8 | 4 | 1004 | 17623 |
| 130 | 5000 | 0 | 10 | 78 | 331 | 278 | 4946 | 23 | 7 | 1018 | 15160 |
| 140 | 5000 | 5 | 217 | 415 | 591 | 376 | 4307 | 212 | 72 | 1125 | 7484 |
| 150 | 5000 | 0 | 1 | 29 | 321 | 269 | 4991 | 11 | 6 | 1019 | 15776 |
| 160 | 5000 | 0 | 0 | 31 | 297 | 257 | 4998 | 13 | 4 | 1002 | 17630 |
| 170 | 5000 | 0 | 5 | 35 | 299 | 260 | 5000 | 8 | 5 | 1003 | 17586 |
| 180 | 5000 | 0 | 3 | 50 | 305 | 263 | 4996 | 13 | 4 | 1005 | 17161 |
| 190 | 5000 | 0 | 0 | 34 | 306 | 264 | 5000 | 10 | 7 | 1006 | 16996 |
| 200 | 5000 | 0 | 0 | 22 | 297 | 259 | 4998 | 6 | 4 | 1001 | 17922 |
| 210 | 5000 | 0 | 0 | 28 | 297 | 258 | 5009 | 9 | 4 | 1003 | 17440 |
| 220 | 5000 | 0 | 2 | 40 | 303 | 263 | 4995 | 8 | 3 | 1005 | 17019 |
| 230 | 5000 | 0 | 1 | 34 | 297 | 259 | 4996 | 10 | 5 | 1001 | 17612 |
| 240 | 5000 | 0 | 1 | 33 | 300 | 262 | 4995 | 7 | 6 | 1004 | 17420 |
| 250 | 5000 | 0 | 2 | 36 | 296 | 257 | 4997 | 9 | 4 | 1002 | 17533 |
| 260 | 5000 | 0 | 0 | 31 | 300 | 258 | 4999 | 9 | 3 | 1005 | 17435 |
| 270 | 5000 | 0 | 2 | 37 | 300 | 261 | 4994 | 9 | 5 | 1003 | 17260 |
| 280 | 5000 | 0 | 1 | 30 | 305 | 263 | 4995 | 5 | 3 | 1004 | 17440 |
| 290 | 5000 | 0 | 5 | 51 | 309 | 265 | 4989 | 4 | 1 | 1010 | 16655 |

overruns in the 3 bin(s) with the most overruns (10 % of the bins, at least 1): 248 of 466

Bins start at the end of the warm-up; chunks issued during the warm-up count in the first bin, so that each column adds up to the block's total.

### 7c. Clock per block

clock and temperature are read with the GPU idle, before and after the block

| order | cond_id | rep | SM clock start | SM clock end | temp start | temp end | GPU span p50 | first s | last s | chunk p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | alone | 0 | 1035 | 210 | 65 | - | 208 | 210 | 218 | - |
| 2 | naive | 0 | 210 | 1282 | 64 | 74 | - | - | - | 10640 |
| 3 | chunk-r2048 | 0 | 210 | 1200 | 70 | 73 | 5442 | 5442 | - | 7387 |
| 4 | slotguard-b0-pDDDDU | 0 | 210 | 210 | 70 | - | 189 | 168 | 198 | 1019 |
| 5 | slotguard-b500 | 0 | 210 | 1507 | 68 | 73 | 250 | 238 | 290 | 808 |
| 6 | chunk-r128 | 0 | 262 | 735 | 70 | 76 | 866 | 872 | 848 | 608 |
| 7 | static_tdm | 0 | 210 | 210 | 71 | - | 254 | 238 | 254 | - |
| 8 | slotguard-b3364 | 0 | 210 | 210 | 66 | - | 881 | 815 | 988 | 1989 |
| 9 | slotguard-b2000 | 0 | 210 | 210 | 64 | - | 297 | 401 | 908 | 1439 |
| 10 | slotguard-b1000 | 0 | 210 | 210 | 63 | - | 228 | 223 | 231 | 1313 |
| 11 | naive_xproc | 0 | 210 | 210 | 64 | 64 | 393 | 152 | 193 | - |
| 12 | chunk-r1024 | 0 | 210 | 210 | 64 | - | 2149 | 2080 | 2608 | 2814 |
| 13 | prio | 0 | 210 | 1650 | 67 | 74 | - | - | - | 13189 |
| 14 | chunk-r16 | 0 | 210 | 1155 | 71 | 75 | 494 | 484 | 489 | 323 |
| 15 | chunk-r32 | 0 | 210 | 210 | 71 | - | 342 | 311 | 305 | 333 |
| 16 | chunk-r256 | 0 | 210 | 735 | 68 | 76 | 1421 | 1000 | 1503 | 1062 |
| 17 | ai_alone | 0 | 210 | 735 | 71 | 77 | - | - | - | 14392 |
| 18 | chunk-r512 | 0 | 240 | 735 | 72 | 78 | 1932 | 1664 | 1886 | 1990 |
| 19 | slotguard-b250 | 0 | 210 | 735 | 73 | 76 | 285 | 280 | 296 | 1011 |
| 20 | slotguard-b0 | 0 | 210 | 735 | 71 | 76 | 262 | 276 | 263 | 1026 |
| 21 | chunk-r64 | 0 | 210 | 735 | 71 | 76 | 544 | 545 | 545 | 372 |
| 22 | static_tdm-pDDDDU | 0 | 210 | 1162 | 72 | 74 | 201 | 197 | 202 | - |
| 23 | alone | 0 | 210 | 210 | 70 | - | 246 | 222 | 283 | - |
| 24 | alone | 1 | 210 | 210 | 67 | - | 225 | 222 | 225 | - |
| 25 | static_tdm-pDDDDU | 1 | 210 | 210 | 65 | - | 158 | 167 | 154 | - |
| 26 | slotguard-b250 | 1 | 210 | 210 | 65 | - | 224 | 207 | 256 | 541 |
| 27 | slotguard-b1000 | 1 | 210 | 210 | 65 | - | 246 | 221 | 342 | 1323 |
| 28 | chunk-r2048 | 1 | 210 | 1747 | 66 | 73 | 4479 | 4479 | 4982 | 6215 |
| 29 | static_tdm | 1 | 210 | 210 | 71 | - | 230 | 220 | 233 | - |
| 30 | chunk-r128 | 1 | 210 | 210 | 65 | - | 623 | 551 | 780 | 489 |
| 31 | chunk-r64 | 1 | 210 | 210 | 66 | - | 407 | 348 | 500 | 299 |
| 32 | slotguard-b0 | 1 | 210 | 210 | 65 | - | 222 | 205 | 237 | 617 |
| 33 | slotguard-b500 | 1 | 210 | 210 | 65 | - | 223 | 213 | 258 | 724 |
| 34 | naive_xproc | 1 | 210 | 210 | 64 | 65 | 242 | 150 | 771 | - |
| 35 | chunk-r1024 | 1 | 210 | 210 | 64 | - | 2111 | 2077 | 2359 | 2898 |
| 36 | ai_alone | 1 | 210 | 1747 | 67 | 75 | - | - | - | 11861 |
| 37 | slotguard-b3364 | 1 | 270 | 1395 | 69 | 73 | 1980 | 1949 | 2034 | 3732 |
| 38 | slotguard-b0-pDDDDU | 1 | 210 | 1350 | 71 | 74 | 185 | 169 | 201 | 993 |
| 39 | slotguard-b2000 | 1 | 210 | 735 | 70 | 76 | 1048 | 1006 | 1097 | 2097 |
| 40 | chunk-r512 | 1 | 210 | 735 | 72 | 77 | 1753 | 1712 | 1605 | 2006 |
| 41 | chunk-r32 | 1 | 210 | 1627 | 72 | 73 | 360 | 385 | 352 | 378 |
| 42 | prio | 1 | 210 | 735 | 70 | 77 | - | - | - | 14659 |
| 43 | chunk-r16 | 1 | 217 | 735 | 73 | 77 | 476 | 477 | 482 | 337 |
| 44 | chunk-r256 | 1 | 210 | 210 | 73 | 73 | 912 | 1151 | 709 | 1247 |
| 45 | naive | 1 | 210 | 735 | 70 | 77 | - | - | - | 14417 |
| 46 | alone | 1 | 210 | 210 | 73 | - | 275 | 297 | 264 | - |
| 47 | alone-soak | 0 | 210 | 967 | 68 | - | 252 | 215 | 238 | - |
| 48 | slotguard-b0-soak | 0 | 210 | 735 | 61 | 79 | 258 | 188 | 275 | 1000 |
