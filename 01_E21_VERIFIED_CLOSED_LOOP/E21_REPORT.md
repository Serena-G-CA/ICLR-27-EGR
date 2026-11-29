# E21 — Verified closed-loop adaptive-search experiment

This block is a **new implementation**, not a claim that the missing historical simulator was recovered. It instantiates the protocol stated in the supplied manuscript and makes previously implicit choices explicit: initial incumbent `(0,0)` and common-uniform paired Bernoulli evaluation on each evidence unit. The latter reproduces the manuscript’s paired-gain semantics and is separately stress-tested against independent pairing.

## Verified headline (M=16, 5,000 trajectories)

| Method | FDR | P(any false) | Power | Final audit utility | Evidence/candidate |
|---|---:|---:|---:|---:|---:|
| Dev-only mean (matched max budget) | 0.624 | 1.000 | 0.907 | 0.493 | 240.0 |
| Dev-only e-LOND | 0.621 | 0.971 | 0.461 | 0.489 | 221.6 |
| Two-env mean (uncorrected) | 0.034 | 0.086 | 0.867 | 0.705 | 240.0 |
| Fixed IUT + e-LOND | 0.000 | 0.000 | 0.188 | 0.641 | 240.0 |
| Stagewise EGR + e-LOND | 0.000 | 0.000 | 0.196 | 0.642 | 145.5 |
| EGR-ALLOC + e-LOND | 0.000 | 0.000 | 0.251 | 0.657 | 153.7 |

## Main conclusions
1. Development-only selection again optimizes the wrong target: its persistent-target FDR remains very high even when an online controller is used on development evidence.
2. The uncorrected two-environment mean is strong in this short benign stream but has no across-candidate guarantee; the separate long-stream experiment remains necessary.
3. Fixed IUT, stagewise EGR, and EGR-ALLOC keep empirical persistent FDR near zero in the verified run. Stagewise/ALLOC use substantially less evidence than fixed IUT.
4. EGR-ALLOC recovers power relative to stagewise EGR by recycling unused development budget toward audit.
5. The new values are close to, but intentionally not forced to equal, the historical manuscript numbers. The side-by-side CSV records both.

## Scope
Formal error control still comes from the paper assumptions. Finite Monte Carlo zeros are descriptive. The verified simulator is fully released here, so this block can replace the prior reported-only closed-loop headline in a revised manuscript.