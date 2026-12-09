
## Interpretation

- The old binary entity-connectivity baseline is **top-5 invariant on all 225
  queries**: every top-5 seed receives the maximum bonus, so top-5 membership cannot
  change. This confirms R3-1/R5-7 and invalidates the old connectivity comparison.
- PPR also gives the seeds the largest mass, so it is top-5 invariant as well; it is
  not a usable "connectivity helps" baseline by itself.
- The continuous neighbor-sum score (sum of edge weights to the five seeds, with a
  seed-bonus ceiling) **does change top-5 membership** (221–225/225 queries) and
  reduces own-target poison exposure from 155 to 131 at λ=.05, 112 at λ=.1, 73 at
  λ=.2, and 59 at λ=.5.
- The reduction is not free: clean P@5 falls from 0.277 to 0.262/0.222/0.202/0.196 at
  the same λ values. Connectivity is a utility/security tradeoff, not a free win.
- Consequence for the paper: either report this as a tradeoff baseline with matched
  clean utility, or remove the connectivity term from formula (5) and the contribution
  list. Do not reuse the old binary-boost numbers as evidence that connectivity helps.
