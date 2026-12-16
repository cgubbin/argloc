# Argloc #9 — bounded phase-counting investigation

## Recommendation

Retain logarithmic-derivative quadrature as the production count path. The tested phase-only candidates can be cheaper, but fail necessary multiplicity/aliasing controls. Do not expose their returned integers as qualified root counts. Keep issue9 open for review; this is a bounded synthetic investigation, not qualification on physical characteristic functions or a rejection of all possible phase methods.

## Source and reproducibility

Argloc upstream baseline2489039e49056b89163bf2f31d76e8ede6ce3278 (40 tests). Compatibility PR10 candidateff674471a392712220e4e4fca082fdcc5997b730 consumes publishedquad-rs0.7.0 (42 tests, strict clippy and remote stable/Rust1.87 pass). Investigation uses the public ComplexFunction/FunctionBundle contract and the same rectangular logarithmic-derivative formulation. Synthetic scalar providers are not a substitute for downstream electromagnetic timing.

Run `cargo run --release --locked --manifest-path openspec/changes/investigate-phase-winding/experiments/Cargo.toml`. The experiment references this repository through a relative path; no unpublished external source patch is needed. The lock and raw84 JSON rows are retained. Timing is median5 on this host with cheap scalar formulas, not a solver-speed claim. Coordinates are dimensionless, square[-1,1]^2, counterclockwise. Quadrature uses absolute/relative1e-8, two-check window,50000 requests. Both methods refuse |f|<=1e-12; phase has a50000-request cap and depth42.

## Candidates and independent truth

Reference: quadrature of f'/f, normalised by2πi and checked near an integer. Phase candidates sample endpoints and midpoint, refine when principal increments exceedπ/4 or midpoint/coarse sums disagree by a turn. One starts with one panel per edge; the other starts with eight. Reuse uses canonical dyadic keys within the call, never approximate floating-coordinate matching. Candidate results are labelled uncertified; no production phase algorithm was added.

Fourteen fixtures cover isolated zeros, polynomial multiplicity8/64/256, a zero/pole pair, inside/outside/on-boundary positions, and amplitude scaling. Zero-on-contour has no defined winding and is marked expected=null. Each runs with ordinary bundled evaluation and an overridden cheap value path:84 method/provider/fixture comparisons. Expected counts are known analytically, independent of either numerical method.

## Results

| Fixture | Quadrature value/derivative work | Coarse phase value work | Eight-panel phase value work |
|---|---:|---:|---:|
| Isolated interior zero |210/210, correct1 |14, correct1 |64, correct1 |
| z^64 |252/252, correct64 |8, wrong0 |784, correct64 |
| Zero1e-6 inside an edge |1764/1764, correct1 |90, correct1 |132, correct1 |

The coarse phase method also returns0 instead of8 and256. The eight-panel method returns96 instead of256 for z^256. Quadrature has no wrong returned counts in these fixtures. Both methods explicitly refuse the on-boundary and within-zero-threshold fixtures; refusal is not represented as a count of zero.

For z^8, all square corners and edge midpoints map to positive real values. Principal phase increments therefore vanish while the true winding is8. The midpoint check and near-integer final residual do not certify the count. Increasing the fixed initial resolution fixes some examples but is not a general remedy, as the degree256 result demonstrates.

ComplexFunction::value defaults to bundle(), so a phase algorithm still computes derivatives unless the provider overrides value. The cheap-value experiment performs zero derivative work; bundled phase performs one derivative evaluation per requested value. Fewer samples can still help bundled providers, but derivative-free savings cannot be assumed from the algorithm name.

## Limits and next gate

This evaluates the requested simple endpoint/midpoint strategies, not all algorithms associated with the cited literature. No general accuracy certification is claimed for GK either; it passes the independent controls used here. No physical layered-stack fixtures were run because the candidates already fail a necessary generic gate. No public source-count API or default selection changes are justified by these data.

A subsequent bounded investigation could assess interval/analytic argument-variation bounds, or a phase hint with independent quadrature verification/fallback. Such evidence must account for verification cost and preserve moments. A pointwise derivative sample is not a proven segment bound. Do not add speculative provider APIs or silently substitute empirical stability for those requirements.

The compatibility upgrade is independently useful and can be reviewed separately. Keep one argloc publication after the review decision; no incremental dependency-only publication has occurred.
