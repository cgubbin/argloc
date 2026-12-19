# Anchored hybrid winding counts — scientific checkpoint

## Recommendation

Proceed towards a bounded, opt-in **verified-nonempty hybrid**, subject to architectural and scientific review. Do not adopt parent-consistency-only or occasional-audit counts. No production algorithm/default was changed and no new publication is required for this study.

The first release gate is complete: argloc 0.4.0 is published from4153b7d2b03039ae174ffc0ed38adbd6f121ef76 using quad-rs 0.7.0. Trusted publication and registry-only root/simple-pole examples pass. Release: https://github.com/cgubbin/argloc/releases/tag/v0.4.0.

## Mathematical contract

For a fixed function on a parent rectangle, assume no zeros in the parent and no poles on the parent or child boundaries. Let the independently anchored pole count beN. Phase proposes nonnegative child counts summing toN. Independently evaluate **every proposed nonempty child** by quadrature. Accept the inferred empty siblings only when those verified counts agree and totalN. Otherwise evaluate unresolved siblings by quadrature, reusing completed audits.

Conditional on correct reference counts and the pole-only assumption, positivity and conservation imply no poles remain in the inferred empty siblings. Simple multiplicity is not required for this inference and does not establish its assumptions. The analogous argument applies to a zero-only domain. Mixed zero/pole net cancellation cannot establish emptiness; the research test explicitly demonstrates this.

This is stronger than preserving the original total. An initial count reused across changing physical parameters would also require re-anchoring or boundary-crossing evidence. This tranche tests a fixed function and spatial subdivision only.

## Natural counterexample: simple poles still alias

For the zero-free meromorphic function

    f(z) = 16 exp(i κ (z-i)) / [(z-(0.21+iδ))(z-(0.27+2iδ))]
    κ = 8π, δ = 0.001,

both poles are simple. In the parent[-1,1]^2, child order is southwest, southeast, northeast, northwest. True counts are[0,0,2,0]. The endpoint/midpoint phase proposer returns[0,1,1,0]. All entries are nonnegative and their sum matches the anchored count2, yet the allocation is wrong.

The verified strategy independently checks the proposed southeast and northeast children, obtains0 and2, detects both disagreements and falls back. It returns the correct allocation. The weaker strategy either returns wrong counts at this stopping depth or fails later when a subsequent quadrature detects inconsistent inherited counts. An audit every fourth consistent proposal does not protect the first unaudited split.

A separately labelled injected-redistribution control verifies the failure-recovery path without claiming an additional physical counterexample. Natural and injected rows are distinguished explicitly.

## Qualification

854 method/provider/fixture runs across 61 fixtures, with 3 sequential timing repeats per row. Fixtures include isolated poles, multiple distinct simple poles, clustered and dense distributions, poles near split lines/corners, rotated simple-pole rings up to 256, nonzero analytic oscillatory prefactors and a boundary collision. Providers test both default value→bundle behaviour and a genuine value-only override.

The verified hybrid returns **no wrong or undefined completed leaf counts** in these fixtures. Full quadrature also returns no wrong completed counts. The weaker consistency and periodic-audit methods each return wrong counts in the natural counterexample and in the injected control. This finite fixture result is not a global correctness certificate.

Five research regression tests pass, covering sparse savings, the natural conserved error, injected recovery/audit reuse, explicit boundary failure and mixed zero/pole cancellation. Strict clippy passes. Baseline/reference dependencies are published argloc 0.4.0 and quad-rs 0.7.0, with no source patches.

## Complete measured costs

The table includes the initial parent anchor, all phase proposals, successful audits and fallback work. It uses one initial phase panel per edge and the value-only override. Work counts are formula evaluations, not FLOP estimates.

| Fixture | Method | Q calls | Value work | Derivative work | Median µs |
|---|---|---:|---:|---:|---:|
| single | Full | 9 | 1806 | 1806 | 108.1 |
| single | VerifiedNonempty | 3 | 802 | 714 | 58.6 |
| two_same_quadrant | Full | 9 | 1764 | 1764 | 110.4 |
| two_same_quadrant | VerifiedNonempty | 3 | 810 | 672 | 70.7 |
| dense_16 | Full | 21 | 4158 | 4158 | 424.1 |
| dense_16 | VerifiedNonempty | 21 | 4574 | 4158 | 509.6 |
| natural_consistent_redistribution | Full | 5 | 2310 | 2310 | 184.5 |
| natural_consistent_redistribution | VerifiedNonempty | 5 | 2378 | 2310 | 202.3 |


These are prescribed one/two-round subdivisions, not the complete production argloc search policy. Current oracle scoring, quadtree stopping windows, contour recovery and later moment localisation are not reproduced end-to-end. Timings are three-repeat medians for cheap scalar formulas on this host; they do not establish electromagnetic-solver speedup. More initial phase panels can remove the small scalar timing benefit. Dense cases require all child quadratures and add overhead.

Default ComplexFunction::value computes bundle() unless overridden. Without that override, phase work also computes derivatives. Savings can still arise from fewer requested points, but the hybrid is not a derivative-free algorithm: it retains quadrature anchors and audits. Moments stay on the existing quadrature path.

## Explicit failures and independent range limitation

An on-boundary pole is rejected; no arbitrary contour shift is performed in the prototype because that could invalidate the tiling proof. Production integration must preserve the existing boundary-retry semantics and reprepare any affected sibling evidence.

The wide-range256-pole ring also fails the independent quadrature path. Both f and f' are finite, but generic complex division overflows: at z≈-0.358120874i, |f|≈5e152 and direct f'/f has an infinite component while the analytic logarithmic derivative is approximately-714.842441i. At another coordinate the direct quotient is NaN. The published checked-log-derivative guard rejects this as a numerical failure. A moderate-range256-simple-pole ring completes correctly; the wide-range case is retained, not removed or relabelled as a physical singularity.

This is a separate reproduced numerical-range limitation, not evidence against the hybrid proof. Preserve the published direct reference and investigate stable quotient evaluation in its own OpenSpec package. No tolerance was relaxed to make the failing case pass. Trace/range diagnostics and raw-reference preliminary results are retained.

## Actual integration gap

Published quadtree_core 0.4 and current upstream325e6a811d55776099f9d2a03709c3d12827b737 expose only per-cell evaluate(bounds,ctx); ctx contains a scaler. Parent data and a joint sibling batch are not available. The split implementation already owns the parent and all four actual child rectangles, including retry geometry, but calls the oracle separately.

A bounded parent/sibling evaluation hook with a default existing per-cell implementation is the likely minimal extension. It must preserve atomic split/retry behaviour, invalidate abandoned sibling evidence, and pass actual rectangles rather than reconstructing ancestry from floating coordinates. Do not build a competing quadtree driver inside argloc. Current upstream also contains an unreleased trellis 0.6 upgrade; reconcile and preserve that work before any implementation.

ArgLoc needs explicit evidence distinguishing measured quadrature counts from conditionally inferred emptiness. Do not silently advertise an inferred zero as an independently integrated count or fabricate a quadrature error. The pole-only assertion must be explicit: SearchTarget::Poles currently permits net cancellation and does not itself guarantee absence of zeros.

## Review decisions and next bounded package

1. Approve verified-nonempty checks and an explicit no-opposite-singularities contract, with default counting unchanged.
2. Agree a minimal quadtree sibling hook and atomic retry/evidence semantics.
3. Qualify against actual argloc search stopping behaviour and public physical characteristic fixtures before production performance/default claims.
4. Keep parameter-continuation reuse separate until boundary-crossing evidence is available.
5. Address the independent log-derivative range limitation separately, preserving current reference evidence.

No production implementation, new solver or extra release is authorised by this research checkpoint alone.

## Reproduction

    cargo test --release --locked --manifest-path openspec/changes/investigate-hybrid-winding/experiments/Cargo.toml
    cargo run --release --locked --manifest-path openspec/changes/investigate-hybrid-winding/experiments/Cargo.toml

Set ARGLOC_STUDY_TRACE_CASE=prefactor_horizontal_pair_25.133_1e-3 to trace the natural proposal. Set ARGLOC_STUDY_DIAGNOSTIC=1 for the independent range diagnostic. Limits are50000 requests per quadrature/phase call, depth42 for phase subdivision and two prescribed spatial rounds (one for the two allocation controls). There is no whole-search budget API in this research harness. Raw JSON, lockfile, tests and source hashes are durable in the programme and source proposal.
