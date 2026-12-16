# Investigate phase-only winding counts

## Why

Issue9 requests measuring derivative-free phase tracking before adopting it. Endpoint phase increments can alias whole turns; sampling thresholds alone cannot certify the integer.

## What changes

Compare a source-grounded research phase counter with existing logarithmic-derivative counting on analytic zeros/poles, near-boundary roots, high multiplicity/oscillation and scale controls. Record function and derivative work separately. Inspect actual provider value/bundle paths. Preserve quadrature moments and default counting until robustness/cost justify adoption.

## Acceptance

Independent known counts; evaluation counts and failures versus boundary distance; phase-alias negative controls; explicit no-false-certification policy; reproducible runtime data. Do not infer derivative savings when value() still calls bundle(). Production API changes need a subsequent evidence-backed specification amendment.
