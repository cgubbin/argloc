# Qualify logarithmic-derivative range

## Why

The hybrid study reproduces overflow in generic complex f'/f division despite finite f, finite f' and a moderate analytic quotient. Published guards reject nonfinite ratios correctly; another extreme-range point silently loses a representable small quotient. Keep this numerical limitation separate from contour singularities and phase-counting errors.

## What changes

First qualify stable quotient candidates using existing maintained numerical primitives or an internal scaled formulation. Preserve the published direct path as a reference. Do not change zero-tolerance policy, reinterpret numerical failure as a physical singularity or create a new shared numeric library. Implementation follows review of supported ranges and performance evidence.

## Acceptance

Independent analytic f'/f values, f32/f64 and complex phase/scale controls; unchanged near-zero/nonfinite-input failure semantics; no silent zero when a supported result is representable. Compare well-conditioned and extreme-range errors/workloads. Verify argument counts on scaled analytic functions without weakening assertions. Explicitly document any remaining unsupported combinations. No release in this research tranche.
