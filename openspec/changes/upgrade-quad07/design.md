# Design

Keep f'/f quadrature and moment definitions unchanged. Preserve a numerical unresolved-refinement location as numerical evidence; do not turn it into a near-zero physical boundary diagnosis. New periodic error variants require exhaustive conversion even though the existing rectangular search path does not select periodic integration. Preserve typed rule/batch/index evidence, with callback errors mapped through the existing integrand-error path. No automatic introduction of periodic rules on rectangles.

The quadtree0.4 and quad0.7 graphs use distinct trellis0.4/0.6 float traits. Add the existing quadtree float bound explicitly to LocatableFloat and its blanket implementation. Both supported f32/f64 types already satisfy both; no broad quadtree/trellis upgrade is necessary. Keep their execution/result types separate.
