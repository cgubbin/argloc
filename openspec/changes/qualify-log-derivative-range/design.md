# Design

Preserve checked_log_derivative's value, derivative and near-zero guards. Avoid overflowing squared norms/products in the quotient. Investigate maintained num-complex floating division and generic ComplexField scaling before choosing a small implementation. Do not assume either candidate handles every finite/subnormal case without tests.

Independent controls include f(z)=a exp(z) at z=0 with exact quotient1, scaled polynomials with known counts, complex a, tiny/large derivative-to-value ratios and the retained wide-range simple-pole ring. Tiny-amplitude mathematical tests may explicitly configure zero_tol=0; default physical near-zero guards must remain unchanged.

Source evidence: argloc0.4.0 at4153b7d2 uses direct derivative/value and explicitly rejects nonfinite output. num-complex0.4.6 generic division can overflow intermediate products. Reproduced finite-input point has |f| about5e152 and analytic quotient about-714.842441i, while direct division produces an infinite component. Keep prior reference failures visible; do not make a validation fixture pass by hiding or reclassifying them.
