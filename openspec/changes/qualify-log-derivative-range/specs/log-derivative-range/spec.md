## ADDED Requirements

### Requirement: Preserve representable logarithmic derivatives over the declared range
The implementation SHALL distinguish numerical quotient failure from physical singularity and retain existing input guards.

#### Scenario: Finite inputs with overflowing intermediate division
- GIVEN finite function and derivative values with an independently known finite quotient
- WHEN supported quotient evaluation is qualified
- THEN the result agrees with the reference or fails explicitly outside the declared range, without silently reporting a physical singularity or fabricated zero.
