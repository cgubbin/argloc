## ADDED Requirements

### Requirement: Preserve quadrature compatibility and numerical failures
The implementation SHALL consume the published quadrature dependency without source patches and retain explicit numerical failure semantics.

#### Scenario: Upstream unresolved refinement
- GIVEN an upstream numerical refinement failure with a location
- WHEN argloc converts or diagnoses it
- THEN the numerical evidence remains explicit and is not silently recast as a physical singularity.
