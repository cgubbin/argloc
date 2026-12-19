# Investigate anchored hybrid winding counts

## Why

Investigate an initial quadrature count followed by checked phase counts after the argloc0.4 release. Simple poles may make sparse subdivisions easier, but do not bound argument variation or prevent clustered aliasing.

## What changes

Research-only comparison of full child quadrature, parent-consistency phase proposals and quadrature-verified nonempty proposals. Use publishedargloc0.4/quad0.7 as references. Retain generic aliasing controls and add distinct simple poles, clusters, analytic nonvanishing prefactors and boundary cases. No production default/API change.

## Acceptance

Independent analytic child counts; no silently accepted wrong counts in qualification fixtures; explicit boundary/unsupported/fallback states; all quadrature audit and initial-anchor costs included. Compare calls, value/derivative work and runtime across sparse/dense and near-boundary cases. State assumptions separately from empirical evidence; preserve failures, numerical conventions and moments. Review before implementation.
