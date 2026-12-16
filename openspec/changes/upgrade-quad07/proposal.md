# Upgrade quadrature compatibility

## Why

Consume published quad-rs0.7 after its release qualification. The dependency supplies corrected contour estimates and explicit refinement/periodic failures. The current Rust1.85 declaration cannot describe a graph requiring1.87.

## What changes

Upgrade quad-rs to0.7, declareRust1.87, preserve typed upstream numerical failures and their locations, and qualify existing counting/moment/localisation behaviour. Public reexported quadrature types change version, so prepare argloc0.4 rather than pretending this is patch-compatible. Do not publish before the winding investigation checkpoint and final compatibility review.

## Acceptance

Unchanged upstream baseline passes; no source patches; existing root/pole/boundary/scale/bundle tests pass without weakened assertions. New failure conversions preserve user errors and unresolved refinement without misclassifying them as physical boundary singularities. Stable/MSRV/package checks and public consumer qualification precede release.
