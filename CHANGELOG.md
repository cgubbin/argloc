# Changelog

## 0.4.0 — unreleased

- Use quad-rs0.7 for contour integration and declare Rust1.87 as the minimum compiler.
- Preserve typed unresolved-refinement, rule and batch failures when converting quadrature errors.
- Keep numerical refinement loss distinct from physical boundary singularities.
- Explicitly satisfy both quadrature and quadtree floating-point contracts without upgrading quadtree.

The public reexported IntegratorConfig now belongs to quad-rs0.7. Existing logarithmic-derivative counting, contour moments and localisation algorithms are unchanged. Phase-only counting remains under investigation.
