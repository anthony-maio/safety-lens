# Changelog

## 0.1.1 - 2026-10-20

This release hardens activation scans, bounds demo requests, and adds automated
checks before package publication.

- Reject zero-norm and nonfinite vectors and scores. Scalar scans now reject
  batches instead of silently using the first item.
- Respect attention masks, restore model training states, resolve the current
  input device, and serialize operations that share a model.
- Cache contrastive directions and reuse a single prompt forward pass across
  requested directions and layers.
- Escape prompt and generated HTML, limit prompt and queue sizes, stop generation
  at EOS, and use the generation cache in the demo.
- Validate wrapper layers and generation limits, copy custom vectors, update
  dependency requirements, and add CI, packaging and release-version checks.

Existing callers that supplied invalid inputs may now receive explicit errors.
The library requires torch >=2.14.1 and Transformers >=5.20.2; see
`requirements.txt` for the tested demo dependencies.

Safety-Lens remains experimental research software. Its scores do not detect
intent, measure truth, or establish model safety.
