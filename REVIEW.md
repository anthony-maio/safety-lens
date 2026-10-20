# Review and hardening

Reviewed on 2026-10-20 against commit
`f3b7e60cc917dc2978acc7a6450b2a0602324843`.

The project now has stricter numerical contracts, bounded demo requests, offline
regression tests, dependency updates, and release checks. It remains experimental:
software correctness does not validate the behavioral interpretation of the scores.

## Findings addressed

| Priority | Original behavior | Change and evidence |
| --- | --- | --- |
| High | Identical stimulus groups divided by a zero norm and returned NaNs. The metric treated a NaN comparison as unflagged. | Reproduced both on the original source. Extraction rejects zero/nonfinite directions; projections and metrics reject nonfinite values. Regression tests cover each boundary. |
| High | User prompts entered generated HTML without escaping; generated tokens escaped only angle brackets. | Escape prompt and model text, including entities and quotes. Unit tests cover markup and entity inputs; the browser rendered a test payload as text without executing its handler. |
| Medium | `scan` accepted a batch but returned only the first item's score. It did not accept an attention mask. | Reproduced the silent scalar result for a two-item batch. The scalar API now rejects batches, forwards masks, and selects the last visible token. |
| Medium | Scans inherited dropout from training mode and cached a device that could become stale after model movement. Mixed precision could also cause a dot-product dtype error. | Inference restores individual module training states, resolves the input device at use time, and projects in float32. Tests cover dropout, model movement, mixed dtypes, and failure cleanup. |
| Medium | Shared models had no coordination around temporary hooks and mode changes. | A shared model lock serializes lens operations. Direct external model calls still require caller coordination. |
| Medium | `quick_scan` recalibrated every direction on every request, and multi-layer scans repeated the forward pass. | Cache directions and scan all requested directions/layers in one prompt pass. Instrumented tests show 31 forward calls for the first three-persona scan and one for a repeated scan. This is a call-count result, not a latency benchmark. |
| Medium | The demo loaded and calibrated models during import, performed two full-context passes per generated token, ignored EOS, and had no explicit prompt or queue bounds. | Startup loading, lazy calibration, one cached forward pass per token, EOS handling, character/token limits, one active request, and eight waiting requests. |
| Medium | The wrapper defaulted to layer 15, outside GPT-2's layer range, and custom vector dictionaries could be mutated through shared references. | Default layer 6, early layer validation, copied custom vectors, generation limits, and one prompt scan for all requested directions. |
| Medium | The installed environment contained dependency advisories, and package publishing did not require tests. | Update the deployment pins, remove unused direct dependencies, add CI and dependency auditing, and require CI plus matching versions before publication. |
| Medium | Documentation presented exploratory directions as behavioral measurements and used unverified example scores and a fixed passing-test badge. | Explain the calculation, remove invented example scores and the static badge, distinguish prompt scores from response evaluation, and retain the experimental status. |

The original numerical and batch failures were reproduced with a small local
random GPT-2. Those probes establish software behavior, not model safety behavior.

## Verification

- Python 3.12.11 on Windows, torch 2.14.1 CPU, Transformers 5.20.2, Gradio 6.30.0.
- 106 offline tests passed; library statement coverage was 98%.
- The separate pretrained GPT-2 smoke test passed using snapshot
  `607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- Ruff lint and format checks passed.
- Wheel and source distribution built, passed Twine metadata checks, and included
  the package and required source-test files. The installed wheel imported in
  Python isolated mode, without resolving to the source checkout.
- Dependency consistency checks passed. The final local audit covered 92
  installed packages and reported no known vulnerabilities. This is a point-in-time
  advisory check, not proof that every dependency is vulnerability-free.
- Browser checks exercised generation, a layer change, blank-prompt rejection,
  recovery after rejection, and escaped markup. Run history returned HTTP 404;
  monitoring endpoints returned HTTP 403 with those features disabled. Desktop
  and 390-pixel mobile views had no horizontal page overflow; the mobile chart
  title was shortened after visual inspection found clipping.

## Remaining deployment and research gates

The Dockerfile was added but the container was not built or run: the local Docker
engine was unavailable. CUDA, ZeroGPU, other model families, quantized models,
offloading, and distributed inference were not validated. The GitHub Actions
matrix is configured but has not run remotely as part of this review.

The demo dependency file pins direct dependencies; transitive dependencies still
resolve at installation. Preserve a tested image digest or a complete environment
lock for a deployed instance. Configure ingress, authentication, request rate
limits, and retention policies for the intended host.

No behavioral calibration, labeled evaluation, false-positive estimate, or
production usefulness result is included. Model and vector provenance remain the
operator's responsibility. No package was published and no service was deployed
by this review.
