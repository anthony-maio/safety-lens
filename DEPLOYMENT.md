# Deployment

Safety-Lens can serve an exploratory activation demo. It is not a validated
moderation service or a safety gate for model outputs.

## Local or container deployment

Use Python 3.12 and install `requirements.txt`. The direct demo dependencies are
pinned separately from the library's compatibility ranges. Transitive dependencies
still resolve at install time; retain an environment lock or built image digest
for a reproducible deployment.

```bash
docker build -t safety-lens .
docker run --rm -p 7860:7860 -v safety-lens-cache:/home/app/.cache/huggingface safety-lens
```

The container runs as a non-root user and defaults to CPU. First startup downloads
the pinned GPT-2 snapshot. Model loading must finish before the HTTP server starts;
allow several minutes for a cold cache. The health check tests HTTP availability,
not the scientific validity of scores.

Use a single application process per model allocation. Each process has its own
model and vector cache. Multiple worker processes multiply memory use and are
not coordinated by the in-process lock.

For public deployments, configure HTTPS, authentication if access is private,
and request rate limits at the hosting layer. The application bounds prompt
length and queue size, but it is not an authenticated multi-tenant service.
Keep the model cache persistent and review hosting logs for prompt retention.
The launcher disables Gradio run history, monitoring, and analytics, and does not
enable Gradio public sharing. If embedding `create_demo()` in another application,
preserve those launch settings.

## Hugging Face Spaces

The README metadata selects Gradio and `app.py`. CPU Spaces need no device
override. For ZeroGPU, set `SAFETY_LENS_DEVICE=cuda` if the runtime does not set
`SPACES_ZERO_GPU` to `true` or `1`. `spaces` imports before torch, and startup loads the model
outside the GPU-decorated request handler. Requests have a 60-second allocation.

The model remains on its configured device; callbacks do not repeatedly convert
weights between float16 and float32. The implementation follows the documented
[ZeroGPU startup placement pattern](https://huggingface.co/docs/hub/spaces-zerogpu).
Confirm the hosting platform's supported torch version before installing a new
deployment environment.

A CPU test does not validate CUDA or ZeroGPU behavior. Before exposing a GPU
deployment, run a cold-start scan, repeated scans on different layers, an
oversized-input rejection, and recovery after a failed request. Check that hooks
and GPU allocations are released by their owning contexts.

## Release

1. Run lint, formatting, offline tests, and the pretrained smoke test.
2. Build and inspect the wheel and source distribution. Install the wheel in a
   clean environment outside the source directory.
3. Verify the target runtime and review dependency advisories.
4. Update both package version declarations, then create a matching `vX.Y.Z`
   release tag. Version numbers are not advanced automatically by this workflow.
5. Publish a GitHub release. The workflow runs CI before building the artifacts,
   checks the tag against package metadata, and publishes through the `pypi`
   environment using trusted publishing.

Configure PyPI's trusted publisher and the GitHub `pypi` environment separately.
Repository workflows do not establish that those account settings exist.
Rollback a deployment by restoring the previous tested image or package version
and its matching model snapshot. Do not reuse vector caches across model changes.

## Interpretation limits

The built-in stimuli are small, handcrafted examples. No labeled validation set,
calibrated threshold, false-positive estimate, cross-model transfer result, or
production usefulness result is included. Establish those independently before
using the scores to make decisions about model behavior.
