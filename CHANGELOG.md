# Changelog

## [Unreleased]

### Added

- `await batchlane.wait_async(handle)` polls an existing batch without
  blocking the asyncio event loop. Timing out or canceling the wait leaves
  the remote job intact.

## [0.3.0] - 2026-12-19

### Changed

- Requires Python 3.13 or later; 0.2.0 supported 3.11. Python 3.11 and 3.12
  users should stay on 0.2.0.
- Raises dependency floors: litellm 1.99.0 and httpx 0.28.0, and uvicorn
  0.57.0 for the `serve` extra.
- PyPI metadata describes the package by its task and links the
  documentation and changelog. The author entry no longer lists an email
  address.

### Fixed

- Isolate cost arithmetic tests from tokenizer downloads and Windows symlink privileges; run CI on Windows and Linux.
- Support LiteLLM 1.103.2's required logging timestamp when decoding batch responses.
- The gateway's HTTP errors, including the router's 404 and 405 and request
  validation's 422, come back in the OpenAI error envelope
  (`{"error": {"message": ...}}`), so the OpenAI SDK's `exc.body` carries
  the message.
- A batch whose input file is not UTF-8, or has a line that is not a JSON
  object, a request body that is missing or not an object, or a body without
  a model name, is a 400 naming the problem instead of a 500.
- Downloading an uploaded file returns its bytes as uploaded, as
  `application/octet-stream`; a file that was not UTF-8 used to be a 500.
- A model name no provider is known for (such as `no-such-model`) raises
  `BatchlaneError` naming the model, instead of LiteLLM's `BadRequestError`;
  the gateway returns it as a 400.

## [0.2.0] - 2026-09-07

- Add native OpenAI Responses batches to the Python API and gateway, preserving image/file inputs, reasoning parameters, tool outputs, refusals, and usage.
- Validate endpoints before payload conversion and retain Responses endpoints when recovering listed jobs.
- Include native inputs in checkpoint identity, extract Responses output text, and report unknown offline Responses costs explicitly.
- Respect `max_completion_tokens` in chat cost estimates and surface HTTP result errors.


## 0.1.0 — 2026-09-07

Initial PyPI release.

- Batch adapters for Anthropic, Gemini AI Studio, OpenAI, Groq, Mistral,
  Fireworks, Together, and DeepInfra.
- Request planning, provider capability checks, cost estimates, and an optional
  OpenAI-compatible HTTP gateway.
- `submit_all()` submits all chunks without waiting; `run()` submits all chunks
  before polling. Checkpoints reject changed inputs and settings.
- Gemini automatically switches from inline requests to keyed file input for
  batches at or above 20MB, and collects keyed JSONL results.
- Only Anthropic has been verified against a live provider API. Other adapters,
  including Gemini file uploads, are covered by mocked contract tests.
- Checkpoint recovery depends on provider support and does not guarantee
  exactly-once submission. Save answers locally beyond provider retention.
