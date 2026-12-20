# Changelog

## [Unreleased]

- Isolate cost arithmetic tests from tokenizer downloads and Windows symlink privileges; run CI on Windows and Linux.
- Support LiteLLM 1.103.2's required logging timestamp when decoding batch responses.
- Every gateway error, including the router's 404 and 405 and request
  validation's 422, comes back in the OpenAI error envelope
  (`{"error": {"message": ...}}`), so the OpenAI SDK's `exc.body` carries
  the message.
- A batch whose input file has a line that is not a JSON object is a 400
  naming the line, instead of a 500.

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
