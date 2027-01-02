"""Whether an unmodified OpenAI client can drive batchlane.

This is the test the gateway exists to pass. It uses the real `openai` SDK,
not a hand-rolled client, because the claim being made is protocol
compatibility: point `base_url` here and existing batch code reaches a
different provider. If the SDK needs any special-casing to work, the claim is
false and should not be made.
"""

import json
from typing import get_type_hints

import httpx
import pytest
import respx

import batchlane as bl
from batchlane.adapters.openai_shaped import ROWS
from batchlane.gateway import build_app, decode_batch_id, encode_batch_id

GROQ = ROWS["groq"]
MODEL = "groq/llama-3.3-70b-versatile"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    return build_app(tmp_path / "gw")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def client(app):
    """A stock OpenAI client, pointed at the gateway in-process.

    The async client rather than the sync one because httpx.ASGITransport is
    async-only, and starlette's TestClient now wants httpx2. Neither detour
    weakens the claim: this is the unmodified `openai` SDK, and nothing about
    the gateway is special-cased for it.
    """
    import openai

    return openai.AsyncOpenAI(
        base_url="http://gateway.invalid/v1",
        api_key="not-used-by-the-gateway",
        http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app)),
    )


def _allow_gateway():
    """Let traffic to the in-process app through respx to the ASGI transport."""
    respx.route(host="gateway.invalid").pass_through()


def _mock_groq(status="completed"):
    _allow_gateway()
    respx.post(f"{GROQ.base_url}/files").mock(
        return_value=httpx.Response(200, json={"id": "f1"})
    )
    respx.post(f"{GROQ.base_url}/batches").mock(
        return_value=httpx.Response(200, json={"id": "b1", "status": "validating"})
    )
    respx.get(f"{GROQ.base_url}/batches/b1").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "b1",
                "status": status,
                "output_file_id": "o1",
                "request_counts": {"total": 2, "completed": 2, "failed": 0},
            },
        )
    )
    respx.get(f"{GROQ.base_url}/files/o1/content").mock(
        return_value=httpx.Response(
            200,
            text="\n".join(
                json.dumps(
                    {
                        "custom_id": cid,
                        "response": {
                            "status_code": 200,
                            "body": {"choices": [{"message": {"content": text}}]},
                        },
                    }
                )
                for cid, text in (("row-2", "Paris"), ("row-1", "4"))
            ),
        )
    )


def _jsonl() -> bytes:
    return b"\n".join(
        json.dumps(
            {
                "custom_id": cid,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 8,
                },
            }
        ).encode()
        for cid, prompt in (("row-1", "What is 2+2?"), ("row-2", "Capital of France?"))
    )


@pytest.mark.anyio
@respx.mock
async def test_the_stock_openai_sdk_runs_a_whole_batch_against_groq(client):
    """Upload, create, poll, download -- all through the unmodified SDK."""
    _mock_groq()
    uploaded = await client.files.create(file=("in.jsonl", _jsonl()), purpose="batch")
    assert uploaded.id.startswith("file-")

    batch = await client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    assert batch.status == "validating"

    fetched = await client.batches.retrieve(batch.id)
    assert fetched.status == "completed"
    assert fetched.request_counts.completed == 2

    body = (await client.files.content(fetched.output_file_id)).text
    rows = {json.loads(x)["custom_id"]: json.loads(x) for x in body.splitlines()}
    # The provider answered out of order; the ids must still line up.
    assert rows["row-1"]["response"]["body"]["choices"][0]["message"]["content"] == "4"
    assert (
        rows["row-2"]["response"]["body"]["choices"][0]["message"]["content"] == "Paris"
    )


@pytest.mark.anyio
@respx.mock
async def test_the_batch_id_carries_the_job_so_the_server_stores_nothing(
    client, tmp_path
):
    _mock_groq()
    uploaded = await client.files.create(file=("in.jsonl", _jsonl()), purpose="batch")
    batch = await client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    # The id is the state: decoding it alone recovers the provider job.
    handles = decode_batch_id(batch.id)
    assert [h.provider for h in handles] == ["groq"]
    assert handles[0].job_id == "b1"


@pytest.mark.anyio
@respx.mock
async def test_cancel_reaches_the_provider_through_the_sdk(client):
    _mock_groq()
    uploaded = await client.files.create(file=("in.jsonl", _jsonl()), purpose="batch")
    cancel = respx.post(f"{GROQ.base_url}/batches/b1/cancel").mock(
        return_value=httpx.Response(200, json={"id": "b1", "status": "cancelling"})
    )
    batch = await client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    await client.batches.cancel(batch.id)
    assert cancel.called


@pytest.mark.anyio
@respx.mock
async def test_listing_says_it_holds_nothing_rather_than_inventing_a_list(client):
    # A stateless server has nothing to enumerate. An empty list keeps a
    # polling client working; a 500 would not.
    _allow_gateway()
    page = await client.batches.list()
    assert page.data == []


@pytest.mark.anyio
@respx.mock
async def test_an_unknown_batch_id_is_a_404_not_a_crash(client):
    _allow_gateway()
    import openai

    with pytest.raises(openai.NotFoundError):
        await client.batches.retrieve("batch_bl_not-a-real-token")


@pytest.mark.anyio
@respx.mock
async def test_a_file_with_no_requests_is_rejected_with_400(client):
    _allow_gateway()
    import openai

    empty = await client.files.create(file=("in.jsonl", b"\n"), purpose="batch")
    with pytest.raises(openai.BadRequestError):
        await client.batches.create(
            input_file_id=empty.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
        )


def test_a_large_job_spills_to_disk_instead_of_producing_an_unusable_url(tmp_path):
    # Measured earlier: 500 chunks is a 5.4kB token, past what fits in a path.
    handles = [
        bl.BatchHandle(
            provider="groq",
            job_id=f"batch_{i:08x}",
            endpoint="chat.completions",
            lane="batch_file",
            created_at=bl.handle.utcnow(),
            extra={"input_file_id": f"file_{i:08x}"},
        )
        for i in range(500)
    ]
    big = encode_batch_id(handles, tmp_path)
    assert len(big) < 100, "an oversized job must reference its handles, not carry them"
    assert len(decode_batch_id(big, tmp_path)) == 500

    small = encode_batch_id(handles[:1], tmp_path)
    assert len(decode_batch_id(small, tmp_path)) == 1
    assert "ref_" not in small, "a small job must stay stateless"


# --- path traversal, both confirmed exploitable before these landed ---


@pytest.mark.anyio
@respx.mock
async def test_a_traversing_input_file_id_cannot_read_outside_the_store(
    client, tmp_path
):
    """The worst of the two: it was arbitrary file read plus exfiltration.

    input_file_id arrives in a JSON body, which the router does not normalize
    the way it does a path segment. Before the fix this read ../../outside.jsonl,
    parsed it, and got as far as uploading its contents to Groq.
    """
    _allow_gateway()
    import openai

    for probe in (
        "../../etc/passwd",
        "../outside.jsonl",
        "/etc/passwd",
        "file-../../x",
    ):
        with pytest.raises(openai.NotFoundError) as exc:
            await client.batches.create(
                input_file_id=probe,
                endpoint="/v1/chat/completions",
                completion_window="24h",
            )
        assert "issued" in str(exc.value)
        assert "issued" in exc.value.response.json()["error"]["message"]
    # Nothing may have reached a provider.
    assert not [c for c in respx.calls if "groq" in str(c.request.url)]


@pytest.mark.anyio
@respx.mock
async def test_a_traversing_file_id_cannot_be_read_back(client):
    _allow_gateway()
    import openai

    for probe in ("..%2F..%2Fetc%2Fpasswd", "file-not-hex-at-all", "../secrets"):
        with pytest.raises((openai.NotFoundError, openai.APIStatusError)):
            await client.files.content(probe)


def test_a_traversing_spill_digest_cannot_be_read(tmp_path):
    # decode_batch_id took the digest straight from a caller-supplied batch id.
    outside = tmp_path / "PWNED.json"
    outside.write_text("[]")
    spill = tmp_path / "jobs"
    spill.mkdir()
    for probe in ("../PWNED", "../../etc/hosts", "not-hex", "a" * 31):
        with pytest.raises(bl.BatchlaneError, match="issued"):
            decode_batch_id(f"batch_blref_{probe}", spill)


def test_a_legitimately_spilled_job_still_round_trips(tmp_path):
    # The validation must not break the case it guards.
    handles = [
        bl.BatchHandle(
            provider="groq",
            job_id=f"b{i}",
            endpoint="chat.completions",
            lane="batch_file",
            created_at=bl.handle.utcnow(),
            extra={"input_file_id": f"f{i}"},
        )
        for i in range(500)
    ]
    spilled = encode_batch_id(handles, tmp_path)
    assert "ref_" in spilled
    assert len(decode_batch_id(spilled, tmp_path)) == 500


# --- denial of service and access control ---


def test_a_compressed_bomb_cannot_be_inflated_through_a_batch_id():
    """A short id must not be able to allocate gigabytes.

    Measured before the bound: a 272kB id expanded to 459MB, so a handful of
    concurrent requests would exhaust the process.
    """
    import base64
    import zlib

    from batchlane.gateway import BATCH_PREFIX

    token = (
        base64.urlsafe_b64encode(zlib.compress(b"A" * (64 * 1024 * 1024), 9))
        .decode()
        .rstrip("=")
    )
    with pytest.raises(bl.BatchlaneError, match="longer than this gateway issues"):
        decode_batch_id(f"{BATCH_PREFIX}_{token}")


def test_an_id_within_the_issued_size_still_decodes():
    # The bound must not break the jobs it protects.
    handles = [
        bl.BatchHandle(
            provider="groq",
            job_id=f"b{i}",
            endpoint="chat.completions",
            lane="batch_file",
            created_at=bl.handle.utcnow(),
            extra={"input_file_id": f"f{i}"},
        )
        for i in range(50)
    ]
    assert len(decode_batch_id(encode_batch_id(handles))) == 50


@pytest.mark.anyio
async def test_without_a_key_every_route_is_open_and_with_one_none_are(
    tmp_path, monkeypatch
):
    # The gateway spends the operator's provider credits, so reachability is
    # spending authority.
    monkeypatch.setenv("GROQ_API_KEY", "k")
    import openai

    guarded = build_app(tmp_path / "a", api_key="s3cret")
    transport = httpx.ASGITransport(app=guarded)

    anon = openai.AsyncOpenAI(
        base_url="http://gateway.invalid/v1",
        api_key="wrong",
        http_client=httpx.AsyncClient(transport=transport),
    )
    with pytest.raises(openai.AuthenticationError, match="Invalid API key"):
        await anon.batches.list()

    authorized = openai.AsyncOpenAI(
        base_url="http://gateway.invalid/v1",
        api_key="s3cret",
        http_client=httpx.AsyncClient(transport=transport),
    )
    assert (await authorized.batches.list()).data == []


def test_serving_beyond_loopback_without_a_key_is_refused(monkeypatch, capsys):
    # The dangerous default is one flag away, so the CLI blocks it rather than
    # documenting it.
    from batchlane.cli import main

    monkeypatch.delenv("BATCHLANE_GATEWAY_KEY", raising=False)
    # The literal is the point of the test: this is the address that must be
    # refused without a key.
    exposed = "0.0.0.0"  # noqa: S104
    assert main(["serve", "--host", exposed]) == 2
    assert "spends your provider credits" in capsys.readouterr().err


@pytest.mark.anyio
@respx.mock
async def test_stock_sdk_responses_batch_preserves_native_endpoint(client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    _allow_gateway()
    base = ROWS["openai"].base_url
    upload = respx.post(f"{base}/files").respond(200, json={"id": "f"})
    create = respx.post(f"{base}/batches").respond(200, json={"id": "b"})
    respx.get(f"{base}/batches/b").respond(
        200, json={"status": "completed", "output_file_id": "o"}
    )
    body = {
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "yes"}]}
        ]
    }
    respx.get(f"{base}/files/o/content").respond(
        200,
        text=json.dumps(
            {"custom_id": "r", "response": {"status_code": 200, "body": body}}
        ),
    )
    data = json.dumps(
        {
            "custom_id": "r",
            "method": "POST",
            "url": "/v1/responses",
            "body": {
                "model": "openai/gpt-4o-mini",
                "input": "hello",
                "max_output_tokens": 20,
            },
        }
    ).encode()
    file = await client.files.create(file=("input.jsonl", data), purpose="batch")
    batch = await client.batches.create(
        input_file_id=file.id, endpoint="/v1/responses", completion_window="24h"
    )
    assert batch.endpoint == "/v1/responses"
    assert json.loads(create.calls[0].request.content)["endpoint"] == "/v1/responses"
    assert b'"input": "hello"' in upload.calls[0].request.content
    finished = await client.batches.retrieve(batch.id)
    assert finished.endpoint == "/v1/responses"
    output = await client.files.content(finished.output_file_id)
    assert json.loads(output.text)["response"]["body"] == body


@pytest.mark.anyio
@pytest.mark.parametrize("endpoint", ["/v1/responses", "/v1/chat/completions"])
@pytest.mark.parametrize(
    "defect", ["missing_url", "wrong_url", "missing_method", "get"]
)
@respx.mock(assert_all_called=False)
async def test_invalid_batch_rows_are_rejected_before_provider_io(
    client, monkeypatch, endpoint, defect, respx_mock
):
    import openai

    monkeypatch.setenv("OPENAI_API_KEY", "k")
    respx_mock.route(host="gateway.invalid").pass_through()
    base = ROWS["openai"].base_url
    upload = respx_mock.post(f"{base}/files").respond(200, json={"id": "f"})
    create = respx_mock.post(f"{base}/batches").respond(200, json={"id": "b"})
    body = {"model": "openai/gpt-4o-mini", "max_tokens": 8}
    if endpoint == "/v1/responses":
        body = {"model": "openai/gpt-4o-mini", "input": "hello"}
    else:
        body["messages"] = [{"role": "user", "content": "hello"}]
    row = {"custom_id": "r", "method": "POST", "url": endpoint, "body": body}
    if defect == "missing_url":
        del row["url"]
    elif defect == "wrong_url":
        row["url"] = "/v1/embeddings"
    elif defect == "missing_method":
        del row["method"]
    else:
        row["method"] = "GET"
    stored = await client.files.create(
        file=("input.jsonl", json.dumps(row).encode()), purpose="batch"
    )
    with pytest.raises(openai.BadRequestError):
        await client.batches.create(
            input_file_id=stored.id, endpoint=endpoint, completion_window="24h"
        )
    assert upload.call_count == create.call_count == 0


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"bad json\n", "Line 1 of the input file is not valid JSON"),
        (b'\n["a list"]\n', "Line 2 of the input file is not a JSON object"),
        (b"\xff\n", "The input file is not UTF-8 text"),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", "body": [1]}\n',
            "Line 1 of the input file has a body that is not a JSON object",
        ),
        (b"1" * 5000 + b"\n", "Line 1 of the input file is not valid JSON"),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", "body": []}\n',
            "Line 1 of the input file has a body that is not a JSON object",
        ),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", "body": false}\n',
            "Line 1 of the input file has a body that is not a JSON object",
        ),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", "body": 0}\n',
            "Line 1 of the input file has a body that is not a JSON object",
        ),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", "body": null}\n',
            "Line 1 of the input file has a body that is not a JSON object",
        ),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", "body": ""}\n',
            "Line 1 of the input file has a body that is not a JSON object",
        ),
        (
            b'{"method": "POST", "url": "/v1/chat/completions"}\n',
            "Line 1 of the input file has a body that is not a JSON object",
        ),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", "body": {}}\n',
            "Line 1 of the input file has no model name in its body",
        ),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", '
            b'"body": {"model": [1]}}\n',
            "Line 1 of the input file has no model name in its body",
        ),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", '
            b'"body": {"model": ""}}\n',
            "Line 1 of the input file has no model name in its body",
        ),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", '
            b'"body": {"model": "   "}}\n',
            "Line 1 of the input file has no model name in its body",
        ),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", '
            b'"body": {"model": "no-such-model"}}\n',
            "No provider is known for model 'no-such-model'",
        ),
        (
            b'{"method": "POST", "url": "/v1/chat/completions", '
            b'"body": {"model": "unknown-provider/x"}}\n',
            "No provider is known for model 'unknown-provider/x'",
        ),
    ],
)
async def test_a_malformed_input_file_is_a_400_naming_the_line(app, content, message):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.invalid"
    ) as http:
        uploaded = await http.post(
            "/v1/files", files={"file": ("in.jsonl", content)}, data={}
        )
        created = await http.post(
            "/v1/batches",
            json={
                "input_file_id": uploaded.json()["id"],
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
            },
        )
    assert created.status_code == 400
    assert created.json()["error"]["message"].startswith(message)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("method", "path", "kwargs", "status"),
    [
        ("GET", "/v1/missing", {}, 404),
        ("DELETE", "/v1/batches", {}, 405),
        ("POST", "/v1/files", {}, 422),
        ("POST", "/v1/batches", {"json": []}, 422),
    ],
)
async def test_router_and_validation_errors_use_the_openai_envelope(
    app, method, path, kwargs, status
):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.invalid"
    ) as http:
        response = await http.request(method, path, **kwargs)
    assert response.status_code == status
    assert set(response.json()) == {"error"}
    assert response.json()["error"]["message"]


@pytest.mark.anyio
async def test_an_uploaded_file_downloads_byte_for_byte(app):
    content = b"\xff not utf-8\n"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.invalid"
    ) as http:
        uploaded = await http.post(
            "/v1/files", files={"file": ("in.jsonl", content)}, data={}
        )
        downloaded = await http.get(f"/v1/files/{uploaded.json()['id']}/content")
    assert downloaded.status_code == 200
    assert downloaded.content == content
    assert downloaded.headers["content-type"] == "application/octet-stream"


def test_encode_batch_id_annotations_resolve():
    assert "handles" in get_type_hints(encode_batch_id)
