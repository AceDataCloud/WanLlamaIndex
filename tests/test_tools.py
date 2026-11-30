import json
import runpy
import socket
from pathlib import Path

import httpx
import pytest

from llama_index.tools.wan_acedatacloud import WanToolSpec

BASE_URL = "https://api.acedata.cloud"
SUBMIT = "/wan/videos"
RETRIEVE = "/wan/tasks"
TASK = "existing-task-id"


@pytest.fixture(autouse=True)
def forbid_socket(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)


@pytest.fixture
async def spec():
    tool_spec = WanToolSpec(api_token="fixture-application-key")
    yield tool_spec
    tool_spec.close()
    await tool_spec.aclose()


async def test_offline_consumer():
    await runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "offline.py"))["main"]()


def test_application_key_validation(monkeypatch):
    monkeypatch.setenv("ACEDATACLOUD_API_TOKEN", "")
    with pytest.raises(ValueError, match="ACEDATACLOUD_API_TOKEN"):
        WanToolSpec()
    with pytest.raises(ValueError, match="raw application API key"):
        WanToolSpec(api_token="Bearer fixture-key")


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({}, "not_found"),
        ({"id": TASK, "response": None}, "pending"),
        ({"id": TASK, "response": {"state": "failed", "error": {"code": "bad_request"}}}, "failed"),
    ],
)
def test_task_status(spec, respx_mock, payload, status):
    respx_mock.post(BASE_URL + RETRIEVE).mock(return_value=httpx.Response(200, json=payload))
    result = spec.wan_get_task(TASK)
    assert result["status"] == status
    assert result["media_urls"] == []


def test_rejects_mismatched_task_id(spec, respx_mock):
    respx_mock.post(BASE_URL + RETRIEVE).mock(return_value=httpx.Response(200, json={"id": "different-task-id"}))
    with pytest.raises(ValueError, match="ID differs"):
        spec.wan_get_task(TASK)


async def test_async_submit_is_once(spec, respx_mock):
    endpoint = respx_mock.post(BASE_URL + SUBMIT).mock(return_value=httpx.Response(202, json={"task_id": TASK}))
    assert (await spec.awan_generate_video(prompt="Ripples cross a lake", model="wan2.6-t2v", duration=5))[
        "task_id"
    ] == TASK
    assert endpoint.call_count == 1


def test_submit_without_task_id_has_unknown_outcome(spec, respx_mock):
    endpoint = respx_mock.post(BASE_URL + SUBMIT).mock(return_value=httpx.Response(202, json={}))
    with pytest.raises(RuntimeError, match="Inspect request history"):
        spec.wan_generate_video(prompt="Ripples cross a lake", model="wan2.6-t2v", duration=5)
    assert endpoint.call_count == 1


def test_requires_matching_wan_inputs(spec, respx_mock):
    endpoint = respx_mock.post(BASE_URL + SUBMIT).mock(return_value=httpx.Response(200, json={"task_id": TASK}))
    urls = ["https://example.test/reference.mp4"]
    spec.wan_generate_video("Repeat the motion", "wan2.6-r2v", 5, reference_video_urls=urls)
    body = json.loads(endpoint.calls.last.request.content)
    assert body["action"] == "image2video" and body["reference_video_urls"] == urls and "image_url" not in body
    with pytest.raises(ValueError, match="first-frame"):
        spec.wan_generate_video("Animate the frame", "wan2.6-i2v", 5)
    assert endpoint.call_count == 1


async def test_native_tool_schemas():
    tool_spec = WanToolSpec(api_token="fixture-application-key")
    try:
        tools = tool_spec.to_tool_list()
        assert len(tools) == len(tool_spec.spec_functions)
        for tool in tools:
            schema = tool.metadata.get_parameters_dict()
            assert schema["properties"]
            assert not ({"api_token", "api_key", "token"} & schema["properties"].keys())
    finally:
        tool_spec.close()
        await tool_spec.aclose()
