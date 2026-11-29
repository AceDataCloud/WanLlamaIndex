"""Wan native LlamaIndex tools."""

from __future__ import annotations

import os
from typing import Any, Literal, get_args
from urllib.parse import urlsplit

import httpx
from llama_index.core.tools.tool_spec.base import BaseToolSpec

API_BASE = "https://api.acedata.cloud"
MEDIA_KEYS = ("video_url",)


def _required(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must contain text")
    return value.strip()


def _token(api_token: str | None) -> str:
    token = _required(
        api_token if api_token is not None else os.environ.get("ACEDATACLOUD_API_TOKEN", ""),
        "ACEDATACLOUD_API_TOKEN",
    )
    if token.lower().startswith("bearer ") or token.startswith("platform-"):
        raise ValueError("Use the raw application API key from the Ace Data Cloud Applications console")
    return token


_PENDING = {"pending", "processing", "queued", "running", "submitted", "streaming", "in_progress"}
_FAILED = {"failed", "failure", "error", "cancelled", "canceled", "rejected"}
_DONE = {"succeeded", "success", "completed", "complete", "finished"}


def _public_url(value: str) -> str:
    url = _required(value, "media URL")
    parsed = urlsplit(url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Use a public HTTP(S) URL without embedded credentials")
    return url


def _submitted(raw: dict[str, Any]) -> dict[str, Any]:
    task_id = raw.get("task_id")
    if not isinstance(task_id, str) or not task_id or raw.get("success") is False or raw.get("error"):
        raise RuntimeError(
            "Submission returned no usable task ID. Inspect request history before sending another request."
        )
    return {"task_id": task_id, "status": "pending", "media_urls": []}


def _task_result(task_id: str, record: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"task_id": task_id, "status": "pending", "media_urls": []}
    if not record:
        return {**result, "status": "not_found"}

    response = record.get("response") if "response" in record else record
    if response is None:
        response = {}
    if not isinstance(response, dict):
        raise RuntimeError("Task endpoint returned an invalid response")
    if any(
        value is not None and value != task_id
        for value in (record.get("id"), record.get("task_id"), response.get("task_id"))
    ):
        raise ValueError("Task response ID differs from the requested ID")

    trace_id = record.get("trace_id") or response.get("trace_id")
    if trace_id:
        result["trace_id"] = trace_id
    states = _states(record) | _states(response)
    error = record.get("error") or response.get("error")
    if states & _FAILED or error or response.get("success") is False:
        result["status"] = "failed"
        if isinstance(error, dict) and isinstance(error.get("code"), str):
            result["error_code"] = error["code"]
        return result

    progress = response.get("progress")
    if states & _PENDING or (isinstance(progress, (int, float)) and progress < 100):
        return result

    data = response.get("data")
    items = [item for item in data if isinstance(item, dict)] if isinstance(data, list) else [response]
    item_states = [_states(item) for item in items]
    if item_states and all(state & _FAILED for state in item_states):
        return {**result, "status": "failed"}
    if any(state & _PENDING for state in item_states):
        return result

    if not (states & _DONE or any(state & _DONE for state in item_states) or response.get("success") is True):
        return result
    urls = []
    for item, state in zip(items, item_states, strict=True):
        if not state & _FAILED:
            for key in MEDIA_KEYS:
                url = item.get(key)
                if isinstance(url, str) and url:
                    try:
                        validated = _public_url(url)
                    except ValueError:
                        continue
                    if validated not in urls:
                        urls.append(validated)
    if not urls:
        raise RuntimeError("Completed task has no usable media URL. Inspect the original task in request history.")
    return {**result, "status": "succeeded", "media_urls": urls}


def _states(item: dict[str, Any]) -> set[str]:
    return {str(item.get(key, "")).lower() for key in ("status", "state")}


def _json(response: httpx.Response) -> dict[str, Any]:
    response.raise_for_status()
    value = response.json()
    if not isinstance(value, dict):
        raise RuntimeError("Ace Data Cloud returned an invalid JSON response")
    return value


WanModel = Literal["wan2.6-t2v", "wan2.6-i2v", "wan2.6-i2v-flash", "wan2.6-r2v"]


def _generation(
    prompt: str,
    model: WanModel,
    duration: int,
    image_url: str | None,
    reference_video_urls: list[str] | None,
    resolution: str | None,
    audio: bool,
) -> dict[str, Any]:
    if model not in get_args(WanModel):
        raise ValueError("Select a supported Wan 2.6 model")
    if duration not in {5, 10, 15} or resolution not in {None, "480P", "720P", "1080P"}:
        raise ValueError("Select a supported Wan duration and resolution")

    media: dict[str, Any] = {}
    if model == "wan2.6-t2v":
        if image_url is not None or reference_video_urls:
            raise ValueError("The text-to-video model only accepts a text prompt")
    elif model == "wan2.6-r2v":
        if image_url is not None or not reference_video_urls:
            raise ValueError("The reference-to-video model requires video URLs")
        media["reference_video_urls"] = [_public_url(url) for url in reference_video_urls]
    else:
        if image_url is None or reference_video_urls:
            raise ValueError("The image-to-video model requires one first-frame image URL")
        media["image_url"] = _public_url(image_url)

    return {
        "prompt": _required(prompt, "prompt"),
        "model": model,
        "action": "text2video" if model == "wan2.6-t2v" else "image2video",
        "duration": duration,
        "audio": audio,
        "async": True,
        **({"resolution": resolution} if resolution else {}),
        **media,
    }


class WanToolSpec(BaseToolSpec):
    """Wan generation and task retrieval via Ace Data Cloud."""

    spec_functions = [("wan_generate_video", "awan_generate_video"), ("wan_get_task", "awan_get_task")]

    def __init__(self, api_token: str | None = None) -> None:
        headers = {"Authorization": f"Bearer {_token(api_token)}", "Accept": "application/json"}
        self._client = httpx.Client(base_url=API_BASE, headers=headers, timeout=30)
        self._async_client = httpx.AsyncClient(base_url=API_BASE, headers=headers, timeout=30)

    def close(self) -> None:
        """Close synchronous HTTP connections."""
        self._client.close()

    async def aclose(self) -> None:
        """Close asynchronous HTTP connections."""
        await self._async_client.aclose()

    def wan_generate_video(
        self,
        prompt: str,
        model: WanModel,
        duration: Literal[5, 10, 15],
        image_url: str | None = None,
        reference_video_urls: list[str] | None = None,
        resolution: Literal["480P", "720P", "1080P"] | None = None,
        audio: bool = False,
    ) -> dict[str, Any]:
        """Submit a Wan video once from a prompt, first-frame image, or reference video URLs.

        This request can consume credits. Save the task ID for wan_get_task.
        """
        request = _generation(prompt, model, duration, image_url, reference_video_urls, resolution, audio)
        return _submitted(_json(self._client.post("/wan/videos", json=request)))

    def wan_get_task(self, task_id: str) -> dict[str, Any]:
        """Retrieve the original Wan task and return media URLs when it succeeds."""
        task_id = _required(task_id, "task_id")
        result = _json(self._client.post("/wan/tasks", json={"action": "retrieve", "id": task_id}))
        return _task_result(task_id, result)

    async def awan_generate_video(
        self,
        prompt: str,
        model: WanModel,
        duration: Literal[5, 10, 15],
        image_url: str | None = None,
        reference_video_urls: list[str] | None = None,
        resolution: Literal["480P", "720P", "1080P"] | None = None,
        audio: bool = False,
    ) -> dict[str, Any]:
        """Submit a Wan video once from a prompt, first-frame image, or reference video URLs.

        This request can consume credits. Save the task ID for wan_get_task.
        """
        request = _generation(prompt, model, duration, image_url, reference_video_urls, resolution, audio)
        return _submitted(_json(await self._async_client.post("/wan/videos", json=request)))

    async def awan_get_task(self, task_id: str) -> dict[str, Any]:
        """Retrieve the original Wan task and return media URLs when it succeeds."""
        task_id = _required(task_id, "task_id")
        result = _json(await self._async_client.post("/wan/tasks", json={"action": "retrieve", "id": task_id}))
        return _task_result(task_id, result)
