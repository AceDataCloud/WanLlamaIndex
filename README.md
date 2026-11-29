# Wan for LlamaIndex

Generate Wan 2.6 video from text, an image, or reference videos, then retrieve the finished result. [简体中文](readme/README_zh_Hans.md)

Install this package from the checked-out source with `python -m pip install .`.
The [releases page](https://github.com/AceDataCloud/WanLlamaIndex/releases) hosts built distributions when available.

Copy your application API key from the [Applications console](https://platform.acedata.cloud/console/applications).
Set `ACEDATACLOUD_API_TOKEN` and allow /wan/videos and /wan/tasks if the key restricts **Allowed APIs**.

```python
from llama_index.tools.wan_acedatacloud import WanToolSpec

spec = WanToolSpec()
tools = {tool.metadata.name: tool for tool in spec.to_tool_list()}
result = tools["wan_generate_video"].call(prompt="Ripples cross a lake", model="wan2.6-t2v", duration=5)
print(result.raw_output)
spec.close()
```

The request can consume credits. Save the returned `task_id` and call `wan_get_task` with that ID. Read URLs after the task succeeds. Check application history if the submission outcome is uncertain.
The corresponding `acall` methods support async LlamaIndex agents. Close the async client with `await spec.aclose()`.

[API guide](https://docs.acedata.cloud/en/guides/wan/wan_videos) · [Offline consumer example](examples/offline.py)
