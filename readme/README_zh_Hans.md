# LlamaIndex Wan 工具

支持 Wan 2.6 文生视频、图生视频和参考视频生成，并获取已完成的结果。 [English](../README.md)

从源码目录运行 `python -m pip install .`。在[应用控制台](https://platform.acedata.cloud/console/applications)复制应用 API Key 并设置 `ACEDATACLOUD_API_TOKEN`。
如 API Key 限制调用范围，请勾选 /wan/videos and /wan/tasks。

通过 `from llama_index.tools.wan_acedatacloud import WanToolSpec` 导入。
实例化后调用 `to_tool_list()` 注册到 LlamaIndex，再使用 `wan_generate_video`。
调用可能消耗积分。运行示例见[英文说明](../README.md)和[离线脚本](../examples/offline.py)。
