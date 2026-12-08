# 知识库工作台

通用文档问答。阶段、选型和验收以 `docs/roadmap.md` 为准。

现行入口是三个进程：`.venv/Scripts/python.exe api_app.py`、`.venv/Scripts/python.exe -m rag.ingest_worker`、`web` 目录里的 `npm run dev`。浏览器打开 `http://127.0.0.1:5173`。`app.py` 是保留的 Gradio，不再是主入口。

现行页面是登录、知识库、文档、对比、对话、复盘、权限。每个库有自己的角色，权限记在角色上。

## 约束

- 简体中文。密钥只放 `.env`。不提交 `.env`、`面试素材/`、`data/`。
- 除测试用例外，删除文件、文档、数据、样例或规则之前先问一句，拿到明确答复再动手。详见 `.cursor/rules/delete-confirm.mdc`。
- 记忆与文档知识分开。无命中返回 `not_found`。
- 检索四步和三层 K 只在 `config.py` 调整。切词保持连续 ASCII 成词、汉字单字。
- 采购模拟工具冻结，不扩展。
- 新功能和新 skill 先看本仓库，再查 GitHub。从 Git 拿进仓库的 skill、脚本或源码，列出仓库、路径和许可证，等确认后再写入。标准在 `.cursor/rules/reuse-github.mdc`。
- 改了 API 加载的代码、要在 8000 上验证时先重启，详见 `.cursor/rules/restart-api.mdc`。`api_app.py`、`ingest_worker`、`mcp_server`、`npm run dev` 都是常驻进程，`taskkill` 之后后台会报 `exit_code=1`，那是被杀掉的退出码，不是启动失败——判断启动成功看日志、端口和一次实际请求。

## Cursor 配置

| 路径 | 作用 |
| --- | --- |
| `.cursor/rules/` | 始终生效的约束 |
| `.cursor/skills/` | 按需使用的工作流 |
| `.cursor/commands/` | 输入 `/spec`、`/reuse` |
| `.cursor/agents/` | 只读的方案和评审子代理 |
| `.cursor/hooks.json` | 拦截强制推送、`reset --hard` 和递归删除 |
| `.cursor/mcp.json` | 项目 MCP。目前没有服务器 |
