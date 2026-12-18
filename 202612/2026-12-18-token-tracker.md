# Token Tracker
- URL: https://www.tokentracker.cc/
- Added: 2026-12-18 05:08:37
- Tags: AI Cost Tracking, Token Usage, Open Source, Local-First, Dashboard
- Categories: Developer Tools, System & Automation, Data & Analytics
- Platform: Mac, Windows, Linux, Node.js, Web, CLI

## TL;DR
本地优先的开源仪表盘，自动聚合 49 款 AI 编程工具的 token 用量与成本，无需账号，提示词与代码不会上传

## 应用场景
- 在同一个仪表盘汇总 Claude Code、Codex CLI、Cursor、Gemini CLI 等工具的 token 消耗
- 按模型、项目与时间窗口分析成本，判断哪个模型最耗预算
- 监控 Pro 订阅与各家额度限制，提前规避超限与限流
- 按仓库或工作区归因，评估新工作流是否更贵
- 为团队做 AI 编码预算编制、成本优化与用量报告
- 离线查看 GitHub 风格热力图与日 / 周 / 月趋势
- 通过桌面宠物、小组件或菜单栏常驻查看实时用量

## 用户痛点
- 同时使用多个 AI 编程助手，用量分散在各家后台，无法看清整体花费
- 订阅额度与速率限制不透明，容易意外超限或浪费配额
- 模型价格差异大，难以判断成本主要来自哪个模型
- 手工统计用量耗时且容易漏记，跨工具还会重复计数
- 担心使用云端统计服务会泄露提示词、代码与账户凭据
- 无法定位到具体项目或仓库，成本优化缺少依据

## 设计理念
- 本地优先，数据默认不出本机
- 一条命令自动探测并接入各类工具
- 跨提供商统一格式与去重聚合
- 隐私优先，不读取或上传提示词与代码

## 类似软件
- ccusage
- Helicone
- Langfuse
- LangSmith
- AgentOps
- Cursor Usage Dashboard
- OpenRouter Activity
