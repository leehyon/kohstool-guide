# drawio-skill
- URL: https://github.com/Agents365-ai/drawio-skill
- Added: 2026-12-17 01:24:10
- Tags: Diagram Generation, Agent Skill, CLI, Architecture Diagrams, Mermaid
- Categories: Developer Tools, System & Automation, Media & Creativity
- Platform: Mac, Windows, Linux, CLI, Node.js

## TL;DR
把自然语言、代码、IaC 与 Schema 转成可编辑且经过自检的 draw.io 架构图，并支持增量同步、多视图投影与 CI 架构校验

## 应用场景
- 用一句话描述系统架构，自动规划布局并生成可编辑的 .drawio 文件
- 把 Terraform、Kubernetes、docker-compose 配置或线上快照画成带官方云图标的架构图
- 将 Python/JS/Go/Rust 代码的依赖图与类继承关系可视化
- 把 SQL DDL、OpenAPI、AsyncAPI、Protobuf、GraphQL 转成 ER 图或接口、事件架构图
- 把手绘白板照片或旧截图反推为可编辑的图形文件
- 在 CI 中用架构规则测试拦截循环依赖、越权访问与孤立节点，并渲染 PR 可视化差异
- 把同一模型投影成高管视图、部署视图、安全视图，导出为交互式 HTML、PPTX 或 Mermaid

## 用户痛点
- 手工绘制架构图耗时久，节点坐标和连线需要反复调整
- 代码、基础设施与文档图示容易脱节，变更后图就过期，难以察觉漂移
- AI 生成的图形经常连到节点上、文本被裁切、文字与图形重叠，需要人工返工
- 厂商官方图标 style 字符串难记，猜错就渲染成空白方框
- 重新生成图会覆盖手工精修过的布局与批注
- 架构约束只停留在口头约定，无法在 PR 阶段自动校验

## 设计理念
- 图即模型（Diagram IR）：语义、来源与几何分离
- 增量同步并保留人工布局
- 生成后自检并自动修复的闭环迭代
- 图即测试（Diagram-as-Test）
- 确定性布局与引擎计算，而非凭猜测摆放
- CLI 优先、可离线、无守护进程

## 类似软件
- jgraph/drawio-mcp
- bahayonghang/drawio-skills
- GBSOSS/ai-drawio
- excalidraw-skill
- mermaid-skill
- plantuml-skill
- tldraw-skill
