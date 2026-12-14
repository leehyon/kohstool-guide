# apple-design-skill
- URL: https://github.com/dickwu/apple-design-skill
- Added: 2026-12-14 04:26:51
- Tags: Design Review, Apple HIG, Agent Skill, Accessibility Audit, Open Source
- Categories: Developer Tools, Media & Creativity
- Platform: Mac, Windows, Linux

## TL;DR
基于 Apple HIG 的 AI 设计审查技能，可检查 Flutter、React Native、Tauri、Electron 等跨平台界面，覆盖无障碍、图标、深色模式与 iPhone Duo 双屏

## 应用场景
- 让 AI 代码助手按 Apple HIG 审查 Flutter 应用的首页布局与导航结构
- 检查 Tauri、Electron 桌面应用是否符合 macOS 菜单栏、窗口与侧边栏惯例
- 对界面做无障碍审计，核对对比度、字号缩放与控制尺寸的具体数值
- 为 iPhone Duo 折叠双屏适配外屏、内屏、部分折叠与分屏布局
- 检查 App 图标、Liquid Glass 材质、深色模式与动效等视觉细节
- 用源码扫描找出 Apple Pay 按钮、固定宽度等可能被 App Review 拒绝的写法
- 为过于模板化的界面补充设计观点，同时不破坏 iOS 平台习惯

## 用户痛点
- Apple HIG 上百页文档，人工逐条对照审查耗时且容易漏项
- 跨平台框架的组件名与 Apple 术语对不上，不清楚哪条规范适用
- 对比度、字号、控件尺寸等无障碍问题只能靠肉眼判断，缺少依据
- 折叠屏与多任务适配容易出错，固定宽度布局往往上线后才暴露
- 生成的界面千篇一律像模板，缺少平台味道与设计观点
- 上架审核风险点（如自绘 Apple Pay 按钮）难以在开发阶段发现

## 设计理念
- 以 Apple HIG 原文为依据的规范驱动审查
- 跨框架术语翻译，把 Apple 词汇对应到 Flutter、React Native、Tauri、Electron
- 每条结论都给出问题、规范出处与框架内的修复写法
- 无障碍优先，先处理阻塞级问题再谈视觉打磨
- 纯 Markdown、零依赖、不联网也不收集数据

## 类似软件
- Apple Human Interface Guidelines
- Mobbin
- Refactoring UI
- Cursor Rules
- Claude Code Skills
