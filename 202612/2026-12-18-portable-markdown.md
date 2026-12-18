# Portable Markdown
- URL: https://portablemarkdown.com/
- Added: 2026-12-18 01:41:23
- Tags: Markdown, Fixed Layout, Document Format, Open Source, PDF Export
- Categories: Text Input & Writing, Developer Tools
- Platform: Web, CLI, Mac, Windows, Linux

## TL;DR
用 Markdown 语法写作却能固定分页排版，内嵌字体与图片，支持表格公式、表单和批注，可导出带标签的 PDF

## 应用场景
- 撰写需要精确到页码与行号的合同、发票和法律文书
- 生成在不同设备上排版一致、可复现的报表与样张
- 在文档中嵌入可填写表单并记录用户答案
- 导出带阅读顺序标签、适合屏幕阅读器的 PDF
- 在浏览器本地打开、编辑与预览 .pmd 文件，不上传数据
- 用命令行批量把 Markdown 转换为固定版式文档、SVG 或 JSON

## 用户痛点
- 不同软件换行与分页结果不一致，页码和行号引用失效
- PDF 丢失文本结构，难以检索、编辑与无障碍朗读
- 目标设备缺少字体，导致版式走样、行断不同
- 排版、表格计算与表单填写分散在多个工具里
- 手动核对分页、孤行寡行与页眉页脚，耗时易错

## 设计理念
- 文本即文档，布局是文本的函数
- 固定分页且排版结果可复现
- 纯文本自包含：内嵌字体、图片与样式
- 浏览器本地处理，布局可重算并逐字节校验

## 类似软件
- Pandoc
- Typst
- LaTeX
- Quarto
- Asciidoctor
- Marp
