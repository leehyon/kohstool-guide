# faster-whisper
- URL: https://github.com/SYSTRAN/faster-whisper
- Added: 2026-12-29 01:30:08
- Tags: Speech-to-Text, Whisper, CTranslate2, GPU Acceleration, Python Library
- Categories: Developer Tools, Media & Creativity
- Platform: Linux, Windows, Mac, Docker

## TL;DR
基于 CTranslate2 的 Whisper 语音转写实现，最高提速 4 倍且更省内存，支持 CPU/GPU、8 位量化与批量推理

## 应用场景
- 将播客、会议录音批量转写为文字
- 为视频生成带时间戳的字幕
- 构建实时或近实时语音识别服务
- 对多语言音频进行语言检测与转写
- 配合说话人分离生成会议纪要
- 将转录结果导出为字幕或歌词文件

## 用户痛点
- 原生 Whisper 转写速度慢，长音频等待时间长
- 模型推理占用较高显存或内存，硬件门槛高
- 批量处理大量音频时效率不足
- 缺少词级时间戳与静音过滤等实用功能
- 部署时需额外处理 FFmpeg、CUDA 与 cuDNN 依赖

## 设计理念
- 以 CTranslate2 实现高效 Transformer 推理
- 优先降低内存占用并支持 8 位量化
- 同时支持 CPU 与 NVIDIA GPU 执行
- 保持与 Whisper 模型及生态兼容

## 类似软件
- openai/whisper
- whisper.cpp
- WhisperX
- whisper-ctranslate2
- transformers
- whisper-standalone-win
- speaches
