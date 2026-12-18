# Shortcast
- URL: https://github.com/mutonby/shortcast
- Added: 2026-12-18 03:33:48
- Tags: Video Editing, On-device AI, Open Source, Short Video, Auto Captioning
- Categories: Text Input & Writing, System & Automation, Media & Creativity
- Platform: Mac

## TL;DR
把长视频在Mac本地自动切成竖屏短片，生成三平台文案并排期发布

## 应用场景
- 从播客或访谈长视频中自动剪出多条爆款短片
- 把直播录像快速拆解成可发布的竖屏内容
- 为已有的竖屏短视频自动撰写TikTok、Reels、YouTube文案
- 一次审核后把多条短片按每天一条排期发布
- 对隐私敏感、不便上传云端的素材做本地剪辑与字幕处理
- 用样例文案训练模型匹配个人写作风格

## 用户痛点
- 从数小时长视频里手动挑高光片段极耗时
- 云端AI剪辑需要上传原片，隐私与版权风险高
- 同一段内容要分别适配TikTok、Instagram、YouTube三种文案风格
- 横屏素材转竖屏需逐帧跟踪人脸构图，人工操作繁琐
- 多平台发布与跨天排期需要反复手动上传
- 配置Python、Electron等杂乱运行环境门槛高

## 设计理念
- 全本地设备端推理，处理过程不上传云端
- 单一模型一次读完整稿完成选段与全部文案
- 按平台调性定制文案与标签
- 原生Swift实现，不依赖Python或Electron
- 先人工审核再发布，可自行排期

## 类似软件
- Opus Clip
- Descript
- CapCut
- Submagic
- Vizard
- Klap
- Riverside
