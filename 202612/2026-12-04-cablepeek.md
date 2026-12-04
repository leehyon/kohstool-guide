# cablepeek
- URL: https://github.com/diegobruegger-prog/cablepeek
- Added: 2026-12-04 02:12:09
- Tags: USB-C, Menu Bar App, Hardware Diagnostics, Open Source, macOS Utility
- Categories: File Management, System & Automation
- Platform: Mac

## TL;DR
插入 USB-C 线缆、硬盘或充电器时，在屏幕边缘对应接口旁显示协商链路速度或充电功率，停留四秒，悬停可复看并弹出磁盘

## 应用场景
- 插入线缆后快速判断这根线是 USB 2 还是 10 Gb/s
- 确认充电器实际输出功率，以及线缆是否限制了功率
- 识别 SD 卡插槽当前的总线模式与理论上限速度
- 查看扩展坞或 Hub 后面每个设备各自协商的速度
- 在桌面 Mac 主屏边缘定位正在使用的接口位置
- 不打开系统信息就安全弹出外接磁盘

## 用户痛点
- 系统不直接告诉你这根线缆实际跑多快，只能靠拷贝大文件试出来
- 充电变慢时难以分辨是充电器不够还是线缆芯片限制了功率
- 接口很多时不知道哪个口插了设备、对应哪个物理位置
- 扩展坞背后多级连接的速度瓶颈难以排查
- 查看接口信息需要层层点开系统信息，操作繁琐
- 弹出外接磁盘通常要切到访达或桌面图标

## 设计理念
- 就近显示：信息出现在对应接口的屏幕边缘位置
- 短暂出现、按需复看，不长期占用界面
- 完全本地读取 IORegistry，不上传数据
- 只做小幅提示，不做重型系统监控面板
- 自动更新带签名校验，其他无网络行为

## 类似软件
- WhatCable
- iStat Menus
- Stats
- coconutBattery
- macOS 系统信息
- USB Device Tree Viewer
