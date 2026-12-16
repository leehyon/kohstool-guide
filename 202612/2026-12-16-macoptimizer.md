# MacOptimizer
- URL: https://github.com/ddlmanus/MacOptimizer
- Added: 2026-12-16 14:22:14
- Tags: macOS, System Optimization, Disk Cleanup, App Uninstaller, Open Source
- Categories: File Management, System & Automation
- Platform: Mac

## TL;DR
面向 macOS 13+ 的开源系统优化工具，以 SwiftUI 构建八大模块：系统监控、应用卸载与残留清理、垃圾清理、启动项管理、大文件查找、废纸篓管理、深度清理与文件浏览

## 应用场景
- 卸载应用时一并清除偏好设置、缓存、容器、启动代理等残留文件
- 磁盘空间告急时扫描主目录，快速定位并删除大文件
- 清理系统缓存、浏览器缓存与日志，释放存储空间
- 在控制台实时查看 CPU、内存、磁盘占用并终止异常进程
- 管理开机启动项与一键释放内存，提升系统响应速度
- 扫描已卸载应用遗留的孤立文件并安全清理
- 浏览磁盘目录、显示隐藏文件，并从当前目录一键打开终端

## 用户痛点
- 直接把 App 拖入废纸篓后，偏好设置、Application Support、容器等残留文件仍散落各处，需逐个目录手动查找
- 系统信息分散在活动监视器、终端命令与多个小工具中，查看资源占用和处理进程需要来回切换
- 想清理缓存却不知道哪些文件可删、哪些属于系统关键文件，担心误删导致应用异常
- 磁盘空间不足时难以快速找出真正占用空间的大文件及其位置
- 缺少本地化、免费且开源的轻量系统优化工具，商业清理软件往往价格昂贵或界面复杂
- 手动 rm 删除文件无法恢复，缺乏先回收再确认的安全缓冲机制

## 设计理念
- 模块化功能分区，八大核心模块一一对应独立任务
- 安全优先：默认移至废纸篓，自动排除 Apple 系统文件
- 原生 SwiftUI 实现，轻量无冗余依赖
- 中英双语本地化且偏好持久化

## 类似软件
- CleanMyMac X
- AppCleaner
- Pearcleaner
- OnyX
- DaisyDisk
- Sensei
- TrashMe
