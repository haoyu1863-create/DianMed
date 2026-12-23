# 典医译 / DianMed

Classical Medicine Translation

典医译是一款中医古籍离线英译软件。Windows 和 Android 共用同一份经过领域微调的 Hy-MT2-1.8B 模型。导入模型后，粘贴中文原文，点击「翻译」，即可复制英文译文。

![Windows 对读界面预览](windows/preview.png)

预览版支持《素问》例句试译、实时字数提示和编辑后清除旧译文。Windows 可按 Ctrl + Enter 翻译。截图由 v0.1.1 的 GGUF 模型生成，例句译法未经人工审校。稳定版下载和研究版分开提供。

[研究权重与实验代码](research/README.md) 包含两份 BF16 全参数检查点、训练配置和配对统计复核脚本。离线应用请使用下方 GGUF。

## 下载与安装

从 [GitHub Releases](https://github.com/haoyu1863-create/DianMed/releases/latest) 下载对应平台的软件和共用的模型。

| 文件 | 用法 |
| --- | --- |
| `DianMed-Windows-x64.zip` | Windows 10/11 x64。完整解压，双击 `DianMed.exe`，点击「选择模型」，打开下载的 GGUF。也可以把 GGUF 放在 EXE 旁边。 |
| `DianMed-Android-arm64.apk` | Android 8.0 及以上、ARM64。安装 APK，打开应用，点击「导入模型」并选择 GGUF。首次导入建议预留至少 3 GB 存储空间。 |
| `TCM-Hy-MT2-1.8B-Q4_K_M.gguf` | 两个平台共用的领域微调权重，约 1.13 GB。 |

每次最多提交 1,500 个字符。Windows 通过本机回环地址调用随包提供的 llama.cpp，安卓应用直接在设备上执行同一推理引擎，并且未申请网络权限。

## 模型来源

DianMed 基于 Tencent Hy-MT2-1.8B。在中医术语与古籍平行语料上进行全参数微调后，进一步用定向语段做监督微调，并基于验证集选择第 200 步检查点。发布的 GGUF 由该检查点量化得到。模型来源、精度、哈希与导出命令见 [模型说明](model-source.txt) 和 [权重导出](BUILD.md#权重导出)。

Windows 已通过简体和繁体的离线推理试用，安卓 APK 已通过构建、签名和包结构检查。安卓真机推理和量化版完整基准仍待验证。

## 源码与许可

构建方法见 [BUILD.md](BUILD.md)。DianMed 软件源码采用 [Apache License 2.0](LICENSE)。模型沿用腾讯的 [Apache 2.0 许可证](licenses/Tencent-Hy-MT2.txt)。第三方组件见 [NOTICE](NOTICE)。

发布包包含软件与量化权重。训练语料、原始电子书、参考译文与 Android 签名密钥保存在本地。


上海科技大学本科生 和codex合作的课程项目 算力有限 原本希望在未来可以加大训练规模 但ai进化快的让我眩晕瘫坐 我觉得这种模型微调领域很快就会被大模型核弹炸平了 
