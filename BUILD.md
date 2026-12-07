# DianMed 构建

项目的推理运行时固定为 [llama.cpp b13043](https://github.com/ggml-org/llama.cpp/releases/tag/b13043)，提交 `6606b17dd`。以下命令从项目目录通过 PowerShell 7 执行。

## Windows

将该版本的 Windows CPU x64 发行包解压到一个目录，确保 `llama-server.exe` 与同一发行包的动态链接库位于一起。构建使用 .NET Framework 自带的 C# 编译器。

```powershell
.\windows\build.ps1 -Runtime C:\tools\llama-b13043-win
```

输出在 `dist/Windows`。将共用 GGUF 放在 `dist/models` 即可使用本地模型运行端到端推理测试。

```powershell
.\windows\smoke.ps1
```

测试通过时写出 `.build/windows-smoke.json`。Windows ZIP 打包时保留 `runtime` 子目录、运行时许可证和使用说明。

## Android

所需工具为 JDK 17、Android SDK Platform 35、Build Tools 35.0.0、NDK 28.2.13676358 和 CMake 3.22.1。解压同版本的 llama.cpp 源码。原生构建工具在含中文的 Windows 路径下可能失败，遇到该错误时使用纯英文的构建路径。

使用自己的 Android 签名密钥并在当前进程中设置 `QIHUANG_KEYSTORE_PASSWORD`。

```powershell
$params = @{
    Sdk = 'C:\tools\android-sdk'
    Jdk = 'C:\tools\jdk-17'
    LlamaSource = 'C:\tools\llama.cpp-b13043'
    Keystore = 'C:\keys\dianmed.p12'
}
.\android\build.ps1 @params
```

输出 `dist/Android/DianMed-Android-arm64.apk`，构建脚本会调用 `apksigner verify`。替换签名证书会影响现有安装的升级兼容性。

## 权重导出

以下路径指向已经完成训练的本地 Hugging Face 检查点，以及 llama.cpp 对应版本的工具。转换环境采用 Python 3.12、PyTorch 2.9.1 和 Transformers 5.6.2。

```powershell
python "$llamaSource/convert_hf_to_gguf.py" $checkpoint --outfile focused-bf16.gguf --outtype bf16
& "$llamaWin/llama-quantize.exe" focused-bf16.gguf TCM-Hy-MT2-1.8B-Q4_K_M.gguf Q4_K_M
$env:PYTHONPATH = "$llamaSource/gguf-py"
python -m gguf.scripts.gguf_set_metadata --force TCM-Hy-MT2-1.8B-Q4_K_M.gguf tokenizer.ggml.eos_token_id 120020
```

最后一步将 GGUF 的结束标记设置为微调检查点 `generation_config.json` 使用的 EOS。此参数适用于当前 DianMed 权重。
