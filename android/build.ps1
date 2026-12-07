param(
    [Parameter(Mandatory)][string]$Sdk,
    [Parameter(Mandatory)][string]$Jdk,
    [Parameter(Mandatory)][string]$LlamaSource,
    [Parameter(Mandatory)][string]$Keystore
)
$ErrorActionPreference = 'Stop'
function Invoke-Checked($Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE) { throw "构建工具失败 ($LASTEXITCODE) $Program" }
}
$app = Split-Path -Parent $PSScriptRoot
$Sdk = (Resolve-Path -LiteralPath $Sdk).Path
$Jdk = (Resolve-Path -LiteralPath $Jdk).Path
$LlamaSource = (Resolve-Path -LiteralPath $LlamaSource).Path
$Keystore = (Resolve-Path -LiteralPath $Keystore).Path
$env:JAVA_HOME = $Jdk
$env:Path = "$Jdk\bin;$env:Path"
$cmake = Join-Path $Sdk 'cmake\3.22.1\bin\cmake.exe'
$ninja = Join-Path $Sdk 'cmake\3.22.1\bin\ninja.exe'
$toolchain = Join-Path $Sdk 'ndk\28.2.13676358\build\cmake\android.toolchain.cmake'
$androidJar = Join-Path $Sdk 'platforms\android-35\android.jar'
$tools = Join-Path $Sdk 'build-tools\35.0.0'
$work = (New-Item -Force -ItemType Directory (Join-Path $app '.build\apk')).FullName
$out = (New-Item -Force -ItemType Directory (Join-Path $app 'dist\Android')).FullName
$native = Join-Path $work 'native'
$classes = (New-Item -Force -ItemType Directory (Join-Path $work 'classes')).FullName
$assets = (New-Item -Force -ItemType Directory (Join-Path $work 'assets')).FullName
Copy-Item -LiteralPath (Join-Path $app 'prompt.txt') -Destination $assets
Copy-Item -LiteralPath (Join-Path $LlamaSource 'LICENSE') -Destination (Join-Path $assets 'LICENSE-llama.cpp.txt')
Invoke-Checked $cmake @('-S', $PSScriptRoot, '-B', $native, '-G', 'Ninja',
    "-DCMAKE_MAKE_PROGRAM=$ninja", "-DCMAKE_TOOLCHAIN_FILE=$toolchain", "-DLLAMA_SOURCE=$LlamaSource",
    '-DANDROID_ABI=arm64-v8a', '-DANDROID_PLATFORM=android-26',
    '-DANDROID_STL=c++_static', '-DCMAKE_BUILD_TYPE=Release')
Invoke-Checked $cmake @('--build', $native, '--target', 'qihuang', '--parallel', '8')
$java = Join-Path $PSScriptRoot 'src\org\qihuang\translate\MainActivity.java'
Invoke-Checked (Join-Path $Jdk 'bin\javac.exe') @('--release','8','-encoding','UTF-8',
    '-classpath',$androidJar,'-d',$classes,$java)
$bytecode = @(Get-ChildItem -LiteralPath $classes -Recurse -Filter '*.class' | Select-Object -ExpandProperty FullName)
$dex = (New-Item -Force -ItemType Directory (Join-Path $work 'dex')).FullName
Invoke-Checked (Join-Path $tools 'd8.bat') (@('--lib',$androidJar,'--min-api','26','--output',$dex) + $bytecode)
$baseApk = Join-Path $work 'base.apk'
Invoke-Checked (Join-Path $tools 'aapt2.exe') @('link', '-I', $androidJar, '--manifest',
    (Join-Path $PSScriptRoot 'AndroidManifest.xml'), '-A', $assets, '-o', $baseApk)
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [System.IO.Compression.ZipFile]::Open($baseApk, 'Update')
try {
    [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,
        (Join-Path $dex 'classes.dex'), 'classes.dex') | Out-Null
    [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,
        (Join-Path $native 'libqihuang.so'), 'lib/arm64-v8a/libqihuang.so') | Out-Null
}
finally { $archive.Dispose() }
$aligned = Join-Path $work 'aligned.apk'
Invoke-Checked (Join-Path $tools 'zipalign.exe') @('-P','16','-f','4',$baseApk,$aligned)
if (-not $env:QIHUANG_KEYSTORE_PASSWORD) { throw '请设置本次构建的签名密码环境变量。' }
$apk = Join-Path $out 'DianMed-Android-arm64.apk'
Invoke-Checked (Join-Path $tools 'apksigner.bat') @('sign','--ks',$Keystore,'--ks-pass',
    'env:QIHUANG_KEYSTORE_PASSWORD','--v4-signing-enabled','false','--out',$apk,$aligned)
Invoke-Checked (Join-Path $tools 'apksigner.bat') @('verify','--verbose',$apk)
Get-Item -LiteralPath $apk
