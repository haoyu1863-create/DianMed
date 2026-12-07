param([Parameter(Mandatory)][string]$Runtime)
$ErrorActionPreference = 'Stop'
$app = Split-Path -Parent $PSScriptRoot
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$output = New-Item -Force -ItemType Directory (Join-Path $app 'dist\Windows')
$engine = New-Item -Force -ItemType Directory (Join-Path $output.FullName runtime)
$upstream = (Resolve-Path -LiteralPath $Runtime).Path
$files = @('llama-server.exe', 'llama-server-impl.dll', 'llama-common.dll',
    'llama.dll', 'mtmd.dll', 'ggml.dll', 'ggml-base.dll', 'libomp.dll', 'LICENSE-LLVM-OpenMP')
foreach ($file in $files) {
    Copy-Item -LiteralPath (Join-Path $upstream $file) -Destination $engine.FullName
}
Copy-Item -Path (Join-Path $upstream 'ggml-cpu-*.dll') -Destination $engine.FullName
$exe = Join-Path $output.FullName 'DianMed.exe'
$arguments = @('/nologo', '/target:winexe', "/out:$exe", '/platform:x64', '/codepage:65001',
    '/reference:System.Net.Http.dll', '/reference:System.Web.Extensions.dll',
    '/reference:System.Windows.Forms.dll', '/reference:System.Drawing.dll',
    "/resource:$(Join-Path $app 'prompt.txt'),prompt.txt", (Join-Path $PSScriptRoot 'Program.cs'))
& $compiler @arguments
if ($LASTEXITCODE) { throw 'Windows 编译失败。' }
Get-Item -LiteralPath $exe
