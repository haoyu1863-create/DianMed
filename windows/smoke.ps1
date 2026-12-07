$ErrorActionPreference = 'Stop'
$app = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $app 'dist\Windows\runtime'
$model = Join-Path $app 'dist\models\TCM-Hy-MT2-1.8B-Q4_K_M.gguf'
$work = (New-Item -Force -ItemType Directory (Join-Path $app '.build')).FullName
$listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
$listener.Start()
$port = $listener.LocalEndpoint.Port
$listener.Stop()
$api = "http://127.0.0.1:$port"
$key = [Guid]::NewGuid().ToString('N')
$headers = @{ Authorization = "Bearer $key" }
$options = @('-m', ('"' + $model + '"'), '--host', '127.0.0.1', '--port', "$port", '--api-key', $key,
    '-c', '8192', '-np', '1', '--n-gpu-layers', '0', '--jinja', '--no-context-shift', '--no-ui', '-t', '8')
$settings = @{
    FilePath = (Join-Path $runtime 'llama-server.exe'); ArgumentList = $options; WorkingDirectory = $runtime
    PassThru = $true; WindowStyle = 'Hidden'; RedirectStandardError = (Join-Path $work 'win-smoke-stderr.log')
}
$engine = Start-Process @settings
try {
    $healthy = $false
    for ($i = 0; $i -lt 90; $i++) {
        if ($engine.HasExited) { throw 'llama-server did not start. See .build/win-smoke-stderr.log.' }
        try {
            $health = Invoke-RestMethod "$api/health" -NoProxy -Headers $headers -TimeoutSec 3
            $healthy = $health.status -eq 'ok'
        } catch { }
        if ($healthy) { break }
        Start-Sleep -Milliseconds 500
    }
    if (!$healthy) { throw 'Health check timed out.' }
    $instruction = (Get-Content (Join-Path $app 'prompt.txt') -Encoding UTF8 -Raw).Trim()
    $results = foreach ($source in @('阴阳者，天地之道也。', '夫四時陰陽者，萬物之根本也。所以聖人春夏養陽，秋冬養陰。')) {
        $prompt = $instruction + [char]10 + [char]10 + $source
        $messages = @(@{ role = 'user'; content = $prompt })
        $settings = @{ messages = $messages; max_tokens = 1536; temperature = 0; repeat_penalty = 1.05; stream = $false }
        $body = [System.Text.Encoding]::UTF8.GetBytes(($settings | ConvertTo-Json -Depth 5 -Compress))
        $request = @{
            Uri = "$api/v1/chat/completions"; NoProxy = $true; Headers = $headers; Method = 'Post'
            ContentType = 'application/json; charset=utf-8'; Body = $body; TimeoutSec = 120
        }
        $reply = Invoke-RestMethod @request
        $choice = $reply.choices[0]
        if ($choice.finish_reason -ne 'stop' -or $choice.message.content -notmatch '[A-Za-z]{3}') {
            throw "Unexpected completion for: $source"
        }
        [pscustomobject]@{ source = $source; translation = $choice.message.content; finish = $choice.finish_reason; usage = $reply.usage }
    }
    $results | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 (Join-Path $work 'windows-smoke.json')
    $results | Format-List
} finally { if (!$engine.HasExited) { Stop-Process -Id $engine.Id } }
