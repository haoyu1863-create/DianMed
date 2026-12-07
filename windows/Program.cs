using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

[assembly: AssemblyTitle("典医译 / DianMed")]
[assembly: AssemblyProduct("DianMed")]
[assembly: AssemblyDescription("中医古籍离线翻译")]
[assembly: AssemblyFileVersion("0.1.1.0")]

internal sealed class Translator : Form
{
    private const string ModelName = "TCM-Hy-MT2-1.8B-Q4_K_M.gguf";
    private static readonly Color Paper = Color.FromArgb(245, 247, 244);
    private static readonly Color Ink = Color.FromArgb(28, 47, 43);
    private static readonly Color Green = Color.FromArgb(23, 95, 77);
    private readonly string directory = AppDomain.CurrentDomain.BaseDirectory;
    private readonly TextBox source = Editor(false);
    private readonly TextBox result = Editor(true);
    private readonly Label status = new Label { AutoSize = true, Margin = new Padding(5, 11, 4, 3) };
    private readonly Button translate = Action("翻译");
    private readonly Button stop = Action("停止");
    private readonly Button select = Action("选择模型");
    private readonly HttpClient http = new HttpClient(new HttpClientHandler { UseProxy = false });
    private readonly JavaScriptSerializer json = new JavaScriptSerializer();
    private readonly string instruction;
    private string modelPath;
    private Process engine;
    private string endpoint;
    private string key;
    private CancellationTokenSource current;

    [STAThread]
    private static void Main()
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new Translator());
    }

    private Translator()
    {
        using (var reader = new StreamReader(Assembly.GetExecutingAssembly()
                   .GetManifestResourceStream("prompt.txt"), Encoding.UTF8))
            instruction = reader.ReadToEnd().Trim();

        http.Timeout = Timeout.InfiniteTimeSpan;
        Text = "典医译 / DianMed · 中医古籍离线翻译";
        BackColor = Paper;
        ForeColor = Ink;
        Font = new Font("Microsoft YaHei UI", 10);
        StartPosition = FormStartPosition.CenterScreen;
        MinimumSize = new Size(630, 450);
        Size = new Size(1010, 650);

        var layout = new TableLayoutPanel { Dock = DockStyle.Fill, RowCount = 3, ColumnCount = 2, Padding = new Padding(23, 19, 23, 15) };
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 72));
        layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 48));
        Controls.Add(layout);

        var heading = new Label { Text = "典医译 / DianMed", Font = new Font(Font.FontFamily, 24, FontStyle.Bold), AutoSize = true, Location = new Point(2, 0) };
        var subheading = new Label { Text = "中医古籍 · 中文 → 英文 · 离线", Location = new Point(6, 47), AutoSize = true, ForeColor = Green };
        var header = new Panel { Dock = DockStyle.Fill };
        header.Controls.Add(heading);
        header.Controls.Add(subheading);
        layout.Controls.Add(header, 0, 0);
        layout.SetColumnSpan(header, 2);

        var paste = Action("粘贴");
        paste.Click += delegate { if (Clipboard.ContainsText()) source.Paste(); };
        var copy = Action("复制");
        copy.Click += delegate { if (result.Text.Length > 0) Clipboard.SetText(result.Text); };
        layout.Controls.Add(Pane("中文原文", source, paste), 0, 1);
        layout.Controls.Add(Pane("英文译文", result, copy), 1, 1);

        var actions = new FlowLayoutPanel { Dock = DockStyle.Fill, WrapContents = false, Padding = new Padding(0, 5, 0, 0) };
        translate.BackColor = Green;
        translate.ForeColor = Color.White;
        translate.FlatStyle = FlatStyle.Flat;
        translate.FlatAppearance.BorderSize = 0;
        stop.Enabled = false;
        actions.Controls.AddRange(new Control[] { translate, stop, select, status });
        layout.Controls.Add(actions, 0, 2);
        layout.SetColumnSpan(actions, 2);

        modelPath = Path.Combine(directory, "models", ModelName);
        if (!File.Exists(modelPath)) modelPath = Path.Combine(directory, ModelName);
        if (!File.Exists(modelPath))
        {
            string shared = Path.Combine(directory, "..", "models", ModelName);
            if (File.Exists(shared)) modelPath = Path.GetFullPath(shared);
        }
        status.Text = File.Exists(modelPath) ? "模型已找到。每段最多 1,500 字符。" : "请先选择训练模型的 GGUF 文件。";
        translate.Click += async delegate { await Translate(); };
        stop.Click += delegate { if (current != null) current.Cancel(); StopEngine(); };
        select.Click += delegate
        {
            using (var dialog = new OpenFileDialog { Title = "选择中医翻译模型", Filter = "GGUF 模型 (*.gguf)|*.gguf" })
                if (dialog.ShowDialog(this) == DialogResult.OK)
                {
                    StopEngine();
                    modelPath = dialog.FileName;
                    status.Text = "已选择 " + Path.GetFileName(modelPath);
                }
        };
        FormClosing += delegate { if (current != null) current.Cancel(); StopEngine(); };
    }

    private static TextBox Editor(bool readOnly)
    {
        return new TextBox { Dock = DockStyle.Fill, Multiline = true, ReadOnly = readOnly, ScrollBars = ScrollBars.Vertical, BackColor = Color.White, ForeColor = Ink };
    }

    private static Button Action(string label)
    {
        return new Button { Text = label, AutoSize = true, Height = 33, MinimumSize = new Size(64, 31), Margin = new Padding(3, 1, 6, 1) };
    }

    private static Control Pane(string label, TextBox editor, Button action)
    {
        var pane = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 2, Margin = new Padding(3, 4, 8, 5) };
        pane.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        pane.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        pane.RowStyles.Add(new RowStyle(SizeType.Absolute, 39));
        pane.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        pane.Controls.Add(new Label { Text = label, Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleLeft }, 0, 0);
        pane.Controls.Add(action, 1, 0);
        pane.Controls.Add(editor, 0, 1);
        pane.SetColumnSpan(editor, 2);
        return pane;
    }

    private async Task Translate()
    {
        string input = source.Text.Trim();
        if (input.Length == 0) { status.Text = "请粘贴或输入中文原文。"; return; }
        if (input.Length > 1500) { status.Text = "请按段落拆分，每段最多 1,500 字符。"; return; }
        if (!File.Exists(modelPath)) { status.Text = "请先选择 GGUF 模型文件。"; return; }
        if (input.Contains("<｜hy_")) { status.Text = "原文中包含模型保留标记，请删除后重试。"; return; }
        translate.Enabled = select.Enabled = false;
        stop.Enabled = true;
        result.Clear();
        current = new CancellationTokenSource();
        var cancellation = current.Token;
        try
        {
            status.Text = "正在打开本地模型…";
            await StartEngine(cancellation);
            status.Text = "正在翻译…";
            var body = new
            {
                messages = new[] { new { role = "user", content = instruction + "\n\n" + input } },
                stream = false, temperature = 0, max_tokens = 1536, repeat_penalty = 1.05
            };
            using (var request = Request(HttpMethod.Post, "/v1/chat/completions"))
            {
                request.Content = new StringContent(json.Serialize(body), Encoding.UTF8, "application/json");
                using (var response = await http.SendAsync(request, cancellation))
                {
                    response.EnsureSuccessStatusCode();
                    var payload = json.Deserialize<Dictionary<string, object>>(await response.Content.ReadAsStringAsync());
                    var choice = (Dictionary<string, object>)((System.Collections.IList)payload["choices"])[0];
                    var message = (Dictionary<string, object>)choice["message"];
                    result.Text = Convert.ToString(message["content"]).Trim().Replace("\r\n", "\n").Replace("\n", "\r\n");
                    status.Text = Convert.ToString(choice["finish_reason"]) == "length"
                        ? "译文达到长度上限，请拆分原文。" : (result.Text.Length == 0 ? "模型未生成译文。" : "翻译完成");
                }
            }
        }
        catch (Exception error)
        {
            if (!IsDisposed)
                status.Text = cancellation.IsCancellationRequested ? "已停止" :
                    (error is HttpRequestException ? "推理服务返回错误，请检查模型文件或缩短原文。" : error.Message);
        }
        finally
        {
            current.Dispose();
            current = null;
            if (!IsDisposed) { translate.Enabled = select.Enabled = true; stop.Enabled = false; }
        }
    }

    private HttpRequestMessage Request(HttpMethod method, string path)
    {
        var request = new HttpRequestMessage(method, endpoint + path);
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
        return request;
    }

    private async Task StartEngine(CancellationToken cancellation)
    {
        if (engine != null && !engine.HasExited) return;
        StopEngine();
        string executable = Path.Combine(directory, "runtime", "llama-server.exe");
        if (!File.Exists(executable)) throw new InvalidOperationException("未找到 Windows 推理运行时，请完整解压软件。");
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        endpoint = "http://127.0.0.1:" + port;
        key = Guid.NewGuid().ToString("N");
        var settings = new ProcessStartInfo(executable)
        {
            WorkingDirectory = Path.GetDirectoryName(executable), UseShellExecute = false, CreateNoWindow = true,
            Arguments = "-m \"" + modelPath + "\" --host 127.0.0.1 --port " + port +
                " --api-key " + key + " -c 8192 -np 1 --n-gpu-layers 0 --jinja --no-context-shift --no-ui" +
                " -t " + Math.Max(2, Math.Min(8, Environment.ProcessorCount - 1))
        };
        var started = Process.Start(settings);
        engine = started;
        try
        {
            for (int attempt = 0; attempt < 360; attempt++)
            {
                cancellation.ThrowIfCancellationRequested();
                if (started.HasExited) throw new InvalidOperationException("本地推理运行时未启动。请检查模型或处理器兼容性。");
                try
                {
                    using (var probe = Request(HttpMethod.Get, "/health"))
                    using (var response = await http.SendAsync(probe, cancellation))
                        if (response.IsSuccessStatusCode) return;
                }
                catch (HttpRequestException) { }
                await Task.Delay(500, cancellation);
            }
            throw new TimeoutException("加载模型超时。");
        }
        catch
        {
            StopEngine();
            throw;
        }
    }

    private void StopEngine()
    {
        var running = engine;
        engine = null;
        if (running == null) return;
        try { if (!running.HasExited) running.Kill(); }
        catch (InvalidOperationException) { }
        finally { running.Dispose(); }
    }
}
