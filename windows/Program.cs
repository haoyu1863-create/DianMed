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
[assembly: AssemblyFileVersion("0.2.0.0")]

internal sealed class Translator : Form
{
    private const string ModelName = "TCM-Hy-MT2-1.8B-Q4_K_M.gguf";
    private static readonly Color Paper = Color.FromArgb(234, 240, 246);
    private static readonly Color Ink = Color.FromArgb(25, 54, 85);
    private static readonly Color Blue = Color.FromArgb(36, 89, 145);
    private readonly string directory = AppDomain.CurrentDomain.BaseDirectory;
    private readonly TextBox source = Editor(false);
    private readonly TextBox result = Editor(true);
    private readonly Label status = new Label();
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
        MinimumSize = new Size(740, 490);
        Size = new Size(1070, 690);
        var layout = new TableLayoutPanel { Dock = DockStyle.Fill, RowCount = 3, ColumnCount = 2, Padding = new Padding(22, 0, 22, 16) };
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 96));
        layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 66));
        Controls.Add(layout);
        var header = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 3, Margin = new Padding(6,0,6,0) };
        header.RowStyles.Add(new RowStyle(SizeType.Percent,100));
        header.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 55));
        header.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        header.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        var mark = new Panel { Dock = DockStyle.Fill, Margin = new Padding(0,0,12,22), BackColor = Blue };
        mark.Paint += delegate(object sender, PaintEventArgs e) {
            int w=mark.ClientSize.Width, h=mark.ClientSize.Height;
            using(var pen=new Pen(Color.White,2)) {
                e.Graphics.DrawRectangle(pen,w/4,h/3,w/2,h/2);
                e.Graphics.DrawLine(pen,w/4+5,h/3,w/4+5,h*5/6);
                e.Graphics.DrawLine(pen,w/2,h/2,3*w/4-3,h/2);
                e.Graphics.DrawLine(pen,w/2,h/2+5,3*w/4-3,h/2+5);
            }
        };
        header.Controls.Add(mark,0,0);
        var title = new FlowLayoutPanel { Dock=DockStyle.Fill, FlowDirection=FlowDirection.TopDown, WrapContents=false, Padding=new Padding(0,11,0,0) };
        title.Controls.Add(new Label { Text="典医译  DianMed", Font=new Font("Microsoft YaHei UI",19,FontStyle.Bold), AutoSize=true });
        title.Controls.Add(new Label { Text="中医古籍英译    本机离线运行", AutoSize=true, ForeColor=Blue, Margin=new Padding(5,3,0,0) });
        header.Controls.Add(title,1,0);
        select.Anchor=AnchorStyles.Right;
        header.Controls.Add(select,2,0);
        layout.Controls.Add(header,0,0);
        layout.SetColumnSpan(header,2);
        var paste = Action("粘贴");
        var copy = Action("复制译文");
        var example = Action("试读《素问》");
        example.Click += delegate { if(source.TextLength==0) source.Text="阴平阳秘，精神乃治。阴阳离决，精气乃绝。"; source.Focus(); source.SelectionStart=source.TextLength; };
        paste.Click += delegate { if (Clipboard.ContainsText()) source.Paste(); };
        copy.Enabled=false;
        copy.Click += delegate { if (result.TextLength>0) { Clipboard.SetText(result.Text);status.Text="译文已复制"; } };
        result.TextChanged += delegate { copy.Enabled=result.TextLength>0; };
        layout.Controls.Add(Pane("古籍原文",source,example,paste),0,1);
        layout.Controls.Add(Pane("英文译文",result,copy),1,1);
        var actions = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount=4, Padding=new Padding(3,9,0,0) };
        foreach(var size in new[]{SizeType.AutoSize,SizeType.AutoSize,SizeType.Percent,SizeType.AutoSize}) actions.ColumnStyles.Add(new ColumnStyle(size,100));
        translate.BackColor=Blue; translate.ForeColor=Color.White; translate.MinimumSize=new Size(130,42);
        stop.Enabled=false;
        status.AutoSize=false;status.Dock=DockStyle.Fill;status.TextAlign=ContentAlignment.MiddleLeft;status.Margin=new Padding(8,0,2,0);
        var count=new Label {AutoSize=true,Anchor=AnchorStyles.Right,Text="0 / 1,500",ForeColor=Blue};
        source.TextChanged += delegate { int n=source.Text.Trim().Length; count.Text=n.ToString("N0")+" / 1,500"; count.ForeColor=n>1500?Color.Firebrick:Blue; example.Visible=source.TextLength==0;result.Clear(); };
        actions.Controls.AddRange(new Control[]{translate,stop,status,count});
        layout.Controls.Add(actions,0,2);layout.SetColumnSpan(actions,2);
        KeyPreview=true;
        KeyDown += delegate(object sender,KeyEventArgs e){if(e.Control && e.KeyCode==Keys.Enter){e.SuppressKeyPress=true;translate.PerformClick();}};
        source.AccessibleName="古籍原文";result.AccessibleName="英文译文";
        translate.AccessibleDescription="Ctrl + Enter";
        translate.EnabledChanged += delegate {source.ReadOnly=!translate.Enabled;paste.Enabled=translate.Enabled;example.Enabled=translate.Enabled;};

        modelPath = Path.Combine(directory, "models", ModelName);
        if (!File.Exists(modelPath)) modelPath = Path.Combine(directory, ModelName);
        if (!File.Exists(modelPath))
        {
            string shared = Path.Combine(directory, "..", "models", ModelName);
            if (File.Exists(shared)) modelPath = Path.GetFullPath(shared);
        }
        status.Text = File.Exists(modelPath) ? "模型就绪    Ctrl + Enter 翻译" : "首次使用，请在右上角选择 GGUF 模型。";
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
        return new TextBox { Dock = DockStyle.Fill, Multiline = true, ReadOnly = readOnly, BorderStyle=BorderStyle.None, Font=readOnly?new Font("Georgia",14):new Font("SimSun",16), ScrollBars = ScrollBars.Vertical, BackColor = Color.White, ForeColor = Ink };
    }

    private static Button Action(string label)
    {
        var b=new Button { Text=label, AutoSize=true, Anchor=AnchorStyles.None, MinimumSize=new Size(62,38), FlatStyle=FlatStyle.Flat, ForeColor=Blue, BackColor=Color.FromArgb(224,235,247), Margin=new Padding(3,1,5,1), Padding=new Padding(6,0,6,0) };
        b.FlatAppearance.BorderSize=0;
        return b;
    }

    private static Control Pane(string label, TextBox editor, params Button[] buttons)
    {
        var pane=new TableLayoutPanel {Dock=DockStyle.Fill,ColumnCount=2,RowCount=3,Margin=new Padding(6,0,6,0),Padding=new Padding(16,8,12,14),BackColor=Color.White};
        pane.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
        pane.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        pane.RowStyles.Add(new RowStyle(SizeType.Absolute,54));
        pane.RowStyles.Add(new RowStyle(SizeType.Absolute,16));
        pane.RowStyles.Add(new RowStyle(SizeType.Percent,100));
        pane.Controls.Add(new Label {Text=label,Font=new Font("Microsoft YaHei UI",11,FontStyle.Bold),Dock=DockStyle.Fill,TextAlign=ContentAlignment.MiddleLeft},0,0);
        var row=new FlowLayoutPanel {AutoSize=true,WrapContents=false,Anchor=AnchorStyles.Right,Margin=Padding.Empty};
        row.Controls.AddRange(buttons);pane.Controls.Add(row,1,0);
        var rule=new Panel {Dock=DockStyle.Top,Height=2,BackColor=Paper};
        pane.Controls.Add(rule,0,1);pane.SetColumnSpan(rule,2);
        var hint = new Label { Font=new Font("Microsoft YaHei UI",10), Text=editor.ReadOnly?"译文将在此显示，可选取文字复制。":"输入古籍原文，或试读《素问》。", Dock=DockStyle.Top, Height=60, BackColor=Color.White, ForeColor=Color.FromArgb(81,101,122), Cursor=Cursors.IBeam, AccessibleRole=AccessibleRole.StaticText };
        hint.MouseDown+=delegate { editor.Focus(); };
        editor.Controls.Add(hint);
        editor.TextChanged+=delegate { hint.Visible=editor.TextLength==0&&!editor.Focused; };
        editor.Enter+=delegate{rule.BackColor=Blue;hint.Visible=false;};
        editor.Leave+=delegate{rule.BackColor=Paper;hint.Visible=editor.TextLength==0;};
        pane.Controls.Add(editor,0,2);pane.SetColumnSpan(editor,2);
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
