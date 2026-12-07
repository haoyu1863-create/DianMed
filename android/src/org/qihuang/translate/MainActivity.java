package org.qihuang.translate;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.system.Os;
import android.view.Gravity;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public final class MainActivity extends Activity {
    private static final int GREEN = 0xff175f4d;
    private static final int INK = 0xff1c2f2b;
    private static final int PAPER = 0xfff5f7f4;
    private static final int IMPORT = 10;
    private static final String MODEL = "TCM-Hy-MT2-1.8B-Q4_K_M.gguf";
    private static final String BEGIN = "<｜hy_begin▁of▁sentence｜><｜hy_User｜>";
    private static final String ASSISTANT = "<｜hy_Assistant｜>";

    static { System.loadLibrary("qihuang"); }
    private static native byte[] translate(String modelPath, byte[] prompt, AtomicBoolean cancelled);
    private static native void unload();

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private EditText source;
    private TextView output;
    private TextView status;
    private Button run;
    private Button stop;
    private Button importModel;
    private File model;
    private String instruction;
    private AtomicBoolean cancellation;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        model = new File(getFilesDir(), MODEL);
        try (InputStream input = getAssets().open("prompt.txt")) {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            byte[] buffer = new byte[256];
            for (int read; (read = input.read(buffer)) != -1;) bytes.write(buffer, 0, read);
            instruction = new String(bytes.toByteArray(), StandardCharsets.UTF_8).trim();
        } catch (IOException error) {
            throw new IllegalStateException("Missing translation prompt.", error);
        }

        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(PAPER);
        scroll.setFillViewport(true);
        scroll.setOnApplyWindowInsetsListener((view, insets) -> {
            if (android.os.Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets safe = insets.getInsets(WindowInsets.Type.systemBars()
                        | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                view.setPadding(safe.left, safe.top, safe.right, safe.bottom);
            }
            return insets;
        });
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(dp(20), dp(17), dp(20), dp(26));
        scroll.addView(content);
        setContentView(scroll);

        TextView title = label("典医译 / DianMed", 30, INK);
        title.setTypeface(title.getTypeface(), Typeface.BOLD);
        content.addView(title);
        content.addView(label("中医古籍 · 中文 → 英文 · 离线", 15, GREEN));

        Button paste = button("粘贴");
        content.addView(heading("中文原文", paste, 14));
        source = new EditText(this);
        source.setTextSize(17);
        source.setGravity(Gravity.TOP | Gravity.START);
        source.setMinHeight(dp(136));
        source.setHint("粘贴古籍原文，每段最多 1,500 字符");
        source.setInputType(android.text.InputType.TYPE_CLASS_TEXT | android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        source.setId(1001);
        surface(source);
        content.addView(source, new LinearLayout.LayoutParams(-1, -2));
        paste.setOnClickListener(view -> {
            ClipboardManager clipboard = getSystemService(ClipboardManager.class);
            ClipData entry = clipboard.getPrimaryClip();
            if (entry != null && entry.getItemCount() > 0) {
                CharSequence text = entry.getItemAt(0).getText();
                if (text != null) source.setText(text);
            }
        });

        run = button("翻译");
        run.setBackgroundTintList(android.content.res.ColorStateList.valueOf(GREEN));
        run.setTextColor(Color.WHITE);
        stop = button("停止");
        stop.setEnabled(false);
        importModel = button("导入模型");
        LinearLayout controls = new LinearLayout(this);
        controls.setGravity(Gravity.CENTER_VERTICAL);
        controls.setPadding(0, dp(9), 0, 0);
        controls.addView(run, new LinearLayout.LayoutParams(0, -2, 1));
        controls.addView(stop, new LinearLayout.LayoutParams(-2, -2));
        controls.addView(importModel, new LinearLayout.LayoutParams(-2, -2));
        content.addView(controls);
        status = label(model.isFile() ? "模型已导入。" : "首次使用，请导入配套的 GGUF 模型。", 14, GREEN);
        status.setAccessibilityLiveRegion(android.view.View.ACCESSIBILITY_LIVE_REGION_POLITE);
        content.addView(status);

        Button copy = button("复制");
        content.addView(heading("英文译文", copy, 9));
        output = label("", 17, INK);
        output.setTextIsSelectable(true);
        output.setFreezesText(true);
        output.setId(1002);
        output.setMinHeight(dp(136));
        surface(output);
        content.addView(output, new LinearLayout.LayoutParams(-1, -2));
        copy.setOnClickListener(view -> {
            if (output.length() == 0) return;
            getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("英文译文", output.getText()));
        });

        importModel.setOnClickListener(view -> {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("*/*");
            startActivityForResult(intent, IMPORT);
        });
        run.setOnClickListener(view -> requestTranslation());
        stop.setOnClickListener(view -> {
            if (cancellation != null) cancellation.set(true);
            stop.setEnabled(false);
            status.setText("正在停止…");
        });
    }

    private int dp(int value) {
        return Math.round(getResources().getDisplayMetrics().density * value);
    }

    private TextView label(String text, float size, int color) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTextSize(size);
        view.setTextColor(color);
        return view;
    }

    private Button button(String caption) {
        Button button = new Button(this);
        button.setText(caption);
        button.setAllCaps(false);
        return button;
    }

    private void surface(TextView view) {
        GradientDrawable background = new GradientDrawable();
        background.setColor(Color.WHITE);
        background.setCornerRadius(dp(12));
        background.setStroke(dp(1), 0xffd5dfd8);
        view.setBackground(background);
        view.setPadding(dp(14), dp(13), dp(14), dp(13));
    }

    private LinearLayout heading(String caption, Button action, int margin) {
        LinearLayout row = new LinearLayout(this);
        row.setPadding(0, dp(margin), 0, 0);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.addView(label(caption, 17, INK), new LinearLayout.LayoutParams(0, -2, 1));
        row.addView(action);
        return row;
    }

    private void busy(boolean value, boolean canStop) {
        run.setEnabled(!value);
        importModel.setEnabled(!value);
        stop.setEnabled(value && canStop);
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != IMPORT || result != RESULT_OK || data == null || data.getData() == null) return;
        Uri uri = data.getData();
        busy(true, false);
        status.setText("正在导入模型，约 1 GB…");
        worker.execute(() -> {
            String message;
            File temporary = new File(getFilesDir(), "model-import.tmp");
            try (InputStream input = getContentResolver().openInputStream(uri);
                 FileOutputStream destination = new FileOutputStream(temporary)) {
                if (input == null || input.read() != 'G' || input.read() != 'G' || input.read() != 'U' || input.read() != 'F')
                    throw new IOException("请选择配套的 GGUF 文件。");
                destination.write(new byte[] {'G', 'G', 'U', 'F'});
                byte[] buffer = new byte[1024 * 1024];
                for (int read; (read = input.read(buffer)) != -1;) destination.write(buffer, 0, read);
                destination.getFD().sync();
                unload();
                Os.rename(temporary.getAbsolutePath(), model.getAbsolutePath());
                message = "模型导入完成。";
            } catch (Exception error) {
                temporary.delete();
                message = "导入失败，请检查文件与手机存储空间。";
            }
            String finalMessage = message;
            runOnUiThread(() -> { if (!isDestroyed()) { status.setText(finalMessage); busy(false, false); } });
        });
    }

    private void requestTranslation() {
        String text = source.getText().toString().trim();
        if (text.isEmpty()) { status.setText("请输入中文原文。"); return; }
        if (text.length() > 1500) { status.setText("请按段落拆分，每段最多 1,500 字符。"); return; }
        if (text.contains("<｜hy_")) { status.setText("原文含有模型保留标记，请删除后重试。"); return; }
        if (!model.isFile()) { status.setText("请先导入模型。"); return; }
        AtomicBoolean requestedStop = new AtomicBoolean(false);
        cancellation = requestedStop;
        busy(true, true);
        output.setText("");
        status.setText("正在本机翻译…");
        byte[] prompt = (BEGIN + instruction + "\n\n" + text + ASSISTANT).getBytes(StandardCharsets.UTF_8);
        worker.execute(() -> {
            String rendered = "";
            String message;
            try {
                byte[] reply = translate(model.getAbsolutePath(), prompt, requestedStop);
                if (reply[0] == 2 || requestedStop.get()) {
                    message = "已停止";
                } else {
                    rendered = new String(reply, 1, reply.length - 1, StandardCharsets.UTF_8).trim();
                    message = reply[0] == 1 ? "译文达到长度上限，请拆分原文。"
                            : rendered.isEmpty() ? "模型未生成译文。" : "翻译完成";
                }
            } catch (RuntimeException error) {
                message = requestedStop.get() ? "已停止" : error.getMessage();
            }
            String finalText = rendered;
            String finalStatus = message;
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                output.setText(finalText);
                status.setText(finalStatus);
                cancellation = null;
                busy(false, false);
            });
        });
    }

    @Override protected void onDestroy() {
        if (cancellation != null) cancellation.set(true);
        worker.execute(MainActivity::unload);
        worker.shutdown();
        super.onDestroy();
    }
}
