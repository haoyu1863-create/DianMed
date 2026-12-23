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
    private static final int BLUE = 0xff245991;
    private static final int INK = 0xff193655;
    private static final int PAPER = 0xffeaf0f6;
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
    private Button run, paste, example, copy;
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
        content.setPadding(dp(16), 0, dp(16), dp(26));
        scroll.addView(content);
        setContentView(scroll);

        LinearLayout top = new LinearLayout(this);
        top.setGravity(Gravity.CENTER_VERTICAL);
        TextView mark = label("典", 21, Color.WHITE);
        mark.setGravity(Gravity.CENTER);
        mark.setBackgroundColor(BLUE);
        mark.setTypeface(Typeface.SERIF, Typeface.BOLD);
        LinearLayout.LayoutParams bookmark = new LinearLayout.LayoutParams(dp(38), dp(62));
        bookmark.setMargins(0,0,dp(10),dp(12));
        top.addView(mark, bookmark);
        TextView title = label("典医译  DianMed", 20, INK);
        title.setTypeface(title.getTypeface(), Typeface.BOLD);
        top.addView(title,new LinearLayout.LayoutParams(0,-2,1));
        importModel = button("导入模型");
        top.addView(importModel);
        content.addView(top);
        content.addView(label("中医古籍英译    本机离线运行", 14, BLUE));
        paste = button("粘贴");
        example = button("试读《素问》");
        LinearLayout inputHead = heading("古籍原文", paste, 12);
        inputHead.addView(example,1);
        content.addView(inputHead);
        source = new EditText(this);
        source.setTextSize(19);
        source.setGravity(Gravity.TOP | Gravity.START);
        source.setMinHeight(dp(136));
        source.setHint("在此输入或粘贴古籍原文");
        source.setInputType(android.text.InputType.TYPE_CLASS_TEXT | android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        source.setId(1001);
        surface(source);
        content.addView(source, new LinearLayout.LayoutParams(-1, -2));
        TextView count=label("0 / 1,500", 13, BLUE);
        count.setGravity(Gravity.END);
        count.setPadding(0,dp(5),0,0);
        content.addView(count);
        example.setOnClickListener(v -> {
            if (source.length()==0) source.setText("阴平阳秘，精神乃治。阴阳离决，精气乃绝。");
        });
        paste.setOnClickListener(view -> {
            ClipboardManager clipboard = getSystemService(ClipboardManager.class);
            ClipData entry = clipboard.getPrimaryClip();
            if (entry != null && entry.getItemCount() > 0) {
                CharSequence text = entry.getItemAt(0).getText();
                if (text != null) source.setText(text);
            }
        });

        run = button("翻译");
        run.setBackgroundTintList(android.content.res.ColorStateList.valueOf(BLUE));
        run.setTextColor(Color.WHITE);
        stop = button("停止");
        stop.setEnabled(false);
        LinearLayout controls = new LinearLayout(this);
        controls.setGravity(Gravity.CENTER_VERTICAL);
        controls.setPadding(0, dp(9), 0, 0);
        controls.addView(run, new LinearLayout.LayoutParams(0, -2, 1));
        controls.addView(stop, new LinearLayout.LayoutParams(-2, -2));

        content.addView(controls);
        status = label(model.isFile() ? "模型已导入。" : "首次使用，请导入配套的 GGUF 模型。", 14, BLUE);
        status.setAccessibilityLiveRegion(android.view.View.ACCESSIBILITY_LIVE_REGION_POLITE);
        content.addView(status);

        copy = button("复制译文");
        content.addView(heading("英文译文", copy, 9));
        output = label("", 17, INK);
        output.setTypeface(Typeface.SERIF);
        output.setHint("翻译完成后，长按可选取英文段落");
        output.setTextIsSelectable(true);
        output.setFreezesText(true);
        output.setId(1002);
        output.setMinHeight(dp(136));
        surface(output);
        content.addView(output, new LinearLayout.LayoutParams(-1, -2));
        copy.setEnabled(false);
        source.addTextChangedListener(new android.text.TextWatcher(){
            public void beforeTextChanged(CharSequence x,int start,int length,int after){}
            public void onTextChanged(CharSequence x,int start,int before,int length){}
            public void afterTextChanged(android.text.Editable x){
                int n=x.toString().trim().length();
                count.setText(n+" / 1,500");
                count.setTextColor(n>1500 ? 0xffa2272d : BLUE);
                example.setVisibility(x.length()==0 ? android.view.View.VISIBLE : android.view.View.GONE);
                if (source.hasFocus() || output.length()>0) output.setText("");
                copy.setEnabled(false);
            }
        });
        copy.setOnClickListener(view -> {
            if (output.length() == 0) return;
            getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("英文译文", output.getText()));
            status.setText("译文已复制");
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

    @Override protected void onRestoreInstanceState(Bundle state) {
        super.onRestoreInstanceState(state);
        copy.setEnabled(output.length()>0);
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
        button.setTextSize(14);
        button.setMinWidth(dp(48));
        button.setMinimumWidth(dp(48));
        button.setPadding(dp(10),0,dp(10),0);
        button.setElevation(0);
        button.setStateListAnimator(null);
        button.setTextColor(new android.content.res.ColorStateList(new int[][]{new int[]{-android.R.attr.state_enabled},new int[]{}},new int[]{0xff617084,BLUE}));
        button.setBackgroundTintList(android.content.res.ColorStateList.valueOf(0xffdce8f6));
        return button;
    }

    private void surface(TextView view) {
        GradientDrawable background = new GradientDrawable();
        background.setColor(Color.WHITE);
        background.setCornerRadius(dp(6));
        background.setStroke(dp(1), 0xffc4d3e2);
        view.setHintTextColor(0xff586e83);
        view.setLineSpacing(dp(4),1.12f);
        view.setOnFocusChangeListener((v,focused) -> background.setStroke(dp(focused?2:1), focused?BLUE:0xffc4d3e2));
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
        source.setEnabled(!value);
        paste.setEnabled(!value);
        example.setEnabled(!value);
        run.setAlpha(value ? 0.6f : 1f);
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
        copy.setEnabled(false);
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
                copy.setEnabled(output.length()>0);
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
