#include "llama.h"
#include <jni.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int context_size = 8192;
constexpr int batch_size = 512;
constexpr int output_limit = 1536;
std::mutex engine_lock;
std::once_flag engine_init;
std::unique_ptr<llama_model, decltype(&llama_model_free)> model(nullptr, llama_model_free);
std::string loaded_path;

void ensure_model(const std::string &path) {
    if (model && loaded_path == path) return;
    std::call_once(engine_init, llama_backend_init);
    model.reset();
    auto options = llama_model_default_params();
    options.n_gpu_layers = 0;
    model.reset(llama_model_load_from_file(path.c_str(), options));
    if (!model) throw std::runtime_error("模型加载失败，请重新导入应用配套的 GGUF。");
    loaded_path = path;
}

std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::vector<char> &text) {
    const int length = static_cast<int>(text.size());
    const int count = -llama_tokenize(vocab, text.data(), length, nullptr, 0, false, true);
    if (count <= 0) throw std::runtime_error("原文转换失败。");
    if (count + output_limit > context_size) throw std::runtime_error("原文过长，请分段翻译。");
    std::vector<llama_token> tokens(count);
    if (llama_tokenize(vocab, text.data(), length, tokens.data(), count, false, true) != count)
        throw std::runtime_error("原文转换失败。");
    return tokens;
}

void append_piece(const llama_vocab *vocab, llama_token token, std::string &result) {
    char buffer[256];
    int length = llama_token_to_piece(vocab, token, buffer, sizeof(buffer), 0, false);
    if (length >= 0) {
        result.append(buffer, length);
        return;
    }
    std::vector<char> large(-length);
    length = llama_token_to_piece(vocab, token, large.data(), large.size(), 0, false);
    if (length < 0) throw std::runtime_error("译文字符转换失败。");
    result.append(large.data(), length);
}

std::string generate(const std::string &path, const std::vector<char> &prompt,
                     JNIEnv *env, jobject cancellation, jmethodID is_cancelled) {
    auto cancelled = [&] { return env->CallBooleanMethod(cancellation, is_cancelled) == JNI_TRUE; };
    std::lock_guard<std::mutex> lock(engine_lock);
    if (cancelled()) return std::string(1, 2);
    ensure_model(path);
    if (cancelled()) return std::string(1, 2);
    const llama_vocab *vocab = llama_model_get_vocab(model.get());
    auto tokens = tokenize(vocab, prompt);

    auto settings = llama_context_default_params();
    settings.n_ctx = context_size;
    settings.n_batch = batch_size;
    settings.n_ubatch = batch_size;
    const int threads = static_cast<int>(std::thread::hardware_concurrency());
    settings.n_threads = settings.n_threads_batch = std::max(1, std::min(6, threads > 2 ? threads - 1 : threads));
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), settings), llama_free);
    if (!ctx) throw std::runtime_error("无法为模型分配内存，请关闭其他应用后重试。");

    auto chain = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>(
            llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    llama_sampler_chain_add(chain.get(), llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, 1.05f, 0.0f, 0.0f));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());

    auto decode = [&](llama_token *items, int count) {
        llama_batch batch = llama_batch_get_one(items, count);
        if (llama_decode(ctx.get(), batch) != 0) throw std::runtime_error("模型推理失败。");
    };
    for (size_t offset = 0; offset < tokens.size(); offset += batch_size) {
        if (cancelled()) return std::string(1, 2);
        decode(tokens.data() + offset, static_cast<int>(std::min<size_t>(batch_size, tokens.size() - offset)));
        const size_t end = std::min(tokens.size(), offset + batch_size);
        for (size_t index = offset; index < end; ++index) llama_sampler_accept(chain.get(), tokens[index]);
    }
    std::string result(1, 0);
    for (int index = 0; index < output_limit; ++index) {
        if (cancelled()) return std::string(1, 2);
        llama_token token = llama_sampler_sample(chain.get(), ctx.get(), -1);
        if (llama_vocab_is_eog(vocab, token)) return result;
        append_piece(vocab, token, result);
        if (index + 1 < output_limit) decode(&token, 1);
    }
    result[0] = 1;
    return result;
}
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_org_qihuang_translate_MainActivity_translate(JNIEnv *env, jclass, jstring model_path,
                                                  jbyteArray input, jobject cancellation) {
    try {
        const char *chars = env->GetStringUTFChars(model_path, nullptr);
        if (!chars) return nullptr;
        std::string path(chars);
        env->ReleaseStringUTFChars(model_path, chars);
        std::vector<char> prompt(env->GetArrayLength(input));
        env->GetByteArrayRegion(input, 0, prompt.size(), reinterpret_cast<jbyte *>(prompt.data()));
        jclass boolean_class = env->GetObjectClass(cancellation);
        jmethodID is_cancelled = env->GetMethodID(boolean_class, "get", "()Z");
        if (env->ExceptionCheck()) return nullptr;
        std::string result = generate(path, prompt, env, cancellation, is_cancelled);
        jbyteArray response = env->NewByteArray(result.size());
        if (response) env->SetByteArrayRegion(response, 0, result.size(), reinterpret_cast<const jbyte *>(result.data()));
        return response;
    } catch (const std::exception &error) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), error.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_org_qihuang_translate_MainActivity_unload(JNIEnv *, jclass) {
    std::lock_guard<std::mutex> lock(engine_lock);
    model.reset();
    loaded_path.clear();
}
