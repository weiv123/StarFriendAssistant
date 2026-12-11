#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <napi/native_api.h>
#include <multimedia/image_framework/image/image_packer_native.h>
#include <multimedia/image_framework/image/pixelmap_native.h>
#include <multimedia/player_framework/native_avbuffer.h>
#include <multimedia/player_framework/native_avscreen_capture.h>
#include <native_buffer/native_buffer.h>

namespace {
using namespace std::chrono_literals;

struct Session {
    std::mutex mutex;
    std::condition_variable changed;
    std::string state = "permission";
    bool stopping = false;
    bool requested = false;
    int width = 0;
    int height = 0;
    std::vector<int32_t> ids;
    std::vector<uint8_t> jpeg;
};

std::shared_ptr<Session> current;

void Finish(Session &session, const char *state)
{
    session.state = state;
    session.stopping = true;
    session.requested = false;
    session.jpeg.clear();
    session.changed.notify_all();
}

void OnState(OH_AVScreenCapture *, OH_AVScreenCaptureStateCode code, void *context)
{
    auto &session = *static_cast<Session *>(context);
    std::lock_guard lock(session.mutex);
    if (session.stopping) {
        return;
    }
    switch (code) {
        case OH_SCREEN_CAPTURE_STATE_STARTED:
        case OH_SCREEN_CAPTURE_STATE_EXIT_PRIVATE_SCENE:
        case OH_SCREEN_CAPTURE_STATE_RESUMED_BY_USER:
        case OH_SCREEN_CAPTURE_STATE_RESUMED_BY_APP:
            session.state = "active";
            session.changed.notify_all();
            break;
        case OH_SCREEN_CAPTURE_STATE_ENTER_PRIVATE_SCENE:
        case OH_SCREEN_CAPTURE_STATE_PAUSED_BY_USER:
        case OH_SCREEN_CAPTURE_STATE_PAUSED_BY_APP:
            session.state = "paused";
            session.requested = false;
            session.jpeg.clear();
            break;
        case OH_SCREEN_CAPTURE_STATE_CANCELED:
            Finish(session, "denied");
            break;
        case OH_SCREEN_CAPTURE_STATE_STOPPED_BY_USER:
        case OH_SCREEN_CAPTURE_STATE_INTERRUPTED_BY_OTHER:
        case OH_SCREEN_CAPTURE_STATE_STOPPED_BY_CALL:
        case OH_SCREEN_CAPTURE_STATE_STOPPED_BY_USER_SWITCHES:
            Finish(session, "stopped");
            break;
        default:
            break;
    }
}

void OnError(OH_AVScreenCapture *, int32_t, void *context)
{
    auto &session = *static_cast<Session *>(context);
    std::lock_guard lock(session.mutex);
    if (!session.stopping) {
        Finish(session, "error");
    }
}

std::vector<uint8_t> Encode(uint8_t *pixels, const OH_NativeBuffer_Config &config)
{
    OH_Pixelmap_InitializationOptions *info = nullptr;
    OH_PixelmapNative *pixelmap = nullptr;
    OH_ImagePackerNative *packer = nullptr;
    OH_PackingOptions *packing = nullptr;
    std::vector<uint8_t> output(8 * 1024 * 1024);
    size_t length = output.size();
    char mimeText[] = "image/jpeg";
    Image_MimeType mime{mimeText, sizeof(mimeText) - 1};
    const bool ok = OH_PixelmapInitializationOptions_Create(&info) == IMAGE_SUCCESS &&
        OH_PixelmapInitializationOptions_SetWidth(info, config.width) == IMAGE_SUCCESS &&
        OH_PixelmapInitializationOptions_SetHeight(info, config.height) == IMAGE_SUCCESS &&
        OH_PixelmapInitializationOptions_SetPixelFormat(info, PIXEL_FORMAT_RGBA_8888) == IMAGE_SUCCESS &&
        OH_PixelmapInitializationOptions_SetSrcPixelFormat(info, PIXEL_FORMAT_RGBA_8888) == IMAGE_SUCCESS &&
        OH_PixelmapInitializationOptions_SetAlphaType(info, PIXELMAP_ALPHA_TYPE_OPAQUE) == IMAGE_SUCCESS &&
        OH_PixelmapInitializationOptions_SetRowStride(info, config.stride) == IMAGE_SUCCESS &&
        OH_PixelmapNative_CreatePixelmap(pixels, static_cast<size_t>(config.stride) * config.height,
            info, &pixelmap) == IMAGE_SUCCESS &&
        OH_ImagePackerNative_Create(&packer) == IMAGE_SUCCESS &&
        OH_PackingOptions_Create(&packing) == IMAGE_SUCCESS &&
        OH_PackingOptions_SetMimeType(packing, &mime) == IMAGE_SUCCESS &&
        OH_PackingOptions_SetQuality(packing, 93) == IMAGE_SUCCESS &&
        OH_ImagePackerNative_PackToDataFromPixelmap(packer, packing, pixelmap, output.data(), &length) == IMAGE_SUCCESS;
    if (packing) OH_PackingOptions_Release(packing);
    if (packer) OH_ImagePackerNative_Release(packer);
    if (pixelmap) OH_PixelmapNative_Release(pixelmap);
    if (info) OH_PixelmapInitializationOptions_Release(info);
    output.resize(ok && length <= output.size() ? length : 0);
    return output;
}

void OnData(OH_AVScreenCapture *, OH_AVBuffer *buffer, OH_AVScreenCaptureBufferType type, int64_t, void *context)
{
    if (type != OH_SCREEN_CAPTURE_BUFFERTYPE_VIDEO || buffer == nullptr) {
        return;
    }
    auto &session = *static_cast<Session *>(context);
    std::lock_guard lock(session.mutex);
    if (!session.requested || session.state != "active") {
        return;
    }
    auto native = OH_AVBuffer_GetNativeBuffer(buffer);
    if (!native) {
        return;
    }
    OH_NativeBuffer_Config config{};
    OH_NativeBuffer_GetConfig(native, &config);
    void *pixels = nullptr;
    if (config.width == session.width && config.height == session.height &&
        config.format == NATIVEBUFFER_PIXEL_FMT_RGBA_8888 && config.stride >= 4 * config.width &&
        OH_NativeBuffer_Map(native, &pixels) == 0) {
        if (pixels) session.jpeg = Encode(static_cast<uint8_t *>(pixels), config);
        OH_NativeBuffer_Unmap(native);
        session.requested = false;
    }
    OH_NativeBuffer_Unreference(native);
}

void Run(std::shared_ptr<Session> session)
{
    auto *capture = OH_AVScreenCapture_Create();
    OH_AVScreenCaptureConfig config{};
    config.captureMode = OH_CAPTURE_HOME_SCREEN;
    config.dataType = OH_ORIGINAL_STREAM;
    config.videoInfo.videoCapInfo.videoFrameWidth = session->width;
    config.videoInfo.videoCapInfo.videoFrameHeight = session->height;
    config.videoInfo.videoCapInfo.videoSource = OH_VIDEO_SOURCE_SURFACE_RGBA;
    bool ready = capture &&
        OH_AVScreenCapture_SetStateCallback(capture, OnState, session.get()) == AV_SCREEN_CAPTURE_ERR_OK &&
        OH_AVScreenCapture_SetErrorCallback(capture, OnError, session.get()) == AV_SCREEN_CAPTURE_ERR_OK &&
        OH_AVScreenCapture_SetDataCallback(capture, OnData, session.get()) == AV_SCREEN_CAPTURE_ERR_OK &&
        OH_AVScreenCapture_Init(capture, config) == AV_SCREEN_CAPTURE_ERR_OK &&
        OH_AVScreenCapture_SetMicrophoneEnabled(capture, false) == AV_SCREEN_CAPTURE_ERR_OK;
    if (ready && !session->ids.empty()) {
        auto *filter = OH_AVScreenCapture_CreateContentFilter();
        ready = filter && OH_AVScreenCapture_ContentFilter_AddWindowContent(filter, session->ids.data(),
            session->ids.size()) == AV_SCREEN_CAPTURE_ERR_OK &&
            OH_AVScreenCapture_ExcludeContent(capture, filter) == AV_SCREEN_CAPTURE_ERR_OK;
        if (filter) OH_AVScreenCapture_ReleaseContentFilter(filter);
    }
    const bool running = ready && OH_AVScreenCapture_StartScreenCapture(capture) == AV_SCREEN_CAPTURE_ERR_OK;
    {
        std::unique_lock lock(session->mutex);
        if (!running && !session->stopping) {
            Finish(*session, "error");
        }
        if (running) {
            session->changed.wait_for(lock, 90s, [&] { return session->stopping || session->state != "permission"; });
            if (session->state == "permission") Finish(*session, "denied");
            session->changed.wait(lock, [&] { return session->stopping; });
        }
    }
    if (running) OH_AVScreenCapture_StopScreenCapture(capture);
    if (capture) OH_AVScreenCapture_Release(capture);
}

napi_value Boolean(napi_env env, bool yes)
{
    napi_value result = nullptr;
    napi_get_boolean(env, yes, &result);
    return result;
}

napi_value Start(napi_env env, napi_callback_info info)
{
    size_t argc = 3;
    napi_value args[3]{};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    auto session = std::make_shared<Session>();
    uint32_t count = 0;
    if (current || argc != 3 || napi_get_value_int32(env, args[0], &session->width) != napi_ok ||
        napi_get_value_int32(env, args[1], &session->height) != napi_ok || session->width < 360 ||
        session->height <= session->width || session->height > 5000 || session->width > 2500 ||
        napi_get_array_length(env, args[2], &count) != napi_ok || count > 64) {
        return Boolean(env, false);
    }
    for (uint32_t index = 0; index < count; ++index) {
        napi_value value = nullptr;
        int32_t id = 0;
        if (napi_get_element(env, args[2], index, &value) != napi_ok ||
            napi_get_value_int32(env, value, &id) != napi_ok || id <= 0) {
            return Boolean(env, false);
        }
        session->ids.push_back(id);
    }
    current = session;
    std::thread(Run, session).detach();
    return Boolean(env, true);
}

napi_value Status(napi_env env, napi_callback_info)
{
    std::string state = "ready";
    if (current) {
        std::lock_guard lock(current->mutex);
        state = current->state;
    }
    napi_value result = nullptr;
    napi_create_string_utf8(env, state.data(), state.size(), &result);
    return result;
}

napi_value RequestFrame(napi_env env, napi_callback_info)
{
    if (!current) return Boolean(env, false);
    std::lock_guard lock(current->mutex);
    if (current->state != "active") return Boolean(env, false);
    current->jpeg.clear();
    current->requested = true;
    return Boolean(env, true);
}

napi_value ReadFrame(napi_env env, napi_callback_info)
{
    std::vector<uint8_t> jpeg;
    if (current) {
        std::lock_guard lock(current->mutex);
        jpeg.swap(current->jpeg);
    }
    napi_value result = nullptr;
    void *address = nullptr;
    if (napi_create_arraybuffer(env, jpeg.size(), &address, &result) == napi_ok && !jpeg.empty()) {
        std::memcpy(address, jpeg.data(), jpeg.size());
    }
    return result;
}

napi_value Stop(napi_env env, napi_callback_info)
{
    if (current) {
        std::lock_guard lock(current->mutex);
        Finish(*current, "stopped");
    }
    napi_value result = nullptr;
    napi_get_undefined(env, &result);
    return result;
}

napi_value Init(napi_env env, napi_value exports)
{
    napi_property_descriptor methods[] = {
        {"start", nullptr, Start, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"status", nullptr, Status, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"requestFrame", nullptr, RequestFrame, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"readFrame", nullptr, ReadFrame, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"stop", nullptr, Stop, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, sizeof(methods) / sizeof(methods[0]), methods);
    return exports;
}

napi_module module = {1, 0, nullptr, Init, "starcapture", nullptr, {nullptr}};
} // namespace

extern "C" __attribute__((constructor)) void RegisterStarCapture() { napi_module_register(&module); }
