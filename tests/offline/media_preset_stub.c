/* CPU-only NVENC provider for test_media_exact_device.py. */
#include <stddef.h>
#define main media_probe_main
#include "../../tools/cuda_nvdec_nvenc_bitstream_parity.c"
#undef main

/* sizeof/offsetof from the public 11.1 nvEncodeAPI.h on Linux (LP64 and ILP32).
 * Check the storage passed between the preset query and encoder initialization. */
_Static_assert(offsetof(NV_ENC_CONFIG_L, encodeCodecConfig) == 168, "codec configuration offset");
_Static_assert(offsetof(NV_ENC_CONFIG_L, reserved) == (sizeof(void *) == 8 ? 1960 : 1704),
               "codec configuration extent");
_Static_assert(sizeof(NV_ENC_CONFIG_L) == (sizeof(void *) == 8 ? 3584 : 3072), "encoder configuration size");
_Static_assert(sizeof(NV_ENC_PRESET_CONFIG_L) == (sizeof(void *) == 8 ? 5128 : 4352), "preset result size");
_Static_assert(offsetof(NV_ENC_INITIALIZE_PARAMS_L, encodeConfig) == (sizeof(void *) == 8 ? 88 : 80),
               "initialization configuration pointer offset");
_Static_assert(offsetof(NV_ENC_INITIALIZE_PARAMS_L, reserved2) == (sizeof(void *) == 8 ? 1296 : 1280),
               "initialization pointer table offset");
_Static_assert(sizeof(NV_ENC_INITIALIZE_PARAMS_L) == (sizeof(void *) == 8 ? 1808 : 1536), "initialization size");

static NVENCSTATUS open_encoder(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_L *params, void **encoder) {
    *encoder = params->device;
    return 0;
}

static NVENCSTATUS check_preset(void *encoder, NV_GUID codec, NV_GUID preset, NV_ENC_PRESET_CONFIG_L *cfg) {
    (void)encoder; (void)codec; (void)preset;
    /* NV_ENC_PRESET_CONFIG_VER and NV_ENC_CONFIG_VER from Video Codec SDK 11.1. */
    return cfg->version == 0xf104000bu && cfg->presetCfg.version == 0xf107000bu ? 0 : 15;
}

static NVENCSTATUS check_extended(void *enc, NV_GUID codec, NV_GUID preset, uint32_t tuning,
                                  NV_ENC_PRESET_CONFIG_L *cfg) {
    (void)tuning;
    return check_preset(enc, codec, preset, cfg);
}

static uint8_t input[NUM_FRAMES][FRAME_W * FRAME_H * 3 / 2], output[NUM_FRAMES];
static unsigned int inputs, outputs, submitted, unlocked;
static int flushed;
static const char *scenario;

static NVENCSTATUS init_encoder(void *encoder, NV_ENC_INITIALIZE_PARAMS_L *params) {
    (void)encoder; (void)params;
    scenario = getenv("ENCODE_TEST");
    return scenario ? 0 : 8;
}

static NVENCSTATUS create_input(void *encoder, NV_ENC_CREATE_INPUT_BUFFER_L *params) {
    (void)encoder;
    if (inputs == NUM_FRAMES) return 10;
    params->inputBuffer = input[inputs++];
    return 0;
}

static NVENCSTATUS create_output(void *encoder, NV_ENC_CREATE_BITSTREAM_BUFFER_L *params) {
    (void)encoder;
    if (outputs == NUM_FRAMES || (outputs == 2 && !strcmp(scenario, "allocation"))) return 10;
    params->bitstreamBuffer = &output[outputs++];
    return 0;
}

static NVENCSTATUS lock_input(void *encoder, NV_ENC_LOCK_INPUT_BUFFER_L *params) {
    (void)encoder;
    params->bufferDataPtr = params->inputBuffer;
    params->pitch = FRAME_W;
    return 0;
}

static NVENCSTATUS submit_picture(void *encoder, NV_ENC_PIC_PARAMS_L *params) {
    (void)encoder;
    if (params->encodePicFlags & NV_ENC_PIC_FLAG_EOS) {
        flushed = 1;
        return !strcmp(scenario, "flush") ? 20 : 0;
    }
    if (!strcmp(scenario, "deferred")) {
        if (submitted >= NUM_FRAMES || params->inputBuffer != input[submitted] ||
            params->outputBitstream != &output[submitted]) return 8;
        ++submitted;
        return 17; /* NV_ENC_ERR_NEED_MORE_INPUT until EOS */
    }
    return 0;
}

static NVENCSTATUS lock_output(void *encoder, NV_ENC_LOCK_BITSTREAM_L *params) {
    (void)encoder;
    if (!strcmp(scenario, "deferred") && (!flushed || submitted != NUM_FRAMES ||
        unlocked >= NUM_FRAMES || params->outputBitstream != &output[unlocked])) return 9;
    /* Real libnvidia-encode.so sets hwEncodeStatus = 2 on completed frames (#1628). */
    params->hwEncodeStatus = 2;
    params->bitstreamBufferPtr = params->outputBitstream;
    params->bitstreamSizeInBytes = 1;
    if (unlocked == 2) {
        if (!strcmp(scenario, "picture")) return 20;
        if (!strcmp(scenario, "empty")) params->bitstreamSizeInBytes = 0;
        if (!strcmp(scenario, "missing")) params->bitstreamBufferPtr = NULL;
    }
    return 0;
}

static NVENCSTATUS unlock_output(void *encoder, void *buffer) {
    (void)encoder; (void)buffer;
    ++unlocked;
    fputs("unlocked\n", stderr);
    return unlocked == 3 && !strcmp(scenario, "unlock") ? 12 : 0;
}

static NVENCSTATUS destroy_buffer(void *encoder, void *buffer) {
    (void)encoder;
    if (!buffer || !flushed) abort();
    fputs("destroyed\n", stderr);
    return !strcmp(scenario, "release") || !strcmp(scenario, "picture") ? 12 : 0;
}

static NVENCSTATUS unlock_input(void *encoder, void *buffer) { (void)encoder; (void)buffer; return 0; }
static NVENCSTATUS destroy_encoder(void *encoder) { (void)encoder; return 0; }

NVENCSTATUS NvEncodeAPICreateInstance(NV_ENCODE_API_FUNCTION_LIST_L *fl) {
    fl->fn[FN_OPEN_ENCODE_SESSION_EX] = open_encoder;
    fl->fn[FN_INITIALIZE_ENCODER] = init_encoder;
    fl->fn[FN_CREATE_INPUT_BUFFER] = create_input;
    fl->fn[FN_CREATE_BITSTREAM_BUFFER] = create_output;
    fl->fn[FN_DESTROY_INPUT_BUFFER] = fl->fn[FN_DESTROY_BITSTREAM_BUFFER] = destroy_buffer;
    fl->fn[FN_LOCK_INPUT_BUFFER] = lock_input;
    fl->fn[FN_UNLOCK_INPUT_BUFFER] = unlock_input;
    fl->fn[FN_ENCODE_PICTURE] = submit_picture;
    fl->fn[FN_LOCK_BITSTREAM] = lock_output;
    fl->fn[FN_UNLOCK_BITSTREAM] = unlock_output;
    fl->fn[FN_DESTROY_ENCODER] = destroy_encoder;
    fl->fn[FN_GET_ENCODE_PRESET_CONFIG_EX] = getenv("LEGACY_PRESET") ? NULL : check_extended;
    fl->fn[FN_GET_ENCODE_PRESET_CONFIG] = getenv("LEGACY_PRESET") ? check_preset : NULL;
    return 0;
}
