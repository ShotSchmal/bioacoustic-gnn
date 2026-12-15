/* Zero-malloc ISO C99 WebAssembly shim for BioacousticGNN INT8 runtime. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "bgnn_infer.h"

#define BGNN_WASM_MAX_EDGES (BGNN_MAX_PEAKS * BGNN_KNN_K)
#define BGNN_WASM_MEL_BYTES (2 * BGNN_N_MELS * 64)

static float wasm_x[BGNN_MAX_PEAKS * BGNN_IN_CHANNELS];
static uint16_t wasm_src[BGNN_WASM_MAX_EDGES];
static uint16_t wasm_dst[BGNN_WASM_MAX_EDGES];
static float wasm_eattr[BGNN_WASM_MAX_EDGES * BGNN_EDGE_DIM];
static uint8_t wasm_mel[BGNN_WASM_MEL_BYTES];
static bgnn_workspace_t wasm_ws;
static float wasm_logits[BGNN_NUM_CLASSES];

float *bgnn_wasm_x_ptr(void);
uint16_t *bgnn_wasm_src_ptr(void);
uint16_t *bgnn_wasm_dst_ptr(void);
float *bgnn_wasm_eattr_ptr(void);
uint8_t *bgnn_wasm_mel_ptr(void);
float *bgnn_wasm_logits_ptr(void);
size_t bgnn_wasm_workspace_bytes(void);
int bgnn_wasm_flash_bytes(void);
int bgnn_wasm_run(int num_nodes, int num_edges);
float bgnn_wasm_self_test(void);

float *bgnn_wasm_x_ptr(void) {
    return wasm_x;
}

uint16_t *bgnn_wasm_src_ptr(void) {
    return wasm_src;
}

uint16_t *bgnn_wasm_dst_ptr(void) {
    return wasm_dst;
}

float *bgnn_wasm_eattr_ptr(void) {
    return wasm_eattr;
}

uint8_t *bgnn_wasm_mel_ptr(void) {
    return wasm_mel;
}

float *bgnn_wasm_logits_ptr(void) {
    return wasm_logits;
}

size_t bgnn_wasm_workspace_bytes(void) {
    return sizeof(bgnn_workspace_t);
}

int bgnn_wasm_flash_bytes(void) {
    return BGNN_FLASH_INT8_BYTES;
}

int bgnn_wasm_run(int num_nodes, int num_edges) {
    bgnn_graph_t g;
    if (num_nodes <= 0 || num_nodes > BGNN_MAX_PEAKS) {
        return -1;
    }
    if (num_edges < 0 || num_edges > BGNN_WASM_MAX_EDGES) {
        return -1;
    }
    g.x = wasm_x;
    g.edge_src = (num_edges > 0) ? wasm_src : NULL;
    g.edge_dst = (num_edges > 0) ? wasm_dst : NULL;
    g.edge_attr = (num_edges > 0) ? wasm_eattr : NULL;
    g.num_nodes = num_nodes;
    g.num_edges = num_edges;
    return bgnn_infer_int8(&g, wasm_mel, &wasm_ws, wasm_logits);
}

float bgnn_wasm_self_test(void) {
    int i, j, e = 0;
    int rc;
    for (i = 0; i < 12; ++i) {
        const float t = (float)i / 11.0f;
        const float f = 0.25f + 0.05f * sinf((float)i * 0.7f);
        wasm_x[i * BGNN_IN_CHANNELS + 0] = t - 0.5f;
        wasm_x[i * BGNN_IN_CHANNELS + 1] = f;
        for (j = 2; j < BGNN_IN_CHANNELS; ++j) {
            wasm_x[i * BGNN_IN_CHANNELS + j] = 0.1f + 0.03f * (float)((i + j) % 7);
        }
        for (j = 1; j <= 5; ++j) {
            const int dst = (i + j) % 12;
            const float dt = (float)dst / 11.0f - t;
            const float df = 0.05f * (float)j;
            wasm_src[e] = (uint16_t)i;
            wasm_dst[e] = (uint16_t)dst;
            wasm_eattr[e * BGNN_EDGE_DIM + 0] = dt;
            wasm_eattr[e * BGNN_EDGE_DIM + 1] = df;
            wasm_eattr[e * BGNN_EDGE_DIM + 2] = sqrtf(dt * dt + df * df);
            ++e;
        }
    }
    for (i = 0; i < BGNN_WASM_MEL_BYTES; ++i) {
        wasm_mel[i] = (uint8_t)((i * 37 + 13) & 255);
    }
    rc = bgnn_wasm_run(12, 60);
    if (rc != 0) {
        return -999.0f;
    }
    return wasm_logits[0];
}
