/* Deterministic C99 harness for verifying bgnn_infer_int8 workspace, latency, and logits. */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <time.h>

#include "bgnn_infer.h"

static float synth_x[12 * BGNN_IN_CHANNELS];
static uint16_t synth_src[60];
static uint16_t synth_dst[60];
static float synth_eattr[60 * BGNN_EDGE_DIM];
static uint8_t synth_mel[2 * 64 * 64];
static bgnn_workspace_t ws;

static void init_synthetic_inputs(void) {
    int i, j, e = 0;
    for (i = 0; i < 12; ++i) {
        const float t = (float)i / 11.0f;
        const float f = 0.25f + 0.05f * sinf((float)i * 0.7f);
        synth_x[i * BGNN_IN_CHANNELS + 0] = t - 0.5f;
        synth_x[i * BGNN_IN_CHANNELS + 1] = f;
        for (j = 2; j < BGNN_IN_CHANNELS; ++j) {
            synth_x[i * BGNN_IN_CHANNELS + j] = 0.1f + 0.03f * (float)((i + j) % 7);
        }
        for (j = 1; j <= 5; ++j) {
            const int dst = (i + j) % 12;
            const float dt = (float)dst / 11.0f - t;
            const float df = 0.05f * (float)j;
            synth_src[e] = (uint16_t)i;
            synth_dst[e] = (uint16_t)dst;
            synth_eattr[e * BGNN_EDGE_DIM + 0] = dt;
            synth_eattr[e * BGNN_EDGE_DIM + 1] = df;
            synth_eattr[e * BGNN_EDGE_DIM + 2] = sqrtf(dt * dt + df * df);
            ++e;
        }
    }

    for (i = 0; i < 2 * 64 * 64; ++i) {
        synth_mel[i] = (uint8_t)((i * 37 + 13) & 255);
    }
}

int main(void) {
    bgnn_graph_t g;
    float logits[BGNN_NUM_CLASSES];
    clock_t t0, t1;
    int iter, rc, pred;
    double ms_per_run;

    init_synthetic_inputs();
    g.x = synth_x;
    g.edge_src = synth_src;
    g.edge_dst = synth_dst;
    g.edge_attr = synth_eattr;
    g.num_nodes = 12;
    g.num_edges = 60;

    rc = bgnn_infer_int8(&g, synth_mel, &ws, logits);
    if (rc != 0) {
        fprintf(stderr, "bgnn_infer_int8 failed with code %d\n", rc);
        return 1;
    }

    t0 = clock();
    for (iter = 0; iter < 50; ++iter) {
        bgnn_infer_int8(&g, synth_mel, &ws, logits);
    }
    t1 = clock();
    ms_per_run = ((double)(t1 - t0) * 1000.0 / (double)CLOCKS_PER_SEC) / 50.0;
    pred = bgnn_argmax(logits, BGNN_NUM_CLASSES);

    printf("WORKSPACE_BYTES=%lu\n", (unsigned long)sizeof(bgnn_workspace_t));
    printf("FLASH_INT8_BYTES=%d\n", BGNN_FLASH_INT8_BYTES);
    printf("PRED_CLASS=%d (%s)\n", pred, BGNN_SPECIES_NAMES[pred]);
    printf("HOST_C_MS=%.4f\n", ms_per_run);
    for (iter = 0; iter < BGNN_NUM_CLASSES; ++iter) {
        printf("LOGIT[%02d]=%.7f\n", iter, (double)logits[iter]);
    }
    return 0;
}
