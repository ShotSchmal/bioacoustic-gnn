/* Zero-malloc C99 Edge MCU inference interface for BioacousticGNN INT8 models. */
#ifndef BGNN_INFER_H
#define BGNN_INFER_H

#include <stddef.h>
#include <stdint.h>

#include "bioacoustic_gnn_weights.h"

#ifdef __cplusplus
extern "C" {
#endif

#if BGNN_USE_SPEC2D
#define BGNN_SPEC2D_OUT_DIM (2 * BGNN_SPEC2D_C3)
#else
#define BGNN_SPEC2D_OUT_DIM 0
#endif

#if BGNN_SPEC_DIM > 0
#define BGNN_SPEC1D_OUT_DIM BGNN_SPEC_HIDDEN
#else
#define BGNN_SPEC1D_OUT_DIM 0
#endif

#define BGNN_CLF_IN_DIM ((2 * BGNN_HIDDEN_CHANNELS) + BGNN_SPEC1D_OUT_DIM + BGNN_SPEC2D_OUT_DIM)

/* Worst-case static MicroSpec2D ping-pong pool capacity in float elements.
 * Supports (16, 36, 72, 112) on 64x64: block 1 uses 3 * 36 * 16 * 16 = 27,648 floats. */
#define BGNN_SPEC2D_POOL_FLOATS 27648

typedef struct {
    const float *x;           /* [num_nodes * BGNN_IN_CHANNELS] row-major */
    const uint16_t *edge_src; /* [num_edges] node indices in [0, num_nodes) */
    const uint16_t *edge_dst; /* [num_edges] node indices in [0, num_nodes) */
    const float *edge_attr;   /* [num_edges * BGNN_EDGE_DIM] row-major */
    int num_nodes;
    int num_edges;
} bgnn_graph_t;

typedef struct {
    union {
        struct {
            float h[BGNN_MAX_PEAKS * BGNN_HIDDEN_CHANNELS];
            float work[BGNN_MAX_PEAKS * BGNN_HIDDEN_CHANNELS];
            float msg[BGNN_HIDDEN_CHANNELS];
            float mlp_buf[BGNN_MLP_DIM];
            float att_logits[BGNN_MAX_PEAKS];
        } gnn;
#if BGNN_USE_SPEC2D
        struct {
            float pool[BGNN_SPEC2D_POOL_FLOATS];
            float se_buf[BGNN_SPEC2D_C3 * 2];
        } spec2d;
#endif
    } u;
    float gnn_emb[2 * BGNN_HIDDEN_CHANNELS];
#if BGNN_SPEC_DIM > 0
    float spec1d_emb[BGNN_SPEC_HIDDEN];
#endif
#if BGNN_USE_SPEC2D
    float spec2d_emb[BGNN_SPEC2D_OUT_DIM];
#endif
    float cls_buf[BGNN_HEAD_DIM];
} bgnn_workspace_t;

/**
 * Run BN-folded INT8 BioacousticGNN forward pass using caller-provided static workspace.
 * Returns 0 on success, -1 on invalid input arguments.
 */
int bgnn_infer_int8(
    const bgnn_graph_t *graph,
    const uint8_t *mel_map,
    bgnn_workspace_t *ws,
    float out_logits[BGNN_NUM_CLASSES]
);

/** Return predicted class index (argmax) in [0, n), or -1 on invalid inputs. */
int bgnn_argmax(const float *logits, int n);

#ifdef __cplusplus
}
#endif

#endif /* BGNN_INFER_H */
