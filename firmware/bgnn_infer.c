/* Zero-malloc ISO C99 Edge MCU inference runtime for BN-folded INT8 BioacousticGNN. */
#include "bgnn_infer.h"

#include <math.h>
#include <string.h>

/* Compile-time guard enforcing strict <= 128 KB SRAM workspace envelope. */
typedef char bgnn_sram_budget_check[(sizeof(bgnn_workspace_t) <= 131072u) ? 1 : -1];

typedef struct {
    const int8_t *edge_w;
    const float *edge_scale;
    const float *edge_b;
    const int8_t *mlp1_w;
    const float *mlp1_scale;
    const float *mlp1_b;
    const int8_t *mlp2_w;
    const float *mlp2_scale;
    const float *mlp2_b;
} bgnn_gine_layer_t;

#if BGNN_USE_SPEC2D
typedef struct {
    int in_ch;
    int out_ch;
    int stride_h;
    int stride_w;
    int in_h;
    int in_w;
    int out_h;
    int out_w;
    int use_res;
    const int8_t *dw_w;
    const float *dw_scale;
    const float *dw_b;
    const int8_t *pw_w;
    const float *pw_scale;
    const float *pw_b;
    int se_mid;
    const int8_t *se1_w;
    const float *se1_scale;
    const float *se1_b;
    const int8_t *se2_w;
    const float *se2_scale;
    const float *se2_b;
} bgnn_ds_block_t;
#endif

static void matvec_int8(
    const int8_t *w,
    const float *scale,
    const float *bias,
    const float *x,
    float *out,
    int out_dim,
    int in_dim,
    int relu
) {
    int o;
    for (o = 0; o < out_dim; ++o) {
        const int8_t *row = w + (size_t)o * (size_t)in_dim;
        float acc = 0.0f;
        int i;
        for (i = 0; i < in_dim; ++i) {
            acc += (float)row[i] * x[i];
        }
        acc = acc * scale[o] + bias[o];
        if (relu && acc < 0.0f) {
            acc = 0.0f;
        }
        out[o] = acc;
    }
}

static void run_gnn_branch(const bgnn_graph_t *graph, bgnn_workspace_t *ws, int n_nodes) {
    static const bgnn_gine_layer_t layers[BGNN_NUM_LAYERS] = {
        {
            BGNN_GINE_L0_EDGE_W, BGNN_GINE_L0_EDGE_SCALE, BGNN_GINE_L0_EDGE_B,
            BGNN_GINE_L0_MLP1_W, BGNN_GINE_L0_MLP1_SCALE, BGNN_GINE_L0_MLP1_B,
            BGNN_GINE_L0_MLP2_W, BGNN_GINE_L0_MLP2_SCALE, BGNN_GINE_L0_MLP2_B
        },
        {
            BGNN_GINE_L1_EDGE_W, BGNN_GINE_L1_EDGE_SCALE, BGNN_GINE_L1_EDGE_B,
            BGNN_GINE_L1_MLP1_W, BGNN_GINE_L1_MLP1_SCALE, BGNN_GINE_L1_MLP1_B,
            BGNN_GINE_L1_MLP2_W, BGNN_GINE_L1_MLP2_SCALE, BGNN_GINE_L1_MLP2_B
        },
        {
            BGNN_GINE_L2_EDGE_W, BGNN_GINE_L2_EDGE_SCALE, BGNN_GINE_L2_EDGE_B,
            BGNN_GINE_L2_MLP1_W, BGNN_GINE_L2_MLP1_SCALE, BGNN_GINE_L2_MLP1_B,
            BGNN_GINE_L2_MLP2_W, BGNN_GINE_L2_MLP2_SCALE, BGNN_GINE_L2_MLP2_B
        },
        {
            BGNN_GINE_L3_EDGE_W, BGNN_GINE_L3_EDGE_SCALE, BGNN_GINE_L3_EDGE_B,
            BGNN_GINE_L3_MLP1_W, BGNN_GINE_L3_MLP1_SCALE, BGNN_GINE_L3_MLP1_B,
            BGNN_GINE_L3_MLP2_W, BGNN_GINE_L3_MLP2_SCALE, BGNN_GINE_L3_MLP2_B
        }
    };

    float *h = ws->u.gnn.h;
    float *work = ws->u.gnn.work;
    float *msg = ws->u.gnn.msg;
    float *mlp_buf = ws->u.gnn.mlp_buf;
    float *att_logits = ws->u.gnn.att_logits;
    int i, l, e, d;

    for (i = 0; i < n_nodes; ++i) {
        matvec_int8(
            BGNN_NODE_ENC_W,
            BGNN_NODE_ENC_SCALE,
            BGNN_NODE_ENC_B,
            graph->x + (size_t)i * BGNN_IN_CHANNELS,
            h + (size_t)i * BGNN_HIDDEN_CHANNELS,
            BGNN_HIDDEN_CHANNELS,
            BGNN_IN_CHANNELS,
            1
        );
    }

    for (l = 0; l < BGNN_NUM_LAYERS; ++l) {
        const bgnn_gine_layer_t *ly = &layers[l];
        const float one_plus_eps = 1.0f + BGNN_GINE_EPS[l];
        memset(work, 0, (size_t)n_nodes * BGNN_HIDDEN_CHANNELS * sizeof(float));

        for (e = 0; e < graph->num_edges; ++e) {
            const int src = (int)graph->edge_src[e];
            const int dst = (int)graph->edge_dst[e];
            if (src < 0 || src >= n_nodes || dst < 0 || dst >= n_nodes) {
                continue;
            }
            matvec_int8(
                ly->edge_w,
                ly->edge_scale,
                ly->edge_b,
                graph->edge_attr + (size_t)e * BGNN_EDGE_DIM,
                msg,
                BGNN_HIDDEN_CHANNELS,
                BGNN_EDGE_DIM,
                0
            );
            {
                const float *h_src = h + (size_t)src * BGNN_HIDDEN_CHANNELS;
                float *w_dst = work + (size_t)dst * BGNN_HIDDEN_CHANNELS;
                for (d = 0; d < BGNN_HIDDEN_CHANNELS; ++d) {
                    const float m = h_src[d] + msg[d];
                    if (m > 0.0f) {
                        w_dst[d] += m;
                    }
                }
            }
        }

        for (i = 0; i < n_nodes; ++i) {
            float *hi = h + (size_t)i * BGNN_HIDDEN_CHANNELS;
            float *wi = work + (size_t)i * BGNN_HIDDEN_CHANNELS;
            for (d = 0; d < BGNN_HIDDEN_CHANNELS; ++d) {
                wi[d] += one_plus_eps * hi[d];
            }
            matvec_int8(
                ly->mlp1_w,
                ly->mlp1_scale,
                ly->mlp1_b,
                wi,
                mlp_buf,
                BGNN_MLP_DIM,
                BGNN_HIDDEN_CHANNELS,
                1
            );
            matvec_int8(
                ly->mlp2_w,
                ly->mlp2_scale,
                ly->mlp2_b,
                mlp_buf,
                msg,
                BGNN_HIDDEN_CHANNELS,
                BGNN_MLP_DIM,
                1
            );
            for (d = 0; d < BGNN_HIDDEN_CHANNELS; ++d) {
                hi[d] += msg[d];
            }
        }
    }

    for (i = 0; i < n_nodes; ++i) {
        float score = 0.0f;
        matvec_int8(
            BGNN_ATT_GATE0_W,
            BGNN_ATT_GATE0_SCALE,
            BGNN_ATT_GATE0_B,
            h + (size_t)i * BGNN_HIDDEN_CHANNELS,
            mlp_buf,
            BGNN_MLP_DIM,
            BGNN_HIDDEN_CHANNELS,
            1
        );
        matvec_int8(
            BGNN_ATT_GATE2_W,
            BGNN_ATT_GATE2_SCALE,
            BGNN_ATT_GATE2_B,
            mlp_buf,
            &score,
            1,
            BGNN_MLP_DIM,
            0
        );
        att_logits[i] = score;
    }

    {
        float max_att = att_logits[0];
        float sum_exp = 0.0f;
        float *h_att = ws->gnn_emb;
        float *h_max = ws->gnn_emb + BGNN_HIDDEN_CHANNELS;

        for (i = 1; i < n_nodes; ++i) {
            if (att_logits[i] > max_att) {
                max_att = att_logits[i];
            }
        }
        for (i = 0; i < n_nodes; ++i) {
            const float ew = expf(att_logits[i] - max_att);
            att_logits[i] = ew;
            sum_exp += ew;
        }
        memset(h_att, 0, BGNN_HIDDEN_CHANNELS * sizeof(float));
        for (d = 0; d < BGNN_HIDDEN_CHANNELS; ++d) {
            h_max[d] = h[d];
        }
        {
            const float inv_sum = 1.0f / sum_exp;
            for (i = 0; i < n_nodes; ++i) {
                const float w_att = att_logits[i] * inv_sum;
                const float *hi = h + (size_t)i * BGNN_HIDDEN_CHANNELS;
                for (d = 0; d < BGNN_HIDDEN_CHANNELS; ++d) {
                    h_att[d] += w_att * hi[d];
                    if (hi[d] > h_max[d]) {
                        h_max[d] = hi[d];
                    }
                }
            }
        }
    }
}

#if BGNN_USE_SPEC2D
static float mel_pixel_channel(const uint8_t *mel_map, int ic, int y, int x) {
    const float inv255 = 1.0f / 255.0f;
    if (y < 0 || y >= BGNN_N_MELS || x < 0 || x >= 64) {
        return 0.0f;
    }
    if (ic < 2) {
        return (float)mel_map[(ic * BGNN_N_MELS + y) * 64 + x] * inv255;
    }
#if BGNN_SPEC2D_USE_DELTAS
    if (ic == 2) {
        if (x == 0) {
            return 0.0f;
        }
        return ((float)mel_map[y * 64 + x] - (float)mel_map[y * 64 + (x - 1)]) * inv255;
    }
    if (ic == 3) {
        if (y == 0) {
            return 0.0f;
        }
        return ((float)mel_map[y * 64 + x] - (float)mel_map[(y - 1) * 64 + x]) * inv255;
    }
    if (ic == 4) {
        return BGNN_SPEC2D_FREQ_COORD[y];
    }
#else
    if (ic == 2) {
        return BGNN_SPEC2D_FREQ_COORD[y];
    }
#endif
    return 0.0f;
}

static void spec2d_stem_forward(const uint8_t *mel_map, float *out) {
    const int c_in = 2 + (BGNN_SPEC2D_USE_DELTAS ? 2 : 0) + 1;
    const int out_hw = 32 * 32;
    int oc, oy, ox, ic, ky, kx;

    for (oc = 0; oc < BGNN_SPEC2D_C0; ++oc) {
        const int8_t *w_oc = BGNN_SPEC2D_STEM_W + (size_t)oc * (size_t)(c_in * 9);
        const float sc = BGNN_SPEC2D_STEM_SCALE[oc];
        const float b = BGNN_SPEC2D_STEM_B[oc];
        float *dst = out + (size_t)oc * (size_t)out_hw;

        for (oy = 0; oy < 32; ++oy) {
            const int iy_base = oy * 2 - 1;
            for (ox = 0; ox < 32; ++ox) {
                const int ix_base = ox * 2 - 1;
                float acc = 0.0f;
                for (ic = 0; ic < c_in; ++ic) {
                    const int8_t *w_ic = w_oc + (size_t)ic * 9u;
                    for (ky = 0; ky < 3; ++ky) {
                        for (kx = 0; kx < 3; ++kx) {
                            const float px = mel_pixel_channel(mel_map, ic, iy_base + ky, ix_base + kx);
                            acc += (float)w_ic[ky * 3 + kx] * px;
                        }
                    }
                }
                acc = acc * sc + b;
                dst[oy * 32 + ox] = (acc > 0.0f) ? acc : 0.0f;
            }
        }
    }
}

static void dwconv3x3_relu(
    const float *in,
    float *out,
    int ch_cnt,
    int in_h,
    int in_w,
    int sh,
    int sw,
    int out_h,
    int out_w,
    const int8_t *w,
    const float *scale,
    const float *bias
) {
    const int in_hw = in_h * in_w;
    const int out_hw = out_h * out_w;
    int c, oy, ox, ky, kx;

    for (c = 0; c < ch_cnt; ++c) {
        const float *src = in + (size_t)c * (size_t)in_hw;
        float *dst = out + (size_t)c * (size_t)out_hw;
        const int8_t *wc = w + (size_t)c * 9u;
        const float sc = scale[c];
        const float b = bias[c];

        for (oy = 0; oy < out_h; ++oy) {
            const int iy_base = oy * sh - 1;
            for (ox = 0; ox < out_w; ++ox) {
                const int ix_base = ox * sw - 1;
                float acc = 0.0f;
                for (ky = 0; ky < 3; ++ky) {
                    const int iy = iy_base + ky;
                    if (iy < 0 || iy >= in_h) {
                        continue;
                    }
                    for (kx = 0; kx < 3; ++kx) {
                        const int ix = ix_base + kx;
                        if (ix < 0 || ix >= in_w) {
                            continue;
                        }
                        acc += (float)wc[ky * 3 + kx] * src[iy * in_w + ix];
                    }
                }
                acc = acc * sc + b;
                dst[oy * out_w + ox] = (acc > 0.0f) ? acc : 0.0f;
            }
        }
    }
}

static void pwconv1x1_relu(
    const float *in,
    float *out,
    int in_ch,
    int out_ch,
    int hw,
    const int8_t *w,
    const float *scale,
    const float *bias
) {
    int oc, ic, p;
    for (oc = 0; oc < out_ch; ++oc) {
        const int8_t *w_row = w + (size_t)oc * (size_t)in_ch;
        const float sc = scale[oc];
        const float b = bias[oc];
        float *dst = out + (size_t)oc * (size_t)hw;

        for (p = 0; p < hw; ++p) {
            float acc = 0.0f;
            for (ic = 0; ic < in_ch; ++ic) {
                acc += (float)w_row[ic] * in[(size_t)ic * (size_t)hw + (size_t)p];
            }
            acc = acc * sc + b;
            dst[p] = (acc > 0.0f) ? acc : 0.0f;
        }
    }
}

static void apply_se_and_residual(
    const bgnn_ds_block_t *blk,
    float *x_inout,
    float *y_blk,
    float *se_buf,
    int hw
) {
    const int ch = blk->out_ch;
    int c, p;

#if BGNN_SPEC2D_USE_SE
    if (blk->se1_w != NULL && blk->se2_w != NULL && blk->se_mid > 0) {
        float *se_vec = se_buf;
        float *se_hid = se_buf + ch;
        const float inv_hw = 1.0f / (float)hw;

        for (c = 0; c < ch; ++c) {
            const float *yc = y_blk + (size_t)c * (size_t)hw;
            float sum = 0.0f;
            for (p = 0; p < hw; ++p) {
                sum += yc[p];
            }
            se_vec[c] = sum * inv_hw;
        }
        matvec_int8(blk->se1_w, blk->se1_scale, blk->se1_b, se_vec, se_hid, blk->se_mid, ch, 1);
        matvec_int8(blk->se2_w, blk->se2_scale, blk->se2_b, se_hid, se_vec, ch, blk->se_mid, 0);

        for (c = 0; c < ch; ++c) {
            float lgt = se_vec[c];
            float gate;
            if (lgt < -40.0f) {
                lgt = -40.0f;
            } else if (lgt > 40.0f) {
                lgt = 40.0f;
            }
            gate = 1.0f / (1.0f + expf(-lgt));
            {
                float *xc = x_inout + (size_t)c * (size_t)hw;
                const float *yc = y_blk + (size_t)c * (size_t)hw;
                for (p = 0; p < hw; ++p) {
                    xc[p] += yc[p] * gate;
                }
            }
        }
        return;
    }
#else
    (void)se_buf;
#endif
    {
        const int total = ch * hw;
        for (p = 0; p < total; ++p) {
            x_inout[p] += y_blk[p];
        }
    }
}

static void run_spec2d_branch(const uint8_t *mel_map, bgnn_workspace_t *ws) {
    static const bgnn_ds_block_t blocks[6] = {
        {
            BGNN_SPEC2D_C0, BGNN_SPEC2D_C1, 2, 2, 32, 32, 16, 16, 0,
            BGNN_SPEC2D_B0_DW_W, BGNN_SPEC2D_B0_DW_SCALE, BGNN_SPEC2D_B0_DW_B,
            BGNN_SPEC2D_B0_PW_W, BGNN_SPEC2D_B0_PW_SCALE, BGNN_SPEC2D_B0_PW_B,
            0, NULL, NULL, NULL, NULL, NULL, NULL
        },
        {
            BGNN_SPEC2D_C1, BGNN_SPEC2D_C1, 1, 1, 16, 16, 16, 16, 1,
            BGNN_SPEC2D_B1_DW_W, BGNN_SPEC2D_B1_DW_SCALE, BGNN_SPEC2D_B1_DW_B,
            BGNN_SPEC2D_B1_PW_W, BGNN_SPEC2D_B1_PW_SCALE, BGNN_SPEC2D_B1_PW_B,
#if BGNN_SPEC2D_USE_SE
            (BGNN_SPEC2D_C1 / BGNN_SPEC2D_SE_REDUCTION) > 8 ? (BGNN_SPEC2D_C1 / BGNN_SPEC2D_SE_REDUCTION) : 8,
            BGNN_SPEC2D_B1_SE1_W, BGNN_SPEC2D_B1_SE1_SCALE, BGNN_SPEC2D_B1_SE1_B,
            BGNN_SPEC2D_B1_SE2_W, BGNN_SPEC2D_B1_SE2_SCALE, BGNN_SPEC2D_B1_SE2_B
#else
            0, NULL, NULL, NULL, NULL, NULL, NULL
#endif
        },
        {
            BGNN_SPEC2D_C1, BGNN_SPEC2D_C2, 2, 2, 16, 16, 8, 8, 0,
            BGNN_SPEC2D_B2_DW_W, BGNN_SPEC2D_B2_DW_SCALE, BGNN_SPEC2D_B2_DW_B,
            BGNN_SPEC2D_B2_PW_W, BGNN_SPEC2D_B2_PW_SCALE, BGNN_SPEC2D_B2_PW_B,
            0, NULL, NULL, NULL, NULL, NULL, NULL
        },
        {
            BGNN_SPEC2D_C2, BGNN_SPEC2D_C2, 1, 1, 8, 8, 8, 8, 1,
            BGNN_SPEC2D_B3_DW_W, BGNN_SPEC2D_B3_DW_SCALE, BGNN_SPEC2D_B3_DW_B,
            BGNN_SPEC2D_B3_PW_W, BGNN_SPEC2D_B3_PW_SCALE, BGNN_SPEC2D_B3_PW_B,
#if BGNN_SPEC2D_USE_SE
            (BGNN_SPEC2D_C2 / BGNN_SPEC2D_SE_REDUCTION) > 8 ? (BGNN_SPEC2D_C2 / BGNN_SPEC2D_SE_REDUCTION) : 8,
            BGNN_SPEC2D_B3_SE1_W, BGNN_SPEC2D_B3_SE1_SCALE, BGNN_SPEC2D_B3_SE1_B,
            BGNN_SPEC2D_B3_SE2_W, BGNN_SPEC2D_B3_SE2_SCALE, BGNN_SPEC2D_B3_SE2_B
#else
            0, NULL, NULL, NULL, NULL, NULL, NULL
#endif
        },
        {
            BGNN_SPEC2D_C2, BGNN_SPEC2D_C3,
            BGNN_SPEC2D_KEEP_FREQ_RES ? 1 : 2, 2,
            8, 8,
            BGNN_SPEC2D_KEEP_FREQ_RES ? 8 : 4, 4,
            0,
            BGNN_SPEC2D_B4_DW_W, BGNN_SPEC2D_B4_DW_SCALE, BGNN_SPEC2D_B4_DW_B,
            BGNN_SPEC2D_B4_PW_W, BGNN_SPEC2D_B4_PW_SCALE, BGNN_SPEC2D_B4_PW_B,
            0, NULL, NULL, NULL, NULL, NULL, NULL
        },
        {
            BGNN_SPEC2D_C3, BGNN_SPEC2D_C3, 1, 1,
            BGNN_SPEC2D_KEEP_FREQ_RES ? 8 : 4, 4,
            BGNN_SPEC2D_KEEP_FREQ_RES ? 8 : 4, 4,
            1,
            BGNN_SPEC2D_B5_DW_W, BGNN_SPEC2D_B5_DW_SCALE, BGNN_SPEC2D_B5_DW_B,
            BGNN_SPEC2D_B5_PW_W, BGNN_SPEC2D_B5_PW_SCALE, BGNN_SPEC2D_B5_PW_B,
#if BGNN_SPEC2D_USE_SE
            (BGNN_SPEC2D_C3 / BGNN_SPEC2D_SE_REDUCTION) > 8 ? (BGNN_SPEC2D_C3 / BGNN_SPEC2D_SE_REDUCTION) : 8,
            BGNN_SPEC2D_B5_SE1_W, BGNN_SPEC2D_B5_SE1_SCALE, BGNN_SPEC2D_B5_SE1_B,
            BGNN_SPEC2D_B5_SE2_W, BGNN_SPEC2D_B5_SE2_SCALE, BGNN_SPEC2D_B5_SE2_B
#else
            0, NULL, NULL, NULL, NULL, NULL, NULL
#endif
        }
    };

    float *pool = ws->u.spec2d.pool;
    int bi;

    spec2d_stem_forward(mel_map, pool);

    for (bi = 0; bi < 6; ++bi) {
        const bgnn_ds_block_t *blk = &blocks[bi];
        const int in_elems = blk->in_ch * blk->in_h * blk->in_w;
        const int dw_elems = blk->in_ch * blk->out_h * blk->out_w;
        const int out_hw = blk->out_h * blk->out_w;
        float *dw_buf = pool + in_elems;

        dwconv3x3_relu(
            pool,
            dw_buf,
            blk->in_ch,
            blk->in_h,
            blk->in_w,
            blk->stride_h,
            blk->stride_w,
            blk->out_h,
            blk->out_w,
            blk->dw_w,
            blk->dw_scale,
            blk->dw_b
        );
        if (blk->use_res) {
            float *y_blk = dw_buf + dw_elems;
            pwconv1x1_relu(
                dw_buf,
                y_blk,
                blk->in_ch,
                blk->out_ch,
                out_hw,
                blk->pw_w,
                blk->pw_scale,
                blk->pw_b
            );
            apply_se_and_residual(blk, pool, y_blk, ws->u.spec2d.se_buf, out_hw);
        } else {
            pwconv1x1_relu(
                dw_buf,
                pool,
                blk->in_ch,
                blk->out_ch,
                out_hw,
                blk->pw_w,
                blk->pw_scale,
                blk->pw_b
            );
        }
    }

    {
        const int f_final = BGNN_SPEC2D_KEEP_FREQ_RES ? 8 : 4;
        const int t_final = 4;
        const float inv_t = 1.0f / (float)t_final;
        float *out_mean = ws->spec2d_emb;
        float *out_max = ws->spec2d_emb + BGNN_SPEC2D_C3;
        int c, f, t;

        for (c = 0; c < BGNN_SPEC2D_C3; ++c) {
            const float *xc = pool + (size_t)c * (size_t)(f_final * t_final);
            const int8_t *w_m = BGNN_SPEC2D_POOL_MEAN_W + (size_t)c * (size_t)f_final;
            const int8_t *w_x = BGNN_SPEC2D_POOL_MAX_W + (size_t)c * (size_t)f_final;
            float acc_m = 0.0f;
            float acc_x = 0.0f;

            for (f = 0; f < f_final; ++f) {
                const float *xf = xc + (size_t)f * (size_t)t_final;
                float sum_t = xf[0];
                float max_t = xf[0];
                for (t = 1; t < t_final; ++t) {
                    const float v = xf[t];
                    sum_t += v;
                    if (v > max_t) {
                        max_t = v;
                    }
                }
                acc_m += (sum_t * inv_t) * (float)w_m[f];
                acc_x += max_t * (float)w_x[f];
            }
            acc_m = acc_m * BGNN_SPEC2D_POOL_MEAN_SCALE[c] + BGNN_SPEC2D_POOL_MEAN_B[c];
            acc_x = acc_x * BGNN_SPEC2D_POOL_MAX_SCALE[c] + BGNN_SPEC2D_POOL_MAX_B[c];
            out_mean[c] = (acc_m > 0.0f) ? acc_m : 0.0f;
            out_max[c] = (acc_x > 0.0f) ? acc_x : 0.0f;
        }
    }
}
#endif

int bgnn_infer_int8(
    const bgnn_graph_t *graph,
    const uint8_t *mel_map,
    bgnn_workspace_t *ws,
    float out_logits[BGNN_NUM_CLASSES]
) {
    int n_nodes;
    int offset = 0;
    float clf_in[BGNN_CLF_IN_DIM];

    if (graph == NULL || ws == NULL || out_logits == NULL || graph->x == NULL || graph->num_nodes <= 0) {
        return -1;
    }
    if (graph->num_edges > 0 && (graph->edge_src == NULL || graph->edge_dst == NULL || graph->edge_attr == NULL)) {
        return -1;
    }
#if BGNN_USE_SPEC2D
    if (mel_map == NULL) {
        return -1;
    }
#else
    (void)mel_map;
#endif

    n_nodes = (graph->num_nodes < BGNN_MAX_PEAKS) ? graph->num_nodes : BGNN_MAX_PEAKS;

    run_gnn_branch(graph, ws, n_nodes);

#if BGNN_USE_SPEC2D
    run_spec2d_branch(mel_map, ws);
#endif

    memcpy(clf_in + offset, ws->gnn_emb, (2 * BGNN_HIDDEN_CHANNELS) * sizeof(float));
    offset += 2 * BGNN_HIDDEN_CHANNELS;
#if BGNN_USE_SPEC2D
    memcpy(clf_in + offset, ws->spec2d_emb, BGNN_SPEC2D_OUT_DIM * sizeof(float));
    offset += BGNN_SPEC2D_OUT_DIM;
#endif

    matvec_int8(
        BGNN_CLS_1_W,
        BGNN_CLS_1_SCALE,
        BGNN_CLS_1_B,
        clf_in,
        ws->cls_buf,
        BGNN_HEAD_DIM,
        offset,
        1
    );
    matvec_int8(
        BGNN_CLS_2_W,
        BGNN_CLS_2_SCALE,
        BGNN_CLS_2_B,
        ws->cls_buf,
        out_logits,
        BGNN_NUM_CLASSES,
        BGNN_HEAD_DIM,
        0
    );
    return 0;
}

int bgnn_argmax(const float *logits, int n) {
    int best_idx = 0;
    int i;
    if (logits == NULL || n <= 0) {
        return -1;
    }
    for (i = 1; i < n; ++i) {
        if (logits[i] > logits[best_idx]) {
            best_idx = i;
        }
    }
    return best_idx;
}
