/* Offline replay of the saved decision operands on the arm64 host.
 * Use the pinned CPU dot-product primitive and explicitly round the
 * running vector. No model, tokenizer, decoding or callback needed. */
#include "ggml-cpu.h"
#include <arm_neon.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { D=64, MAX=120, COUNT=64 };
typedef struct {
    ggml_fp16_t q[D], k[MAX][D], v[MAX][D];
    float output[D];
} operand;

static operand a[COUNT];

static void read_head(FILE *f, operand *h, int rows) {
    float q[D];
    assert(fread(q,sizeof(q),1,f) == 1);
    ggml_fp32_to_fp16_row(q,h->q,D);
    for (int j = 0; j < rows; ++j) {
        assert(fread(h->k[j],sizeof(h->k[j]),1,f) == 1);
        assert(fread(h->v[j],sizeof(h->v[j]),1,f) == 1);
    }
    assert(fread(h->output,sizeof(h->output),1,f) == 1);
}

static void evaluate(int i, int j, int rows, int pos, ggml_vec_dot_t dot) {
    float sum = 0, maximum = -INFINITY;
    float16x8_t acc[D/8] = {0};
    printf("[%d,%d,[",i,j);
    for (int t = 0; t < rows; ++t) {
        float z;
        dot(D,&z,0,a[j].k[t],0,a[i].q,0,1);
        z /= 8;
        assert(isfinite(z));
        printf("%s%.9g",t ? "," : "",z);
        if (i != j) {
            if (t == pos+7) break;
            continue;
        }
        float old = maximum;
        if (z > maximum) maximum = z;
        float scale = expf(old-maximum), weight = expf(z-maximum);
        sum = fmaf(sum,scale,weight);
        for (int k = 0; k < D/8; ++k) {
            float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(a[j].v[t]+8*k));
            acc[k] = vfmaq_f16(vmulq_f16(acc[k],vdupq_n_f16(scale)),v,vdupq_n_f16(weight));
        }
    }
    int different = 0;
    if (i == j) {
        for (int k = 0; k < D; ++k) {
            float coordinate = (float)acc[k/8][k%8]*(1.0f/sum);
            different += memcmp(&coordinate,a[i].output+k,sizeof(float)) != 0;
        }
    }
    printf("],%d]\n",different);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    FILE *f = fopen(argv[1],"rb");
    assert(f);
    const struct ggml_type_traits_cpu *t = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    assert(t && t->vec_dot_type == GGML_TYPE_F16);
    for (int i = 0; i < COUNT; ++i) read_head(f,a+i,i < 32 ? 118 : 120);
    assert(getc(f) == EOF && !ferror(f) && !fclose(f));
    for (int i = 0; i < COUNT; ++i) {
        /* Own, label-swapped, changed requested bus, and both.
         * The five low bits in study.py are t, a, r, s, bus. */
        for (int m = 0; m < 4; ++m)
            evaluate(i,i^((m&1)*18)^(m>>1),i < 32 ? 118 : 120,i < 32 ? 75 : 77,t->vec_dot);
    }
    return fflush(stdout);
}
