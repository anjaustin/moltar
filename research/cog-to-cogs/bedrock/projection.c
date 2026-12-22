/* Scalar audit of the tied Q6_K output matrix. No llama or ggml linkage.
 * argv: model, byte offset, archived layer rows, archived logits, # rows, stride.
 * Uses the final 1024 floats of each input row. All records are little endian. */
#include <assert.h>
#include <fenv.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { WIDTH=1024, VOCAB=65536, GROUP=256, BYTES=210, BLOCKS=WIDTH/GROUP };

/* Finite IEEE binary16 decoded using exact powers of two. */
static float half(const uint8_t *p) {
    int raw = p[0] | p[1]<<8, e = (raw>>10)&31;
    assert(e!=31);
    float value = ldexpf((raw&1023)+(e ? 1024 : 0), e ? e-25 : -24);
    return raw & 32768 ? -value : value;
}

static int unpack(const uint8_t *p, int i) {
    int lo = p[64*(i/128)+i%64] >> (4*((i/64)%2));
    int hi = p[128+32*(i/128)+i%32] >> (2*((i/32)%4));
    int scale = (int8_t)p[192+i/16];
    return (((lo&15) | ((hi&3)<<4))-32)*scale;
}

typedef struct {
    float scale;
    int8_t x[GROUP];
} group;

static group encode(const float *x) {
    group out = {0};
    float peak = 0;
    for (int i=0; i<GROUP; ++i) {
        assert(isfinite(x[i]));
        if (fabsf(x[i]) > fabsf(peak)) peak = x[i];
    }
    if (peak) {
        float factor = -127.0f/peak;
        out.scale = 1.0f/factor;
        for (int i=0; i<GROUP; ++i) {
            long n = lrintf(factor*x[i]);
            assert(n>=-127 && n<=127);
            out.x[i] = (int8_t)n;
        }
    }
    return out;
}

static void audit(const uint8_t *matrix, const float *x, const float *scores, int a, int b) {
    int fused_diff=0, separate_diff=0, best=0, dense_best=0;
    double max_error=0, dense_max=-INFINITY, dense_a=0, dense_b=0;
    group packed[BLOCKS];
    for (int k=0;k<BLOCKS;++k) packed[k]=encode(x+GROUP*k);
    printf("{\"terms\":[");
    for (int j=0; j<VOCAB; ++j) {
        double dense = 0;
        float fused=0, separate=0;
        if (j==a || j==b) printf("%s[%d",j==(a<b?a:b)?"":",",j);
        for (int k=0; k<BLOCKS; ++k) {
            const uint8_t *p = matrix+BYTES*(BLOCKS*j+k);
            float unit = half(p+208);
            int32_t sum=0;
            double part=0;
            for (int i=0;i<GROUP;++i) {
                int w=unpack(p,i);
                sum += w*(int)packed[k].x[i];
                part += (double)x[GROUP*k+i]*w;
            }
            dense += part*unit;
            float scale = packed[k].scale*unit;
            fused = fmaf(scale,(float)sum,fused);
            separate += scale*(float)sum;
            if (j==a || j==b) printf(",[%d,%.17g,%.17g]",sum,(double)unit,(double)packed[k].scale);
        }
        if (j==a || j==b) putchar(']');
        assert(isfinite(scores[j]) && isfinite(dense));
        fused_diff += !!memcmp(&fused,scores+j,sizeof(float));
        separate_diff += !!memcmp(&separate,scores+j,sizeof(float));
        if (scores[j]>scores[best]) best=j;
        if (dense>dense_max) { dense_best=j; dense_max=dense; }
        if (j==a) dense_a=dense;
        if (j==b) dense_b=dense;
        max_error=fmax(max_error,fabs(scores[j]-dense));
    }
    printf("],\"fused_diff\":%d,\"separate_diff\":%d,\"best\":%d,\"dense_best\":%d,"
           "\"max_error\":%.17g,\"a\":%.17g,\"b\":%.17g,\"dense_a\":%.17g,\"dense_b\":%.17g}\n",
           fused_diff,separate_diff,best,dense_best,max_error,(double)scores[a],(double)scores[b],dense_a,dense_b);
}

int main(int argc, char **argv) {
    if (argc!=7) return 2;
    assert(sizeof(float)==4 && fegetround()==FE_TONEAREST);
    const uint16_t one=1;
    assert(*(const uint8_t *)&one==1);
    FILE *weights=fopen(argv[1],"rb"), *states=fopen(argv[3],"rb"), *scores=fopen(argv[4],"rb");
    assert(weights && states && scores);
    size_t n=BYTES*BLOCKS*VOCAB;
    uint8_t *matrix=malloc(n);
    assert(matrix && !fseek(weights,strtol(argv[2],NULL,10),SEEK_SET) && fread(matrix,1,n,weights)==n);
    int rows=atoi(argv[5]), stride=atoi(argv[6]);
    assert(rows>0 && stride>0 && stride<=64);
    float x[WIDTH], logits[VOCAB];
    for (int j=0; j<rows; ++j) {
        int a,b;
        assert(scanf("%d%d",&a,&b)==2 && a!=b && a>=0 && b>=0 && a<VOCAB && b<VOCAB);
        assert(!fseek(states,(stride-1)*WIDTH*sizeof(float),SEEK_CUR));
        assert(fread(x,sizeof(float),WIDTH,states)==WIDTH && fread(logits,sizeof(float),VOCAB,scores)==VOCAB);
        audit(matrix,x,logits,a,b);
    }
    assert(fgetc(states)==EOF && feof(states) && fgetc(scores)==EOF && feof(scores));
    free(matrix);
    return fclose(states) || fclose(scores) || fclose(weights) || fflush(stdout);
}
