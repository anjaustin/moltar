/* Rebuild the minute attention outputs directly from the recorded inputs.
 * No model, graph, collector code or answer labels. */
#include "ggml-cpu.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

extern double ggml_vec_soft_max_f32(int, float *, const float *, float);
enum { N=113, H=16, D=64, TILE=16 };
typedef float head[D];
typedef struct {
    head residual[2][H], q[2][H];
    ggml_fp16_t k[N][H/2][D], v[N][H/2][D];
} source;
typedef struct {
    head out[2][H];
    ggml_fp16_t keys[2][D];
} observation;
static source sides[2];
static observation seen[2][29];
static int checked;

static int take(int pos,int arm,int value) {
    if (arm>=12) {
        int clock=arm>=20 && ((pos>=75 && pos<=77) || (pos>=82 && pos<=84));
        return (clock || pos==77 || pos==84) && ((arm-12)&(1<<value));
    }
    int dist=pos-(pos>=79 ? 79 : 71);
    if (arm<0 || dist<0 || dist>4) return 0;
    if (arm==8 || arm==9) return arm-8==value;
    if (arm==10 || arm==11) return arm-10==(pos>=79);
    return (arm&(dist==0 ? 1 : dist==1 ? 2 : 4))!=0;
}

static void verify(int side,int arm,int n,int h) {
    const struct ggml_type_traits_cpu *cpu=ggml_get_type_traits_cpu(GGML_TYPE_F16);
    assert(cpu && cpu->vec_dot_type==GGML_TYPE_F16);
    int end=n==0 ? 77 : 84;
    ggml_fp16_t q[D];
    ggml_fp32_to_fp16_row(sides[side].q[n][h],q,D);
    float peak=-INFINITY,denom=0;
    head total={0};
    for (int base=0;base<=end;base+=TILE) {
        float z[TILE],terms[TILE],before=peak;
        for (int j=0;j<TILE;j++) {
            int pos=base+j;
            const source *from=sides+(side^take(pos,arm,0));
            cpu->vec_dot(D,z+j,0,from->k[pos][h/2],0,q,0,1);
            z[j]=pos<=end ? z[j]*0.125f : -INFINITY;
            peak=fmaxf(peak,z[j]);
        }
        float scale=expf(before-peak);
        for (int j=0;j<D;j++) total[j]*=scale;
        denom=(float)((double)(denom*scale)+ggml_vec_soft_max_f32(TILE,terms,z,peak));
        for (int j=0;j<TILE && base+j<=end;j++) {
            int pos=base+j;
            const source *from=sides+(side^take(pos,arm,1));
            head val;
            ggml_fp16_to_fp32_row(from->v[pos][h/2],val,D);
            for (int d=0;d<D;d++) total[d]=fmaf(terms[j],val[d],total[d]);
        }
    }
    for (int d=0;d<D;d++) total[d]*=1.0f/denom;
    assert(!memcmp(total,seen[side][arm+1].out[n][h],sizeof(total)));
    checked+=D;
}

int main(int argc,char **argv) {
    assert((argc==2 || (argc==3 && !strcmp(argv[2],"--controls"))));
    assert(sizeof(source)==247808 && sizeof(observation)==8448);
    FILE *file=fopen(argv[1],"rb");
    assert(file);
    int pairs=argc==3 ? 2 : 46;
    for (int j=0;j<pairs;j++) {
        for (int d=0;d<2;d++) assert(fread(seen[d],sizeof(observation),1,file)==1);
        assert(fread(sides,sizeof(sides),1,file)==1);
        for (int d=0;d<2;d++) {
            assert(fread(seen[d]+1,sizeof(observation),28,file)==28);
            for (int arm=-1;arm<28;arm++) for (int n=0;n<2;n++) for (int h=0;h<H;h++)
                verify(d,arm,n,h);
        }
    }
    assert(fgetc(file)==EOF && !ferror(file) && !fclose(file));
    printf("%d early minute coordinates reproduced\n",checked);
    return 0;
}
