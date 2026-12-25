/* pulse.Circuit._evaluate for one scalar input. No token, location,
   prompt, gate or reference semantics. */
#include <assert.h>
#include <stdint.h>
void evaluate(int width,int n,const int32_t *ops,uint8_t *v) {
    assert(v[0]==0 && v[1]==1);
    for(int i=0;i<n;i++) {
        int a=ops[3*i],b=ops[3*i+1],delay=ops[3*i+2];
        int k=2+width+i;
        assert(a>=0 && a<k && b>=0 && b<k && (delay==2 || delay==3));
        v[k]=delay==2 ? (v[a]&v[b]) : (v[a]^v[b]);
    }
}
