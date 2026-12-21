#include "moltar_evidence.h"
#include <inttypes.h>
#include <stdio.h>

int main(void) {
    const double x[MEV_ALIGNED_DIM] = {
        1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
        .9394925534725189, .9184281826019287, .9621520638465881, .01618070857555785,
        .8333333333333334, 1.041453874828161, .9394925534725189, .9394925534725189
    };
    int32_t margin;
    size_t index;
    if (mev_score(MEV_ALIGNED_V1, x, MEV_ALIGNED_DIM, &margin) != MEV_OK || margin != 4068) return 1;
    if (mev_decide(MEV_ALIGNED_V1, &margin, 1, &index) != MEV_SELECT || index != 0) return 1;
    printf("precomputed: %" PRId32 ", index %zu\n", margin, index);
    return 0;
}
