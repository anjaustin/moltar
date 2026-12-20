// One work item owns one complete history. Only this item accesses its trace.
// Per record: ticks, east mask, three north masks; then variable-length rows
// of (external drive, link count, earlier occupancy references).
__kernel void route(__global const uint *programs, __global uint *traces) {
    const size_t lane = get_global_id(0);
    __global const uint *p = programs + 1024*lane;
    __global uint *out = traces + 960*lane;
    uint bits = 0, pending = 0, k = 5;
    for (uint t = 0; t < p[0]; ++t) {
        uint drive = p[k++];
        uint count = p[k++];
        for (uint j = 0; j < count; ++j) {
            uint link = p[k++];
            uint sample = out[3*(link >> 10)];
            drive |= ((sample >> ((link >> 5) & 31)) & 1u) << (link & 31);
        }
        if (drive & pending) return; // unwritten sentinel fails host verification
        uint a = pending | drive;
        uint north = a & ~bits;
        pending = ((a & bits & p[1]) << 1) | ((north & p[2]) << 1)
                | ((north & p[3]) << 2) | ((north & p[4]) << 6);
        bits ^= a;
        out[3*t] = a;
        out[3*t+1] = bits;
        out[3*t+2] = pending;
    }
}
