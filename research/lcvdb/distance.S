// =============================================================================
// L-Cache VDB — NEON Distance Functions
// =============================================================================
// int8 dot product for 48-dimensional vectors.
// Each vector is 48 bytes (fits in 3 NEON registers).
//
// AAPCS64 note: v8-v15 are callee-saved. These routines use only v0-v7 and
// v16-v31 (all caller-saved), so they do not need a prologue/epilogue and
// cannot corrupt a caller's live vector state.
// =============================================================================

#ifdef __APPLE__
#define LCVDB_SYM(name) _##name
#else
#define LCVDB_SYM(name) name
#endif

    .arch armv8-a
    .text
    .align 4

// =============================================================================
// lcvdb_dot_i8
// Compute int8 dot product of two 48D vectors.
//
// Parameters:
//   x0 = pointer to vector A (48 x int8)
//   x1 = pointer to vector B (48 x int8)
//
// Returns:
//   w0 = int32 dot product
//
// Registers used:
//   v0-v2: vector A (3 x 16 x int8)
//   v3-v5: vector B (3 x 16 x int8)
//   v6-v7: intermediate int16 products
//   v16:   int32 accumulator, v17/s17: scalar result
// =============================================================================
    .global LCVDB_SYM(lcvdb_dot_i8)
#ifndef __APPLE__
    .type lcvdb_dot_i8, %function
#endif
LCVDB_SYM(lcvdb_dot_i8):
    // Load vector A: 48 bytes = 3 x 16-byte loads
    ld1     {v0.16b, v1.16b, v2.16b}, [x0]

    // Load vector B: 48 bytes = 3 x 16-byte loads
    ld1     {v3.16b, v4.16b, v5.16b}, [x1]

    // Chunk 0 (dims 0-15): int8 x int8 -> int16
    smull   v6.8h, v0.8b, v3.8b        // dims 0-7
    smull2  v7.8h, v0.16b, v3.16b      // dims 8-15
    // Widen chunk 0 to int32 immediately (avoid int16 overflow)
    saddlp  v16.4s, v6.8h              // 8 x int16 -> 4 x int32
    sadalp  v16.4s, v7.8h              // accumulate

    // Chunk 1 (dims 16-31): int8 x int8 -> int16
    smull   v6.8h, v1.8b, v4.8b        // dims 16-23
    smull2  v7.8h, v1.16b, v4.16b      // dims 24-31
    // Widen and accumulate into int32
    sadalp  v16.4s, v6.8h
    sadalp  v16.4s, v7.8h

    // Chunk 2 (dims 32-47): int8 x int8 -> int16
    smull   v6.8h, v2.8b, v5.8b        // dims 32-39
    smull2  v7.8h, v2.16b, v5.16b      // dims 40-47
    // Widen and accumulate into int32
    sadalp  v16.4s, v6.8h
    sadalp  v16.4s, v7.8h

    // Horizontal reduction: 4 x int32 -> 1 x int32
    addv    s17, v16.4s                 // sum all 4 lanes
    fmov    w0, s17                     // move to general register

    ret
#ifndef __APPLE__
    .size lcvdb_dot_i8, . - lcvdb_dot_i8
#endif


// =============================================================================
// lcvdb_dot_i8_batch4
// Compute dot product of one query against 4 candidate vectors.
//
// Parameters:
//   x0 = pointer to query vector (48 x int8)
//   x1 = pointer to candidate 0 vector (48 x int8)
//   x2 = pointer to candidate 1 vector
//   x3 = pointer to candidate 2 vector
//   x4 = pointer to candidate 3 vector
//   x5 = output array of 4 int32 scores
//
// Returns:
//   out[0..3] = dot products with candidates 0..3
//
// All vector registers used are caller-saved (v0-v7, v16-v19, v20).
// =============================================================================
    .global LCVDB_SYM(lcvdb_dot_i8_batch4)
#ifndef __APPLE__
    .type lcvdb_dot_i8_batch4, %function
#endif
LCVDB_SYM(lcvdb_dot_i8_batch4):
    // Load query once
    ld1     {v0.16b, v1.16b, v2.16b}, [x0]

    // Candidate 0 (x1)
    ld1     {v3.16b, v4.16b, v5.16b}, [x1]
    smull   v6.8h, v0.8b, v3.8b
    smull2  v7.8h, v0.16b, v3.16b
    saddlp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    smull   v6.8h, v1.8b, v4.8b
    smull2  v7.8h, v1.16b, v4.16b
    sadalp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    smull   v6.8h, v2.8b, v5.8b
    smull2  v7.8h, v2.16b, v5.16b
    sadalp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    addv    s16, v20.4s

    // Candidate 1 (x2)
    ld1     {v3.16b, v4.16b, v5.16b}, [x2]
    smull   v6.8h, v0.8b, v3.8b
    smull2  v7.8h, v0.16b, v3.16b
    saddlp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    smull   v6.8h, v1.8b, v4.8b
    smull2  v7.8h, v1.16b, v4.16b
    sadalp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    smull   v6.8h, v2.8b, v5.8b
    smull2  v7.8h, v2.16b, v5.16b
    sadalp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    addv    s17, v20.4s

    // Candidate 2 (x3)
    ld1     {v3.16b, v4.16b, v5.16b}, [x3]
    smull   v6.8h, v0.8b, v3.8b
    smull2  v7.8h, v0.16b, v3.16b
    saddlp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    smull   v6.8h, v1.8b, v4.8b
    smull2  v7.8h, v1.16b, v4.16b
    sadalp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    smull   v6.8h, v2.8b, v5.8b
    smull2  v7.8h, v2.16b, v5.16b
    sadalp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    addv    s18, v20.4s

    // Candidate 3 (x4)
    ld1     {v3.16b, v4.16b, v5.16b}, [x4]
    smull   v6.8h, v0.8b, v3.8b
    smull2  v7.8h, v0.16b, v3.16b
    saddlp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    smull   v6.8h, v1.8b, v4.8b
    smull2  v7.8h, v1.16b, v4.16b
    sadalp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    smull   v6.8h, v2.8b, v5.8b
    smull2  v7.8h, v2.16b, v5.16b
    sadalp  v20.4s, v6.8h
    sadalp  v20.4s, v7.8h
    addv    s19, v20.4s

    // Store results
    str     s16, [x5]
    str     s17, [x5, #4]
    str     s18, [x5, #8]
    str     s19, [x5, #12]

    ret
#ifndef __APPLE__
    .size lcvdb_dot_i8_batch4, . - lcvdb_dot_i8_batch4
    .section .note.GNU-stack,"",%progbits
#endif
