// ABI + correctness regression test for LCVDB NEON kernels.
//
// Verifies that lcvdb_dot_i8 and lcvdb_dot_i8_batch4 preserve the
// AAPCS64 callee-saved vector registers v8-v15, and that their results are
// correct. Run with `make abi` on AArch64 Linux or Android (via adb).

    .section .rodata
    .align 3
sentinel:  .quad 0x5a5a5a5a5a5a5a5a
m_ok:      .ascii "PASS: ABI preserved and results correct\n"
l_ok = . - m_ok
m_abi:     .ascii "FAIL: callee-saved vector register clobbered\n"
l_abi = . - m_abi
m_res:     .ascii "FAIL: wrong dot product result\n"
l_res = . - m_res

    .section .data
    .align 6
q:   .fill 48, 1, 1
c0:  .fill 48, 1, 2
c1:  .fill 48, 1, 3
c2:  .fill 48, 1, 4
c3:  .fill 48, 1, 5
out: .fill 16, 1, 0

    .macro CHECK_D reg
    fmov x2, \reg
    adrp x3, sentinel
    add  x3, x3, :lo12:sentinel
    ldr  x3, [x3]
    cmp  x2, x3
    b.ne 90f
    .endm

    .macro CHECK_W reg, expected
    mov  w6, #\expected
    cmp  \reg, w6
    b.ne 91f
    .endm

    .text
    .global _start
_start:
    // Fill v8-v15 with a known sentinel.
    movi v8.16b,  #0x5a
    movi v9.16b,  #0x5a
    movi v10.16b, #0x5a
    movi v11.16b, #0x5a
    movi v12.16b, #0x5a
    movi v13.16b, #0x5a
    movi v14.16b, #0x5a
    movi v15.16b, #0x5a

    // dot_i8(q, c0) == 48 * 1 * 2 == 96
    adrp x0, q
    add  x0, x0, :lo12:q
    adrp x1, c0
    add  x1, x1, :lo12:c0
    bl   lcvdb_dot_i8

    CHECK_D d8
    CHECK_D d9
    CHECK_D d10
    CHECK_D d11
    CHECK_D d12
    CHECK_D d13
    CHECK_D d14
    CHECK_D d15
    CHECK_W w0, 96

    // batch4(q, c0, c1, c2, c3, out)
    adrp x0, q
    add  x0, x0, :lo12:q
    adrp x1, c0
    add  x1, x1, :lo12:c0
    adrp x2, c1
    add  x2, x2, :lo12:c1
    adrp x3, c2
    add  x3, x3, :lo12:c2
    adrp x4, c3
    add  x4, x4, :lo12:c3
    adrp x5, out
    add  x5, x5, :lo12:out

    bl   lcvdb_dot_i8_batch4

    CHECK_D d8
    CHECK_D d9
    CHECK_D d10
    CHECK_D d11
    CHECK_D d12
    CHECK_D d13
    CHECK_D d14
    CHECK_D d15

    adrp x5, out
    add  x5, x5, :lo12:out
    ldr  w0, [x5]
    ldr  w1, [x5, #4]
    ldr  w2, [x5, #8]
    ldr  w3, [x5, #12]
    CHECK_W w0, 96
    CHECK_W w1, 144
    CHECK_W w2, 192
    CHECK_W w3, 240

    // Success
    mov  x0, #1
    adrp x1, m_ok
    add  x1, x1, :lo12:m_ok
    mov  x2, #l_ok
    mov  x8, #64
    svc  #0
    mov  x0, #0
    b    exit

90: // ABI failure
    mov  x0, #1
    adrp x1, m_abi
    add  x1, x1, :lo12:m_abi
    mov  x2, #l_abi
    mov  x8, #64
    svc  #0
    mov  x0, #1
    b    exit

91: // result failure
    mov  x0, #1
    adrp x1, m_res
    add  x1, x1, :lo12:m_res
    mov  x2, #l_res
    mov  x8, #64
    svc  #0
    mov  x0, #1

exit:
    mov  x8, #93
    svc  #0
