"""Offline check of the build-pinned FDVT library's initialization and frame calls.

No device access. The allocator, cache operations, open and ioctl calls are
simulated; the emulator never computes an AIE result.
"""

import io
import struct

import unicorn as uc
from devonn import CONFIG, FACTORY, PINNED, digest
from elftools.elf.elffile import ELFFile
from unicorn import arm64_const as arm

SIZES = (224, 68928, 1232, 576, 1693440, 18785280, 1090272, 186368, 296192)
BASES = tuple(0x10000000 + i * 0x2000000 for i in range(len(SIZES)))
INITIAL = (
    "97434b0e2dc9a60c92e008ed8a8dd4e878b3be5df5fc4c941ed5b78944919950",
    "c8f7c43155444b53e3a83f39a76f548d5aa56c964db12377d942c03844ff192d",
    "81b3032ce1eae4002476b436fbcd1290e68ed51c0f1e6b0d74c82bf7e66e92fa",
    "2c14387056c9b6322bc9ada92c4cd9bfea73c8679d7cf71f599aeb45799189ca",
)


def require(ok, what):
    if not ok:
        raise ValueError(f"unexpected vendor {what}")


def relocate(cpu, elf, symbols):
    """This ELF has one APS2 group, signed offset/addend deltas and no shared fields."""
    data = elf.get_section_by_name(".rela.dyn").data()
    require(data[:4] == b"APS2", "relocation magic")
    stream = iter(data[4:])

    def sleb():
        value = shift = 0
        for b in stream:
            value |= (b & 127) << shift
            shift += 7
            if b < 128:
                return value - (1 << shift) if b & 64 else value
        raise ValueError("truncated APS2 group")

    count, offset, group, flags = (sleb() for _ in range(4))
    require(count == group == 115 and flags == 8, "relocation grouping")
    addend = 0
    for _ in range(count):
        offset += sleb()
        info = sleb()
        addend += sleb()
        require(info & 0xFFFFFFFF in (257, 1025), "relocation type")
        value = symbols.get_symbol(info >> 32)["st_value"] + addend
        cpu.mem_write(offset, struct.pack("<Q", value))


def emulate(path, *, yuyv=None, patch=None):
    image = path.read_bytes()
    require(digest(image) == PINNED["/vendor/lib64/mt6855/libmtkcam_fdvt.so"], "ELF digest")
    elf = ELFFile(io.BytesIO(image))
    cpu = uc.Uc(uc.UC_ARCH_ARM64, uc.UC_MODE_ARM)
    cpu.ctl_set_cpu_model(arm.UC_CPU_ARM64_MAX)
    cpu.mem_map(0, 0x400000)
    for segment in elf.iter_segments():
        if segment["p_type"] == "PT_LOAD":
            cpu.mem_write(segment["p_vaddr"], segment.data())
    symbols = elf.get_section_by_name(".dynsym")
    local = {s.name: s["st_value"] for s in symbols.iter_symbols()}
    relocate(cpu, elf, symbols)
    plt = elf.get_section_by_name(".plt")
    imports = {
        plt["sh_addr"] + 32 + i*16: symbols.get_symbol(r["r_info_sym"]).name
        for i, r in enumerate(elf.get_section_by_name(".rela.plt").iter_relocations())
    }
    regs = [arm.UC_ARM64_REG_X0 + i for i in range(8)]
    requests, allocations, queued, cache_ops = [], [], [], []

    def put(address, fmt, *args):
        cpu.mem_write(address, struct.pack("<" + fmt, *args))

    def get(address, fmt):
        return struct.unpack("<" + fmt, cpu.mem_read(address, struct.calcsize("<" + fmt)))

    def intercept(_, pc, _size, _context):
        name = imports[pc]
        a, b, c, d, e = (cpu.reg_read(reg) for reg in regs[:5])
        result = 0
        if name == "_Z15FDVT_Imem_allocjPiPPhPmi":
            index = len(allocations)
            require(e == 0 and index < len(SIZES) and a == SIZES[index], "allocation")
            addr = BASES[index]
            cpu.mem_map(addr, (a + 4095) & -4096)
            allocations.append(a)
            put(b, "I", 11 + index)
            put(c, "Q", addr)
            put(d, "Q", addr)
        elif local[name]:
            cpu.reg_write(arm.UC_ARM64_REG_PC, local[name])
            return
        elif name == "memset":
            if c:
                cpu.mem_write(a, bytes([b & 255]) * c)
            result = a
        elif name in ("memcpy", "strncpy"):
            if c:
                data = bytes(cpu.mem_read(b, c))
                if name == "strncpy":
                    data = data.split(b"\0", 1)[0].ljust(c, b"\0")
                cpu.mem_write(a, data)
            result = a
        elif name == "strlen":
            result = len(bytes(cpu.mem_read(a, 128)).split(b"\0", 1)[0])
        elif name == "malloc":
            require(a == 12544, "driver size")
            result = 0x200000
        elif name == "__open_2":
            require(cpu.mem_read(a, 17) == b"/dev/camera-fdvt\0", "node")
            result = 10
        elif name == "gettimeofday":
            put(a, "qq", 1, 0)
        elif name == "ioctl":
            require(a == 10, "FDVT file descriptor")
            requests.append(b)
            if b == 0xC0104E09:
                count, job = get(c, "QQ")
                require(count == 1 and get(job + 56, "II") == (96, 3), "loop counts")
                require(get(job + 64, "3Q") == (0x120000, 0x160000, 0x161000), "result association")
                check_empty_outputs()
                queued.append(bytes(cpu.mem_read(job, 320)))
            elif b == 0x40204E05:
                require(get(c + 8, "II") == (1, 1000), "wait flags and deadline")
            elif b == 0xC0104E0C:
                # Return only the submitted job metadata. No DMA or computed results.
                count, output = get(c, "QQ")
                require(count == 0 and len(queued) == 1, "dequeue state")
                cpu.mem_write(output, queued.pop())
                put(c, "I", 1)
        elif name not in ("__cxa_atexit", "property_get_int32", "property_get", "atoi",
                          "pthread_mutex_init", "pthread_mutex_lock", "pthread_mutex_unlock",
                          "atrace_get_enabled_tags"):
            raise ValueError(f"unhandled library call: {name}")
        cpu.reg_write(regs[0], result)
        cpu.reg_write(arm.UC_ARM64_REG_PC, cpu.reg_read(arm.UC_ARM64_REG_LR))

    cpu.hook_add(uc.UC_HOOK_CODE, intercept, begin=min(imports), end=max(imports))

    def call(pc, *args):
        for reg, value in zip(regs, args):
            cpu.reg_write(reg, value)
        cpu.reg_write(arm.UC_ARM64_REG_TPIDR_EL0, 0x180000)
        cpu.reg_write(arm.UC_ARM64_REG_SP, 0x3F0000)
        cpu.reg_write(arm.UC_ARM64_REG_LR, 0x3FF000)
        cpu.emu_start(pc, 0x3FF000, count=5_000_000)
        require(cpu.reg_read(arm.UC_ARM64_REG_PC) == 0x3FF000, "call termination")
        return cpu.reg_read(regs[0])

    def buffer(i):
        return bytes(cpu.mem_read(BASES[i], SIZES[i]))

    def check_empty_outputs():
        # The vendor enqueue path clears the entire resizer allocation. The
        # feature allocation retains its original sentinel, including loops 64–66.
        require(buffer(4) == bytes(SIZES[4]), "resizer reset")
        require(buffer(5) == b"\xa5" * SIZES[5], "feature writes in userspace")

    # Addresses in the pinned ELF: FDVT initializer, getInstance, init, enque.
    call(0xC7920)
    driver = call(0xBB388)
    put(0x100000, "6H4I", 640, 960, 0xFFC0, 504, 640, 0, 0, 0, 0, 1)
    cpu.mem_write(0x100100, b"MoltarAIE\0")
    require(call(0xC4568, driver, 0x100000, 0x100100) == 1, "init")
    require(get(0x10000C, "II") == (1946050, 1929401), "version")
    require(tuple(allocations) == SIZES, "buffer set")
    require(tuple(digest(buffer(i)) for i in range(4)) == INITIAL, "initial tables")
    factory = buffer(6)
    require(digest(factory) == FACTORY, "factory coefficients")

    # Negative control: the library gets its normal input, mapping and coefficients,
    # but no kernel or accelerator ever writes to the two readback allocations.
    if yuyv is None:
        yuyv = b"\x80" * (480*360*2)
    require(len(yuyv) == 480*360*2, "frame size")
    cpu.mem_map(0x60000000, 0x55000)
    cpu.mem_write(0x60000000, yuyv)
    if patch is not None:
        require(len(patch) == 5152, "patch size")
        cpu.mem_write(BASES[6] + 326400, patch)
    submitted = buffer(6)
    for i in (4, 5):
        cpu.mem_write(BASES[i], b"\xa5" * SIZES[i])

    # The two IMEM calls during dequeue synchronize the detector result buffer.
    # Replace those cache operations with successful returns, recording the target.
    put(local["g_FdvtImemDrv"], "Q", 0x190000)
    put(0x190000, "Q", 0x190100)
    put(0x190150, "QQ", 0x190200, 0x190204)

    def sync(_, pc, _size, _context):
        require(cpu.reg_read(regs[1]) == local["Imem_FD_DMA_Result_hw"], "cache target")
        cache_ops.append(pc)
        cpu.reg_write(regs[0], 0)
        cpu.reg_write(arm.UC_ARM64_REG_PC, cpu.reg_read(arm.UC_ARM64_REG_LR))

    cpu.hook_add(uc.UC_HOOK_CODE, sync, begin=0x190200, end=0x190204)
    frame = 0x110000
    put(frame, "II6H", 0, 3, 480, 360, 960, 480, 360, 3)
    put(frame + 64, "QQ", 0x60000000, 0)
    put(frame + 112, "3Q", 0x120000, 0x160000, 0x161000)
    put(0x101000, "3Q", frame, frame + 184, frame + 184)
    require(call(0xC54B4, driver, 0x101000) == 1, "enqueue")
    require(requests == [0x4E00, 0xC0104E09], "driver requests")
    require(digest(b"".join(buffer(i) for i in range(4))) == CONFIG, "frame tables")
    require(buffer(6) == submitted, "coefficient mutation")
    inputs = (BASES[4], BASES[4] + 322560, BASES[4] + 2*322560, 0)
    for i, (start, size, output) in enumerate(((326400, 240, 0x295800), (326880, 1168, 0x3D0800),
                                               (329216, 1168, 0x432F00))):
        row = get(BASES[1] + (64+i)*192, "48I")
        require(row[27:31] == inputs, "feature source")
        require(row[31] == BASES[5] + output, "feature destination")
        inputs = (row[31], 0, 0, 0)
        require(row[35:37] == (BASES[6] + start, BASES[6] + start + size), "kernel read ports")
        require(row[25] + 1 == size, "kernel size")

    require(call(0xC51CC, driver, 1, 1000) == 1, "wait")
    returned = 0x111000
    put(0x100200, "3Q", returned, returned, returned + 32*184)
    require(call(0xC5BD4, driver, 0x100200) == 1, "dequeue")
    require(requests == [0x4E00, 0xC0104E09, 0x40204E05, 0xC0104E0C] and not queued, "completion calls")
    require(cache_ops == [0x190200, 0x190204], "dequeue cache operations")
    require(get(0x100200, "2Q") == (returned, returned + 184), "dequeue length")
    for offset, fmt in ((0, "IIHH"), (18, "H"), (64, "Q"), (112, "3Q")):
        require(get(returned + offset, fmt) == get(frame + offset, fmt), "dequeued frame association")
    check_empty_outputs()
    return factory
