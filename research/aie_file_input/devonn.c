// One process, one frame, using the XT2311-4 U1TO34.1-157-5 arm64 vendor driver.
// Private ABI. See devonn.md for the two independent sides of each call.
#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <linux/dma-buf.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/system_properties.h>
#include <time.h>
#include <unistd.h>

#define BUILD "motorola/devonn_g_sys/devonn:14/U1TO34.1-157-5/2804ae-5eee1:user/release-keys"
#define LIBDIR "/vendor/lib64/mt6855/"
#define CLIENT "MoltarAIE"

enum { WIDTH = 480, HEIGHT = 360, FRAME_BYTES = WIDTH * HEIGHT * 2 };

typedef struct {
    uint16_t max_w, max_h, threshold, pyramid_w, pyramid_h, pad;
    uint32_t version[2], secure, memory_type;
} Init;

typedef struct {
    uint16_t x0[1024], x1[1024], y0[1024], y1[1024];
    uint16_t landmarks[14][1024];
    int16_t score[1024];
    uint16_t remaining[19][1024];
    uint32_t count;
} Level;

typedef struct {
    Level levels[3];
    uint16_t total;
    void *raw[6];
} Result;

typedef struct {
    uint32_t mode, format;
    uint16_t width, height, pitch, pyramid_w, pyramid_h, levels;
    uint32_t rotate;
    uint32_t roi[5], padding[5];
    uint64_t input, uv;
    uint32_t planes[4], reserved[4];
    Result *result;
    void *attribute, *pose;
    uint8_t tail[48];
} Frame;

// LP64 system libc++ vector. Preallocate so the library never grows the vector.
typedef struct { Frame *begin, *end, *limit; } Frames;
typedef struct {
    uint32_t size;
    int fd;
    uint64_t reserved;
    uint8_t *cpu;
    uint64_t device;
} Buffer; // Common prefix of the library's IMEM_BUF_INFO.

_Static_assert(sizeof(Init) == 28 && offsetof(Init, secure) == 20, "init ABI");
_Static_assert(sizeof(Frame) == 184 && offsetof(Frame, input) == 64 &&
               offsetof(Frame, result) == 112 && sizeof(Frames) == 24, "frame ABI");
_Static_assert(sizeof(Level) == 0x13004 && sizeof(Result) == 0x39040 &&
               offsetof(Result, raw) == 0x39010, "result ABI");
_Static_assert(sizeof(Buffer) == 32 && offsetof(Buffer, cpu) == 16, "buffer ABI");

static void *library, *driver;
static void *(*instance)(void);
static int (*init)(void *, Init *, const char *);
static int (*uninit)(void *, const char *);
static int (*alloc_input)(unsigned, int *, uint8_t **, uint64_t *, int);
static int (*free_input)(uint8_t *, uint64_t, unsigned, int, int);
static int (*enqueue)(void *, Frames *);
static int (*wait_done)(void *, unsigned, int);
static int (*dequeue)(void *, Frames *);
static unsigned char *(*sha256)(const unsigned char *, size_t, unsigned char *);
static int *users, *allocations;
static Buffer input = {.size = FRAME_BYTES, .fd = -1};
static int initialized, allocated;

enum { RS, FD, Y2R, POSE, PYRAMID, FEATURES, KERNEL, ATTR, RESULTS, NBUF };
static const char *names[NBUF] = {
    "Imem_RS_ConfigData", "Imem_FD_ConfigData", "Imem_YUV2RGB_ConfigData",
    "Imem_FD_POSE_ConfigData", "Imem_RS_Output_hw", "Imem_FD_DMA_hw",
    "Imem_kernel_hw", "Imem_Attr_DMA_hw", "Imem_FD_DMA_Result_hw",
};
static const uint32_t sizes[NBUF] = {
    224, 68928, 1232, 576, 1693440, 18785280, 1090272, 186368, 296192,
};
static Buffer *mem[NBUF];

static int release(void);

static _Noreturn void fail(const char *msg) {
    fprintf(stderr, "FDVT: %s\n", msg);
    // IMemDrv constructs a lazy singleton inside init. Release before exit
    // handlers can destroy its mutex.
    if ((allocated || initialized) && !release()) fprintf(stderr, "FDVT: release unconfirmed\n");
    exit(1);
}

static void *symbol(void *lib, const char *name) {
    void *p = dlsym(lib, name);
    if (!p) fail(dlerror());
    return p;
}

static void load(void) {
    char fingerprint[PROP_VALUE_MAX];
    if (!__system_property_get("ro.build.fingerprint", fingerprint) ||
        strcmp(fingerprint, BUILD)) fail("unsupported build");
    void *crypto = dlopen("libcrypto.so", RTLD_NOW | RTLD_LOCAL);
    if (!crypto) fail(dlerror());
    sha256 = symbol(crypto, "SHA256");
    library = dlopen(LIBDIR "libmtkcam_fdvt.so", RTLD_NOW | RTLD_LOCAL);
    if (!library) fail(dlerror());
    instance = symbol(library, "_ZN10FdvtDrvImp11getInstanceEv");
    init = symbol(library, "_ZN10FdvtDrvImp4initERN5NSCam8NSIoPipe11EGNInitInfoEPKc");
    uninit = symbol(library, "_ZN10FdvtDrvImp6uninitEPKc");
    alloc_input = symbol(library, "_Z15FDVT_Imem_allocjPiPPhPmi");
    free_input = symbol(library, "_Z14FDVT_Imem_freePhmjii");
    enqueue = symbol(library, "_ZN10FdvtDrvImp5enqueERNSt3__16vectorIN5NSCam8NSIoPipe10FDVTConfigENS0_9allocatorIS4_EEEE");
    wait_done = symbol(library, "_ZN10FdvtDrvImp13waitFrameDoneEji");
    dequeue = symbol(library, "_ZN10FdvtDrvImp5dequeERNSt3__16vectorIN5NSCam8NSIoPipe10FDVTConfigENS0_9allocatorIS4_EEEE");
    users = symbol(library, "_ZN10FdvtDrvImp9m_UserCntE");
    allocations = symbol(library, "Fdvt_Imem_AllocNum");
    for (int i = 0; i < NBUF; i++) mem[i] = symbol(library, names[i]);
}

static void digest(const void *src, size_t len, char hex[65]) {
    uint8_t bytes[32];
    if (!sha256(src, len, bytes)) fail("SHA256");
    for (int i = 0; i < 32; i++) sprintf(hex + 2 * i, "%02x", bytes[i]);
}

static int refs(void) {
    FILE *fp = fopen("/sys/module/camera_fdvt_isp51/refcnt", "r");
    int count = -1;
    if (fp) {
        if (fscanf(fp, "%d", &count) != 1) count = -1;
        fclose(fp);
    }
    return count;
}

static void sync_cpu(Buffer *b, uint64_t flags) {
    struct dma_buf_sync sync = {.flags = flags};
    int r;
    do r = ioctl(b->fd, DMA_BUF_IOCTL_SYNC, &sync); while (r && errno == EINTR);
    if (r) fail(strerror(errno));
}

static int release(void) {
    int ok = 1;
    if (allocated) {
        ok = free_input(input.cpu, input.device, input.size, input.fd, 0) == 0;
        allocated = 0;
    }
    if (initialized) {
        ok &= uninit(driver, CLIENT) == 1;
        initialized = 0;
    }
    return ok && !*users && !*allocations && refs() == 0;
}

static void validate_buffer(const Buffer *b, uint32_t size, const char *name) {
    if (b->size != size || !b->cpu || b->fd < 0 || !b->device ||
        (b->device & 15) || b->device > UINT32_MAX - size) {
        fprintf(stderr, "%s: size=%u fd=%d cpu=%d device=%d bits=%u\n",
                name, b->size, b->fd, !!b->cpu, !!b->device, (unsigned)(b->device >> 32));
        fail("unexpected vendor allocation");
    }
}

static void setup(void) {
    if (*users || *allocations || refs() != 0) fail("FDVT unavailable or already in use");
    driver = instance();
    Init params = {640, 960, 0xffc0, 504, 640, 0, {0}, 0, 1};
    if (!driver || init(driver, &params, CLIENT) != 1) fail("initialization failed");
    initialized = 1;
    // Both cdev.owner and file_operations.owner hold the module for one open.
    if (*users != 1 || refs() != 2 || *allocations != NBUF ||
        params.version[0] != 1946050 || params.version[1] != 1929401) {
        fprintf(stderr, "users=%d refs=%d allocations=%d version=%u/%u\n",
                *users, refs(), *allocations, params.version[0], params.version[1]);
        fail("unexpected state after init");
    }
    for (int i = 0; i < NBUF; i++) validate_buffer(mem[i], sizes[i], names[i]);
    if (alloc_input(input.size, &input.fd, &input.cpu, &input.device, 0)) fail("input allocation");
    allocated = 1;
    validate_buffer(&input, FRAME_BYTES, "input");
    if (*allocations != NBUF + 1) fail("input allocation count");
    for (int i = 0; i < NBUF; i++) {
        for (int j = i + 1; j <= NBUF; j++) {
            const Buffer *a = mem[i], *b = j == NBUF ? &input : mem[j];
            if (a->fd == b->fd || (a->device < b->device + b->size &&
                b->device < a->device + a->size)) fail("overlapping IMEM allocations");
        }
    }
    char hash[65];
    static const char *factory[] = {
        "97434b0e2dc9a60c92e008ed8a8dd4e878b3be5df5fc4c941ed5b78944919950",
        "c8f7c43155444b53e3a83f39a76f548d5aa56c964db12377d942c03844ff192d",
        "81b3032ce1eae4002476b436fbcd1290e68ed51c0f1e6b0d74c82bf7e66e92fa",
        "2c14387056c9b6322bc9ada92c4cd9bfea73c8679d7cf71f599aeb45799189ca",
    };
    for (int i = RS; i <= POSE; i++) {
        sync_cpu(mem[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        digest(mem[i]->cpu, mem[i]->size, hash);
        sync_cpu(mem[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        if (strcmp(hash, factory[i])) {
            fprintf(stderr, "%s=%s\n", names[i], hash);
            fail("unexpected factory table");
        }
    }
    sync_cpu(mem[KERNEL], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    digest(mem[KERNEL]->cpu, mem[KERNEL]->size, hash);
    sync_cpu(mem[KERNEL], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    if (strcmp(hash, "ede8cfbb594ba349ad7ed4f500ce2c217f28fb76249c5a7814df04e2c84b119e"))
        fail("unexpected factory kernel");
    sync_cpu(&input, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memset(input.cpu, 128, FRAME_BYTES);
    sync_cpu(&input, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}

static int64_t irq_count(void) {
    FILE *fp = fopen("/proc/interrupts", "r");
    if (!fp) fail("cannot read interrupt counters");
    char line[1024], name[64];
    int64_t total = -1;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long long n[8];
        if (sscanf(line, " %*u: %llu %llu %llu %llu %llu %llu %llu %llu GICv3 213 Level %63s",
                   n, n+1, n+2, n+3, n+4, n+5, n+6, n+7, name) != 9 || strcmp(name,"aie"))
            continue;
        total = 0;
        for (int i = 0; i < 8; i++) total += n[i];
        break;
    }
    fclose(fp);
    if (total < 0) fail("missing AIE interrupt line");
    return total;
}

static int64_t now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) fail("clock");
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

// Ignore allocation locations, preserve the buffer identity and byte offset.
// The canonical addresses exist only in this copy for the offline comparison.
static uint32_t canonical(uint32_t addr) {
    if (!addr) return 0;
    if (addr == input.device) return 0x60000000;
    for (int i = PYRAMID; i < NBUF; i++) {
        Buffer *b = mem[i];
        if (addr >= b->device && addr - b->device < b->size)
            return (0x10000000u + i * 0x2000000u) + (addr - b->device);
    }
    fail("descriptor points outside expected allocations");
}

static void check_tables(char hash[65]) {
    static const char *expected[] = {
        "69085b12b333a49b1141a88cd0d2535197ad6181a9e3ee99afbcacb24ab57dc8",
        "3dbbf5b1a1c4ae3cc4e5b6845d6d63302558499920c43f6314a06879a77ebe13",
        "435fa8b50eee024a5f820ece8339de122d771abcf47376f61aa7138f00793a43",
        "1dc7f94c37245c109d090090d490c6c6d847c8924dd713102300541f58ab5536",
    };
    static const unsigned rows[] = {2, 96, 1, 3}, cols[] = {28, 48, 28, 48};
    static const unsigned first[] = {22, 27, 14, 27}, end[] = {28, 37, 19, 37};
    static uint32_t copy[(224 + 68928 + 1232 + 576) / 4];
    uint32_t *dest = copy;
    for (int i = RS; i <= POSE; i++) {
        sync_cpu(mem[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        memcpy(dest, mem[i]->cpu, sizes[i]);
        sync_cpu(mem[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        for (unsigned j = 0; j < rows[i]; j++) {
            uint32_t *row = dest + j * cols[i];
            for (unsigned k = first[i]; k < end[i]; k++) row[k] = canonical(row[k]);
        }
        digest(dest, sizes[i], hash);
        if (strcmp(hash, expected[i])) {
            fprintf(stderr, "%s normalized=%s\n", names[i], hash);
            fail("unexpected effective layer configuration");
        }
        dest += sizes[i] / 4;
    }
    digest(copy, sizeof(copy), hash);
}

static Result result;
static uint64_t attribute[0x338 / 8], pose[0x518 / 8];
static uint8_t source[FRAME_BYTES];
// Three color planes per level, followed by 16 interleaved channels per layer.
static uint8_t readback[3 * (480*360 + 240*180 + 120*90) + 16 * (240*180 + 2*120*90)];
static char request_id[33];

// The two read ports alternate 16-byte blocks of the logical weight stream.
// Limit writes to the data of loops 64..66, inside this process's kernel buffer.
enum { KERNEL_START = 326400, KERNEL_BYTES = 480 + 2336 + 2336 };
static uint8_t patch[KERNEL_BYTES];
static char packed_hash[65];
_Static_assert(KERNEL_START + KERNEL_BYTES <= 1090272, "coefficient extent");

static unsigned position(unsigned loop, unsigned in, unsigned out, unsigned tap) {
    static const unsigned start[] = {0, 480, 2816};
    static const unsigned port_size[] = {240, 1168, 1168};
    unsigned index = (16 * in + out) * 9 + tap;
    return start[loop-64] + ((index / 16) % 2) * port_size[loop-64]
           + 16 * (index / 32) + index % 16;
}

static void prepare_convolution(void) {
    uint8_t pixels[90*120];
    int8_t kernel[16][9];
    if (fread(pixels, 1, sizeof(pixels), stdin) != sizeof(pixels) ||
        fread(kernel, 1, sizeof(kernel), stdin) != sizeof(kernel))
        fail("expected 120x90 input and 16 kernels");
    memset(source, 128, sizeof(source));
    for (int y = 0; y < 90; y++) {
        for (int x = 0; x < 120; x++) {
            unsigned sample = pixels[y * 120 + x];
            if (sample > 112 || sample % 16) fail("sample outside exact range");
            source[2 * (4*y * WIDTH + 4*x)] = 128 + sample;
        }
    }
    for (unsigned c = 0; c < 16; c++) {
        int sum = 0;
        for (int t = 0; t < 9; t++) sum += abs(kernel[c][t]);
        if (sum > 16) fail("absolute coefficient sum exceeds 16");
    }
    // 64 and 65 form a fixed input path; 66 consumes two identical copies
    // of each logical input pixel. All unused weights and biases stay zero.
    for (unsigned i = 0; i < 2; i++) {
        for (unsigned c = 0; c < 16; c++) {
            patch[position(64, i, c, 4)] = 64;
            patch[position(65, c, i, 4)] = 64;
        }
        for (unsigned c = 0; c < 16; c++)
            for (unsigned t = 0; t < 9; t++)
                patch[position(66, i, c, t)] = (uint8_t)(4 * kernel[c][t]);
    }
}

// Two independent 7-bit inputs -> eight pointwise mixtures -> sixteen 3x3
// filters. The geometry, routing, descriptors and buffer sizes are unchanged.
static void prepare_network(void) {
    uint8_t pixels[2][90][120];
    int8_t mix[8][2], filters[16][8][9];
    if (fread(pixels, 1, sizeof(pixels), stdin) != sizeof(pixels) ||
        fread(mix, 1, sizeof(mix), stdin) != sizeof(mix) ||
        fread(filters, 1, sizeof(filters), stdin) != sizeof(filters))
        fail("expected two 120x90 planes, 8x2 mixtures and 16x8x3x3 filters");
    memset(source, 128, sizeof(source));
    for (unsigned p = 0; p < 2; p++) {
        for (unsigned y = 0; y < 90; y++) {
            for (unsigned x = 0; x < 120; x++) {
                unsigned v = pixels[p][y][x];
                if (v > 127) fail("sample outside 7-bit range");
                size_t j = 2 * ((4*y + p) * WIDTH + 4*x);
                source[j] = 128 + (v & 124);
                source[j+2] = 128 + 4 * (v & 3);
            }
        }
    }
    // A 2x2 cell in the top left of each 4x4 block holds high and low
    // digits of A and B. Select one digit per lane at the stride-two stage.
    for (unsigned c = 0; c < 16; c++) {
        unsigned tap = 4 + 3 * (c / 8) + (c % 8 >= 6);
        for (unsigned i = 0; i < 3; i++)
            patch[position(64, i, c, tap)] = i < 2 ? 96 : 64;
        for (unsigned i = 0; i < 16; i++) {
            int m = mix[c/2][i/8];
            if (abs(m) > 16) fail("mixture coefficient outside [-16,16]");
            int gain = i % 8 < 4 ? 6 : 4;
            patch[position(65, i, c, 4)] = (uint8_t)(m * gain);
        }
        int sum = 0;
        for (unsigned h = 0; h < 8; h++) {
            for (unsigned t = 0; t < 9; t++) {
                int w = filters[c][h][t];
                if (abs(w) > 16) fail("spatial coefficient outside [-16,16]");
                sum += abs(w);
                patch[position(66, 2*h, c, t)] = (uint8_t)(4 * w);
                patch[position(66, 2*h+1, c, t)] = (uint8_t)(4 * w);
            }
        }
        if (sum > 32) fail("absolute coefficient sum exceeds 32");
    }
}

static void program(void) {
    Buffer *b = mem[KERNEL];
    uint8_t *dest = b->cpu + KERNEL_START;
    sync_cpu(b, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
    memcpy(dest, patch, sizeof(patch));
    digest(dest, sizeof(patch), packed_hash);
    sync_cpu(b, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
}

static void copy_outputs(void) {
    static const int per_plane[] = {322560, 161280, 80640};
    static const int offsets[] = {0x295800, 0x3d0800, 0x432f00};
    uint8_t *out = readback;
    const uint8_t *src = mem[PYRAMID]->cpu;
    sync_cpu(mem[PYRAMID], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    for (int level = 0; level < 3; level++) {
        int size = (WIDTH * HEIGHT) >> (2 * level);
        for (int c = 0; c < 3; c++) {
            memcpy(out, src, size);
            out += size;
            src += per_plane[level];
        }
    }
    sync_cpu(mem[PYRAMID], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    sync_cpu(mem[FEATURES], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    for (int i = 0; i < 3; i++) {
        int size = (i == 0 ? 240*180 : 120*90) * 16;
        memcpy(out, mem[FEATURES]->cpu + offsets[i], size);
        out += size;
    }
    sync_cpu(mem[FEATURES], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    if (out != readback + sizeof(readback)) fail("readback size");
}

static void run_frame(void) {
    char source_hash[65], config_hash[65], readback_hash[65], kernel_hash[65];
    sync_cpu(&input, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
    memcpy(input.cpu, source, FRAME_BYTES);
    digest(input.cpu, FRAME_BYTES, source_hash);
    sync_cpu(&input, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
    sync_cpu(mem[KERNEL], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    digest(mem[KERNEL]->cpu, mem[KERNEL]->size, kernel_hash);
    sync_cpu(mem[KERNEL], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    Frame frame = {
        .format = 3, .width = WIDTH, .height = HEIGHT, .pitch = WIDTH*2,
        .pyramid_w = WIDTH, .pyramid_h = HEIGHT, .levels = 3,
        .input = input.device, .result = &result, .attribute = attribute, .pose = pose
    };
    Frame returned[32] = {0};
    Frames in = {&frame, &frame + 1, &frame + 1}, out = {returned, returned, returned + 32};
    int64_t before = irq_count();
    if (refs() != 2) fail("another FDVT client opened");
    int64_t submitted = now();
    if (enqueue(driver, &in) != 1) fail("enqueue failed");
    // The shipping stream calls waitFrameDone(INT_ST, 1000), then dequeues.
    int waited = wait_done(driver, 1, 1000);
    if (waited != 1 && wait_done(driver, 1, 3000) != 1) {
        // No documented cancellation. Never unmap or reuse outstanding buffers.
        fprintf(stderr, "FDVT: completion unconfirmed; retaining mappings in pid %d\n", getpid());
        for (;;) pause();
    }
    int dequeued = dequeue(driver, &out);
    int64_t done = now(), after = irq_count();
    if (waited != 1 || dequeued != 1 || out.begin != returned || out.end != returned + 1 ||
        returned->mode != 0 || returned->format != 3 || returned->input != input.device ||
        returned->width != WIDTH || returned->height != HEIGHT || returned->result != &result ||
        returned->levels != 3 || returned->attribute != attribute || returned->pose != pose ||
        after != before + 1 || refs() != 2) {
        fprintf(stderr, "wait=%d deque=%d count=%td mode=%u format=%u size=%ux%u "
                "same_input=%d same_output=%d levels=%u irq=%" PRId64 "->%" PRId64 " refs=%d\n",
                waited, dequeued, out.end - out.begin, returned->mode, returned->format,
                returned->width, returned->height, returned->input == input.device,
                returned->result == &result, returned->levels, before, after, refs());
        fail("inconsistent completion");
    }
    check_tables(config_hash);
    char after_hash[65];
    sync_cpu(mem[KERNEL], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    digest(mem[KERNEL]->cpu, mem[KERNEL]->size, after_hash);
    sync_cpu(mem[KERNEL], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    if (strcmp(kernel_hash, after_hash)) fail("coefficient buffer changed during execution");
    copy_outputs();
    if (!release()) fail("release unconfirmed");
    digest(readback, sizeof(readback), readback_hash);
    printf("{\"target_build\":\"" BUILD "\",\"request_id\":\"%s\",\"pid\":%d,"
           "\"submitted_ns\":%" PRId64 ",\"done_ns\":%" PRId64
           ",\"irq_before\":%" PRId64 ",\"irq_after\":%" PRId64
           ",\"wait\":%d,\"dequeued\":%d,\"buffers_matched\":true,\"released\":true,"
           "\"configuration\":\"%s\",\"yuyv_sha256\":\"%s\",\"native_kernel_sha256\":\"%s\","
           "\"packed_sha256\":\"%s\",\"readback_sha256\":\"%s\",\"total\":%hu,\"levels\":[",
           request_id, getpid(), submitted, done, before, after, waited, dequeued,
           config_hash, source_hash, kernel_hash, packed_hash, readback_hash, result.total);
    for (int i = 0; i < 3; i++) {
        const Level *p = &result.levels[i];
        if (p->count > 1024) fail("bad candidate count");
        printf("%s[", i ? "," : "");
        for (unsigned j = 0; j < p->count; j++)
            printf("%s[%hu,%hu,%hu,%hu,%hd]", j ? "," : "",
                   p->x0[j], p->y0[j], p->x1[j], p->y1[j], p->score[j]);
        printf("]");
    }
    puts("]}");
    if (fwrite(readback, 1, sizeof(readback), stdout) != sizeof(readback) || fflush(stdout))
        fail("output");
}

int main(int argc, char **argv) {
    if (argc != 2 || (strcmp(argv[1], "probe") && strcmp(argv[1], "setup") &&
                      strcmp(argv[1], "factory") && strcmp(argv[1], "convolution") &&
                      strcmp(argv[1], "network")))
        fail("expected probe, setup, factory, convolution or network");
    load();
    if (!strcmp(argv[1], "probe")) {
        printf("{\"loaded\":true,\"refs\":%d}\n", refs());
        return 0;
    }
    if (strcmp(argv[1], "setup")) {
        int factory = !strcmp(argv[1], "factory");
        if (fread(request_id, 1, 32, stdin) != 32 ||
            strspn(request_id, "0123456789abcdef") != 32) fail("invalid request identifier");
        if (!strcmp(argv[1], "network")) prepare_network();
        else if (!factory) prepare_convolution();
        else if (fread(source, 1, FRAME_BYTES, stdin) != FRAME_BYTES)
            fail("expected one 480x360 YUYV frame");
        if (fgetc(stdin) != EOF || ferror(stdin)) fail("bad frame length");
        setup();
        if (!factory) program();
        run_frame();
        return 0;
    }
    setup();
    if (!release()) fail("release unconfirmed");
    puts("{\"setup\":true,\"released\":true}");
    return 0;
}
