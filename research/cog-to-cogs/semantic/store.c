/* One cooperating writer/reader at a time. Publish whole snapshots with
 * old revisions intact. The CRC detects accidental damage, not forgery. */
#include "semantic.h"
#include "../../memory/utf8.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

/* Both targets use little-endian uint32_t. No padding or native pointers
 * on disk. A format/interpretation change requires a version change. */
_Static_assert(sizeof(fact) == 28, "unexpected fact layout");
enum { MAGIC = 0x314d534d };

int latest(const store *s, const char *id) {
    for (int i=(int)s->count-1; i>=0; --i)
        if (!strcmp(s->docs[i].id, id)) return i;
    return -1;
}

int valid_id(const char *id) {
    return *id && !id[strspn(id, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")];
}

static int valid(const document *d) {
    if (!d->size || d->size >= SOURCE_SIZE || d->size != strlen(d->text) || !utf8_valid(d->text) ||
        !valid_id(d->id) || (d->relation != GAME && d->relation != FEES) ||
        d->incomplete > 1 || (!d->incomplete && !d->count)) return 0;
    for (unsigned i=0; i<d->count; ++i) {
        const fact *f = d->facts+i;
        if (f->begin > f->number || f->number >= f->end || f->end > d->size ||
            (i && f->number <= d->facts[i-1].number)) return 0;
        if (d->relation == GAME) {
            if (f->state > MISSED || !f->value || f->value > 99 || f->length || f->name) return 0;
        } else if (f->state < CURRENT || f->state > UNAPPROVED || f->value > 999999 ||
                   f->name >= f->number || !f->length || f->length >= ID_SIZE ||
                   f->length > f->number-f->name) return 0;
        char buf[16];
        unsigned n = (unsigned)snprintf(buf, sizeof(buf), "%u", f->value);
        if (n > f->end-f->number || memcmp(d->text+f->number, buf, n)) return 0;
    }
    return 1;
}

static int bytes(FILE *fp, int write, void *p, size_t n, uLong *crc) {
    if ((write ? fwrite(p,1,n,fp) : fread(p,1,n,fp)) != n) return 0;
    *crc = crc32(*crc, p, (uInt)n);
    return 1;
}

static int snapshot(FILE *fp, store *s, int write) {
    uint32_t header[] = {MAGIC, s->count};
    uLong crc = crc32(0, NULL, 0);
    if (!bytes(fp,write,header,sizeof(header),&crc) || header[0] != MAGIC ||
        !header[1] || header[1] > MAX_REVISIONS) return 0;
    for (unsigned i=0; i<header[1]; ++i) {
        document *d = s->docs+i;
        uint32_t info[] = {d->relation, d->revision, d->size, d->count, d->incomplete};
        if (!bytes(fp,write,d->id,ID_SIZE,&crc) || !bytes(fp,write,info,sizeof(info),&crc) ||
            d->id[ID_SIZE-1] || info[2] >= SOURCE_SIZE || info[3] > MAX_FACTS) return 0;
        if (!write) {
            int prev = latest(s,d->id);
            d->relation = info[0];
            d->revision = info[1];
            d->size = info[2];
            d->count = info[3];
            d->incomplete = info[4];
            if (prev < 0 ? d->revision != 1 :
                (d->revision != s->docs[prev].revision+1 || d->relation != s->docs[prev].relation)) return 0;
            d->text = calloc(1,d->size+1);
            if (!d->text) return 0;
            ++s->count;
        }
        if (!bytes(fp,write,d->facts,sizeof(fact)*d->count,&crc) ||
            !bytes(fp,write,d->text,d->size,&crc) || !valid(d)) return 0;
    }
    uint32_t check = (uint32_t)crc;
    if (write) return fwrite(&check,sizeof(check),1,fp) == 1;
    return fread(&check,sizeof(check),1,fp) == 1 && check == crc && getc(fp) == EOF && !ferror(fp);
}

int restore(store *s, const char *path) {
    int fd = open(path,O_RDONLY|O_NOFOLLOW|O_NONBLOCK);
    if (fd < 0) return errno == ENOENT;
    struct stat st;
    if (fstat(fd,&st) || !S_ISREG(st.st_mode)) { close(fd); return 0; }
    FILE *fp = fdopen(fd,"rb");
    if (!fp) { close(fd); return 0; }
    int ok = snapshot(fp,s,0);
    return fclose(fp) == 0 && ok;
}

int publish(store *s, const char *path) {
    char tmp[PATH_MAX];
    if (snprintf(tmp,sizeof(tmp),"%s.XXXXXXXX",path) >= (int)sizeof(tmp)) return 0;
    int fd = mkstemp(tmp);
    if (fd < 0) return 0;
    FILE *fp = fdopen(fd,"wb");
    if (!fp) { close(fd); unlink(tmp); return 0; }
    int ok = snapshot(fp,s,1) && !fflush(fp) && !fsync(fd);
    if (fclose(fp) || !ok || rename(tmp,path)) {
        unlink(tmp);
        return 0;
    }
    return 1;
}

void release(store *s) {
    while (s->count) free(s->docs[--s->count].text);
}
