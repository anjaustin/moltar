/* Private little-endian journal. Like ../store.c: one cooperating owner,
 * immutable revisions, file sync, atomic rename and a CRC for accidents. */
#include "context.h"
#include "../../../memory/utf8.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

_Static_assert(sizeof(row)==28 && sizeof(proof)==32, "unexpected layout");
enum { MAGIC=0x3154434d };

int find_entry(const journal *s, const char *id) {
    for (unsigned i=s->count; i--;)
        if (!strcmp(s->items[i].id,id)) return (int)i;
    return -1;
}

int identifier(const char *id) {
    return *id && !id[strspn(id,"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")];
}

static int valid(const journal *s, const entry *e) {
    if (e->id[ID_SIZE-1] || !identifier(e->id) || !e->size ||
        e->size!=strlen(e->text) || !utf8_valid(e->text)) return 0;
    int prev=find_entry(s,e->id);
    if (e->format==CLAIM) {
        proof p=e->saved;
        if (e->count || prev>=0 || e->revision!=1 || p.source>=s->count) return 0;
        const entry *src=&s->items[p.source];
        if (src->format==CLAIM || p.head>=src->count) return 0;
        int last=find_entry(s,src->id);
        return last>=0 && s->items[last].revision==p.through && verify(s,src->id,parse(e->text),p);
    }
    if (e->format!=REPORT && e->format!=SINGLE) return 0;
    if (prev>=0 && s->items[prev].format!=e->format) return 0;
    return e->revision==(prev<0 ? 1 : s->items[prev].revision+1) && valid_rows(e);
}

static int bytes(FILE *f, int writing, uLong *crc, void *data, size_t n) {
    if ((writing ? fwrite(data,1,n,f) : fread(data,1,n,f))!=n) return 0;
    *crc=crc32(*crc,data,(uInt)n);
    return 1;
}

static int snapshot(journal *s, FILE *f, int writing) {
    uint32_t header[]={MAGIC,s->count};
    uLong crc=crc32(0,NULL,0);
    if (!bytes(f,writing,&crc,header,sizeof(header)) || header[0]!=MAGIC ||
        !header[1] || header[1]>MAX_REVISIONS) return 0;
    for (unsigned i=0; i<header[1]; ++i) {
        entry *e=s->items+i;
        uint32_t info[]={e->format,e->revision,e->size,e->count};
        if (!bytes(f,writing,&crc,e->id,ID_SIZE) || !bytes(f,writing,&crc,info,sizeof(info)) ||
            info[2]>=SOURCE_SIZE || info[3]>MAX_FACTS) return 0;
        if (!writing) {
            e->format=info[0];
            e->revision=info[1];
            e->size=info[2];
            e->count=info[3];
            e->text=calloc(1,e->size+1);
            if (!e->text) return 0;
        }
        int ok=e->format==CLAIM ? bytes(f,writing,&crc,&e->saved,sizeof(proof)) :
                                  bytes(f,writing,&crc,e->rows,e->count*sizeof(row));
        if (!ok || !bytes(f,writing,&crc,e->text,e->size) || (!writing && !valid(s,e))) {
            if (!writing) free(e->text);
            return 0;
        }
        if (!writing) ++s->count;
    }
    uint32_t sum=(uint32_t)crc;
    if (writing) return fwrite(&sum,sizeof(sum),1,f)==1;
    return fread(&sum,sizeof(sum),1,f)==1 && sum==crc && getc(f)==EOF && !ferror(f);
}

int load_file(journal *s, const char *path) {
    int fd=open(path,O_RDONLY|O_NONBLOCK|O_NOFOLLOW);
    if (fd<0) return errno==ENOENT;
    struct stat st;
    if (fstat(fd,&st) || !S_ISREG(st.st_mode)) { close(fd); return 0; }
    FILE *f=fdopen(fd,"rb");
    if (!f) { close(fd); return 0; }
    int ok=snapshot(s,f,0);
    return !fclose(f) && ok;
}

int save_file(journal *s, const char *path) {
    char tmp[PATH_MAX];
    if (snprintf(tmp,sizeof(tmp),"%s.XXXXXXXX",path)>=(int)sizeof(tmp)) return 0;
    int fd=mkstemp(tmp);
    if (fd<0) return 0;
    FILE *f=fdopen(fd,"wb");
    if (!f) { close(fd); unlink(tmp); return 0; }
    int ok=snapshot(s,f,1) && !fflush(f) && !fsync(fd);
    if (fclose(f) || !ok || rename(tmp,path)) {
        unlink(tmp);
        return 0;
    }
    return 1;
}
