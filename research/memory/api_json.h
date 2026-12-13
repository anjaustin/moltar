#ifndef MOLTAR_API_JSON_H
#define MOLTAR_API_JSON_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    const char *name;
    char *text;            /* NULL for a boolean field */
    size_t capacity;
    int boolean;
    int present;
} api_json_field;

static void json_space(const char **at) {
    *at += strspn(*at, " \t\r\n");
}

/* Return the byte length of a UTF-8 character, or zero for invalid UTF-8. */
static size_t json_utf8_length(const unsigned char *p) {
    unsigned char first = *p;
    if (first < 0x80) return 1;
    if (first < 0xc2 || first > 0xf4) return 0;
    size_t len = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
    for (size_t i = 1; i < len; i++)
        if ((p[i] & 0xc0) != 0x80) return 0;
    if ((first == 0xe0 && p[1] < 0xa0) || (first == 0xed && p[1] >= 0xa0) ||
        (first == 0xf0 && p[1] < 0x90) || (first == 0xf4 && p[1] >= 0x90)) return 0;
    return len;
}

static int json_hex4(const char **at, uint32_t *value) {
    static const char hex[] = "0123456789abcdefABCDEF";
    *value = 0;
    for (int i = 0; i < 4; i++) {
        if (!**at) return -1;
        const char *digit = strchr(hex, **at);
        if (!digit) return -1;
        unsigned int n = (unsigned int)(digit - hex);
        *value = 16 * *value + (n < 16 ? n : n - 6);
        (*at)++;
    }
    return 0;
}

static size_t json_encode_utf8(uint32_t cp, char bytes[4]) {
    if (cp < 0x80) {
        bytes[0] = (char)cp;
        return 1;
    }
    size_t len = cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
    for (size_t i = len - 1; i > 0; i--) {
        bytes[i] = (char)(0x80 | (cp & 0x3f));
        cp >>= 6;
    }
    static const unsigned char prefix[] = {0, 0, 0xc0, 0xe0, 0xf0};
    bytes[0] = (char)(prefix[len] | cp);
    return len;
}

static int json_read_string(const char **at, char *out, size_t capacity) {
    const char *p = *at;
    if (*p++ != '"') return 400;
    size_t used = 0;
    while (*p != '"') {
        size_t len;
        char decoded[4];
        const char *bytes = p;
        if ((unsigned char)*p < 0x20) return 400;
        if (*p != '\\') {
            len = json_utf8_length((const unsigned char *)p);
            if (!len) return 400;
            p += len;
        } else {
            p++;
            bytes = decoded;
            if (*p == 'u') {
                uint32_t cp;
                p++;
                if (json_hex4(&p, &cp) != 0 || cp == 0) return 400;
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    if (p[0] != '\\' || p[1] != 'u') return 400;
                    p += 2;
                    uint32_t low;
                    if (json_hex4(&p, &low) != 0 || low < 0xdc00 || low > 0xdfff) return 400;
                    cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                } else if (cp >= 0xdc00 && cp <= 0xdfff) {
                    return 400;
                }
                len = json_encode_utf8(cp, decoded);
            } else {
                static const char escapes[] = "\"\\/bfnrt";
                static const char values[] = "\"\\/\b\f\n\r\t";
                const char *match = *p ? strchr(escapes, *p) : NULL;
                if (!match) return 400;
                decoded[0] = values[match - escapes];
                p++;
                len = 1;
            }
        }
        if (len >= capacity - used) return 413;
        memcpy(out + used, bytes, len);
        used += len;
    }
    out[used] = '\0';
    *at = p + 1;
    return 0;
}

/* API bodies are flat objects with a small, endpoint-specific schema. */
static int api_json_read(const char *p, api_json_field *fields, size_t count) {
    json_space(&p);
    if (*p++ != '{') return 400;
    json_space(&p);
    if (*p != '}') {
        for (;;) {
            char key[32];
            int error = json_read_string(&p, key, sizeof(key));
            if (error) return error;
            json_space(&p);
            if (*p++ != ':') return 400;
            json_space(&p);

            size_t i = 0;
            while (i < count && strcmp(fields[i].name, key) != 0) i++;
            if (i == count || fields[i].present) return 400;
            api_json_field *field = &fields[i];
            field->present = 1;
            if (field->text) {
                error = json_read_string(&p, field->text, field->capacity);
                if (error) return error;
            } else if (strncmp(p, "true", 4) == 0) {
                field->boolean = 1;
                p += 4;
            } else if (strncmp(p, "false", 5) == 0) {
                field->boolean = 0;
                p += 5;
            } else {
                return 400;
            }
            json_space(&p);
            if (*p == '}') break;
            if (*p++ != ',') return 400;
            json_space(&p);
        }
    }
    p++;
    json_space(&p);
    return *p == '\0' ? 0 : 400;
}

/* The caller reserves six output bytes per input byte, plus the NUL. */
static void api_json_escape(const char *src, char *dst) {
    const unsigned char *p = (const unsigned char *)src;
    while (*p) {
        size_t len = json_utf8_length(p);
        if (!len) {
            memcpy(dst, "\\ufffd", 6);
            dst += 6;
            p++;
        } else if (*p == '"' || *p == '\\') {
            *dst++ = '\\';
            *dst++ = (char)*p++;
        } else if (*p < 0x20) {
            snprintf(dst, 7, "\\u%04x", (unsigned int)*p++);
            dst += 6;
        } else {
            memcpy(dst, p, len);
            dst += len;
            p += len;
        }
    }
    *dst = '\0';
}

#endif
