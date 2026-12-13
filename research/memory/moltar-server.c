/* ==========================================================================
 * Moltar Server — HTTP API for Three-Layer Memory Agent
 * ==========================================================================
 * Thread-per-connection HTTP server embedding the full moltar-agent:
 *   - LFM2-1.2B inference via libllama.so
 *   - LCVDB working memory (semantic turn recall)
 *   - ColBERT RAG knowledge retrieval (via subprocess)
 *   - Session persistence (save/load LCVDB + turns)
 *
 * API:
 *   GET  /              → embedded web chat UI
 *   POST /api/chat      → {"message":"..."} → {"response":"...","turn":N}
 *   POST /api/ingest    → {"file":"..."} or {"text":"..."} → {"chunks":N}
 *   GET  /api/status    → {"turns":N,"rag_chunks":N,"rag":bool}
 *   POST /api/rag       → {"enabled":bool}
 *   POST /api/save      → save session
 *   POST /api/load      → load session
 *
 * Build: make server (NDK dynamic, links libllama.so)
 * Run:   moltar-server <model.gguf> [options] [-p PORT]
 * ========================================================================== */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdint.h>
#include <unistd.h>
#include <errno.h>
#include <limits.h>
#include <ctype.h>
#include <fcntl.h>
#include <signal.h>
#include <pthread.h>
#include <poll.h>
#include <time.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#include "llama.h"
#include "ggml-backend.h"

#include "project.h"
#include "rag_client.h"
#include "api_json.h"
#include "../lcvdb/lcvdb.h"

/* ---------- Agent Configuration (same as moltar-agent.c) ---------- */

#define MAX_TURNS       256
#define MAX_CONTEXT     3
#undef  MAX_INPUT
#define MAX_INPUT       4096     /* larger for HTTP payloads */
#define MAX_RESPONSE    512
#define MAX_PROMPT_TOKENS 2048
#define MAX_TURN_TEXT   2048
#define MAX_KNOWLEDGE   4096
#define MAX_PROMPT_BUF  16384
#define PROJ_SEED       0x4D4F4C54

/* ---------- HTTP Configuration ---------- */

#define DEFAULT_PORT    8080
#define DEFAULT_INGEST_ROOT RAG_BASE "/ingest"
#define HTTP_BUF_SIZE   65536
#define MAX_HEADERS     64

/* ---------- Turn storage ---------- */

typedef struct {
    char text[MAX_TURN_TEXT];
    int  valid;
} turn_t;

static turn_t     turns[MAX_TURNS];
static int        n_turns = 0;

/* ---------- LCVDB working memory ---------- */

static lcvdb_t    vdb __attribute__((aligned(64)));
static void      *topo_buf;
static void      *vec_buf;

static moltar_proj_t proj;

/* ---------- Session Persistence ---------- */

#define SESSION_MAGIC   0x4D4F4C54
#define SESSION_VERSION 1

static int session_save(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t magic = SESSION_MAGIC, version = SESSION_VERSION;
    uint32_t nt = (uint32_t)n_turns;
    fwrite(&magic, 4, 1, f);
    fwrite(&version, 4, 1, f);
    fwrite(&nt, 4, 1, f);
    fwrite(&vdb, 32, 1, f);
    fwrite(topo_buf, sizeof(lcvdb_topo_t), nt, f);
    fwrite(vec_buf, sizeof(lcvdb_vec_t), nt, f);
    fwrite(turns, sizeof(turn_t), nt, f);
    fclose(f);
    return 0;
}

static int session_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t magic, version, nt;
    if (fread(&magic, 4, 1, f) != 1 || magic != SESSION_MAGIC) { fclose(f); return -1; }
    if (fread(&version, 4, 1, f) != 1 || version != SESSION_VERSION) { fclose(f); return -1; }
    if (fread(&nt, 4, 1, f) != 1 || nt > MAX_TURNS) { fclose(f); return -1; }
    fread(&vdb, 32, 1, f);
    vdb.topo_array = (lcvdb_topo_t *)topo_buf;
    vdb.vec_array  = (lcvdb_vec_t *)vec_buf;
    vdb.max_nodes  = MAX_TURNS;
    fread(topo_buf, sizeof(lcvdb_topo_t), nt, f);
    fread(vec_buf, sizeof(lcvdb_vec_t), nt, f);
    fread(turns, sizeof(turn_t), nt, f);
    n_turns = (int)nt;
    fclose(f);
    return 0;
}

/* ---------- RAG Configuration ---------- */

static rag_config_t rag_cfg;

/* ---------- Server security configuration ---------- */

static const char *g_token;
static char g_ingest_root[PATH_MAX];
static int g_ingest_fd = -1;
static char g_listen_ip[INET_ADDRSTRLEN];

/* Hold the directory open and walk it without following symlinks. The
 * descriptor that passes the size/type checks is also the one we read. */
static int open_ingest_file(const char *path) {
    if (g_ingest_fd < 0 || !*path) return -1;
    char relative[PATH_MAX];
    if (*path == '/') {
        char absolute[PATH_MAX];
        if (!realpath(path, absolute)) return -1;
        size_t root_len = strlen(g_ingest_root);
        if (root_len == 1) root_len = 0; /* "/" */
        if (strncmp(absolute, g_ingest_root, root_len) != 0 ||
            absolute[root_len] != '/') return -1;
        strcpy(relative, absolute + root_len + 1);
    } else {
        if (strlen(path) >= sizeof(relative)) return -1;
        strcpy(relative, path);
    }

    int current = fcntl(g_ingest_fd, F_DUPFD_CLOEXEC, 0);
    if (current < 0) return -1;
    for (char *part = relative; ; ) {
        char *slash = strchr(part, '/');
        if (slash) *slash = '\0';
        if (!*part || strcmp(part, "..") == 0) {
            close(current);
            return -1;
        }
        int flags = slash ? O_DIRECTORY : O_NONBLOCK;
        int next = openat(current, part, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | flags);
        close(current);
        if (!slash || next < 0) return next;
        current = next;
        part = slash + 1;
    }
}

static int snapshot_ingest_file(const char *file, const char *snapshot) {
    int fd = open_ingest_file(file);
    if (fd < 0) return 403;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || st.st_size > RAG_MAX_FILE) {
        close(fd);
        return 403;
    }

    FILE *input = fdopen(fd, "r");
    if (!input) {
        close(fd);
        return 500;
    }
    FILE *output = fopen(snapshot, "w");
    if (!output) {
        fclose(input);
        return 500;
    }
    char buf[8192];
    size_t n, total = 0;
    int status = 0;
    while ((n = fread(buf, 1, sizeof(buf), input)) > 0) {
        total += n;
        if (total > RAG_MAX_FILE || memchr(buf, '\0', n)) { status = 400; break; }
        if (fwrite(buf, 1, n, output) != n) { status = 500; break; }
    }
    if (ferror(input)) status = 500;
    if (fclose(output) != 0) status = 500;
    fclose(input);
    return total == 0 && status == 0 ? 400 : status;
}

static int request_is_authorized(const char *authorization) {
    if (!*g_token) return 1;
    if (!authorization || strncasecmp(authorization, "Bearer ", 7) != 0) return 0;
    const char *candidate = authorization + 7;
    size_t len = strlen(g_token);
    if (strlen(candidate) != len) return 0;
    unsigned int mismatch = 0;
    for (size_t i = 0; i < len; i++)
        mismatch |= (unsigned char)candidate[i] ^ (unsigned char)g_token[i];
    return mismatch == 0;
}

/* ---------- Prompt Builder ---------- */

static int build_prompt(char *prompt, int prompt_max,
                        const char *user_input, int use_memory,
                        const char *knowledge_ctx) {
    int pos = 0;

    /* System message with grounding instructions */
    pos += snprintf(prompt + pos, prompt_max - pos,
        "<|im_start|>system\n"
        "You are Moltar, a concise and accurate AI assistant. "
        "Answer based on the provided reference information when available. "
        "If the reference does not answer the question, say so. "
        "Do not make up facts.");

    /* Knowledge context from ColBERT RAG — clearly delineated */
    if (knowledge_ctx && knowledge_ctx[0])
        pos += snprintf(prompt + pos, prompt_max - pos,
            "\n\n## Reference\n%s", knowledge_ctx);

    pos += snprintf(prompt + pos, prompt_max - pos, "<|im_end|>\n");

    /* Working memory: include recent turns as proper ChatML exchanges */
    if (use_memory && n_turns > 0) {
        uint16_t last_id = (uint16_t)(n_turns - 1);
        uint16_t result_ids[MAX_CONTEXT + 1];
        int32_t  result_scores[MAX_CONTEXT + 1];
        int nresults = lcvdb_search(&vdb,
            (const int8_t *)((char *)vec_buf + last_id * sizeof(lcvdb_vec_t)),
            MAX_CONTEXT + 1, result_ids, result_scores);

        /* Emit related prior turns as ChatML user/assistant pairs */
        for (int i = 0; i < nresults; i++) {
            uint16_t tid = result_ids[i];
            if (tid == last_id) continue;
            if (tid >= MAX_TURNS || !turns[tid].valid) continue;
            const char *turn_text = turns[tid].text;
            const char *asst_part = strstr(turn_text, "\nAssistant: ");
            if (asst_part) {
                const char *user_part = turn_text;
                if (strncmp(user_part, "User: ", 6) == 0) user_part += 6;
                int user_len = (int)(asst_part - user_part);
                pos += snprintf(prompt + pos, prompt_max - pos,
                    "<|im_start|>user\n%.*s<|im_end|>\n"
                    "<|im_start|>assistant\n%s<|im_end|>\n",
                    user_len, user_part, asst_part + 12);
            }
        }

        /* Most recent turn — always include for continuity */
        if (turns[last_id].valid) {
            const char *turn_text = turns[last_id].text;
            const char *asst_part = strstr(turn_text, "\nAssistant: ");
            if (asst_part) {
                const char *user_part = turn_text;
                if (strncmp(user_part, "User: ", 6) == 0) user_part += 6;
                int user_len = (int)(asst_part - user_part);
                pos += snprintf(prompt + pos, prompt_max - pos,
                    "<|im_start|>user\n%.*s<|im_end|>\n"
                    "<|im_start|>assistant\n%s<|im_end|>\n",
                    user_len, user_part, asst_part + 12);
            }
        }
    }

    pos += snprintf(prompt + pos, prompt_max - pos,
        "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", user_input);
    return pos;
}

/* ---------- Global LLM state ---------- */

static struct llama_model   *g_model;
static struct llama_context *g_ctx;
static struct llama_sampler *g_smpl;
static const struct llama_vocab *g_vocab;
static llama_token          *g_prompt_tokens;
static char                 *g_prompt_buf;
static int                   g_n_embd;
static int                   g_use_memory = 1;
static const char           *g_model_path;
static const char           *g_session_path;
static int                   g_n_predict = MAX_RESPONSE;

/* ---------- Chat turn (core logic) ---------- */

static int do_chat(const char *user_input, char *response_out, int response_max) {
    char knowledge_buf[MAX_KNOWLEDGE];
    knowledge_buf[0] = '\0';

    if (rag_cfg.enabled)
        rag_retrieve(&rag_cfg, user_input, knowledge_buf, MAX_KNOWLEDGE, g_model_path);

    int prompt_len = build_prompt(g_prompt_buf, MAX_PROMPT_BUF,
                                   user_input, g_use_memory, knowledge_buf);

    int n_tokens = -llama_tokenize(g_vocab, g_prompt_buf, prompt_len, NULL, 0, 1, 1);
    if (n_tokens > MAX_PROMPT_TOKENS) n_tokens = MAX_PROMPT_TOKENS;
    llama_tokenize(g_vocab, g_prompt_buf, prompt_len, g_prompt_tokens, n_tokens, 1, 1);

    llama_memory_clear(llama_get_memory(g_ctx), 1);

    struct llama_batch batch = llama_batch_get_one(g_prompt_tokens, n_tokens);
    if (llama_decode(g_ctx, batch) != 0) return -1;

    int response_len = 0;
    for (int i = 0; i < g_n_predict; i++) {
        llama_token new_token = llama_sampler_sample(g_smpl, g_ctx, -1);
        if (llama_vocab_is_eog(g_vocab, new_token)) break;

        char piece[128];
        int piece_len = llama_token_to_piece(g_vocab, new_token, piece, sizeof(piece) - 1, 0, 1);
        if (piece_len > 0 && response_len + piece_len < response_max - 1) {
            memcpy(response_out + response_len, piece, piece_len);
            response_len += piece_len;
        }

        batch = llama_batch_get_one(&new_token, 1);
        if (llama_decode(g_ctx, batch) != 0) break;
    }
    response_out[response_len] = '\0';

    /* Store in working memory */
    if (g_use_memory && n_turns < MAX_TURNS) {
        float *embd = llama_get_embeddings_ith(g_ctx, -1);
        if (embd) {
            int8_t vec48[48];
            moltar_proj_apply(&proj, embd, vec48);
            lcvdb_insert(&vdb, vec48, (uint32_t)n_turns);
            snprintf(turns[n_turns].text, MAX_TURN_TEXT,
                     "User: %s\nAssistant: %s", user_input, response_out);
            turns[n_turns].valid = 1;
            n_turns++;
        }
    }

    return n_turns;
}

/* ---------- Embedded Web UI ---------- */

static const char *WEB_UI =
"<!DOCTYPE html>\n"
"<html><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
"<title>Moltar</title>\n"
"<style>\n"
"*{box-sizing:border-box;margin:0;padding:0}\n"
"body{font-family:-apple-system,system-ui,sans-serif;background:#1a1a2e;color:#e0e0e0;height:100vh;display:flex;flex-direction:column}\n"
"#header{padding:12px 16px;background:#16213e;border-bottom:1px solid #0f3460;display:flex;align-items:center;gap:12px}\n"
"#header h1{font-size:18px;color:#e94560;font-weight:700}\n"
"#header .status{font-size:12px;color:#888}\n"
"#chat{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:12px}\n"
".msg{max-width:85%;padding:10px 14px;border-radius:12px;font-size:14px;line-height:1.5;white-space:pre-wrap;word-wrap:break-word}\n"
".user{align-self:flex-end;background:#0f3460;color:#e0e0e0;border-bottom-right-radius:4px}\n"
".bot{align-self:flex-start;background:#16213e;color:#e0e0e0;border-bottom-left-radius:4px;border:1px solid #0f3460}\n"
".thinking{align-self:flex-start;color:#888;font-style:italic;font-size:13px}\n"
"#input-bar{padding:12px 16px;background:#16213e;border-top:1px solid #0f3460;display:flex;gap:8px}\n"
"#msg-input{flex:1;padding:10px 14px;border:1px solid #0f3460;border-radius:8px;background:#1a1a2e;color:#e0e0e0;font-size:14px;outline:none}\n"
"#msg-input:focus{border-color:#e94560}\n"
"#send-btn{padding:10px 20px;background:#e94560;color:#fff;border:none;border-radius:8px;font-size:14px;font-weight:600;cursor:pointer}\n"
"#send-btn:hover{background:#c73e54}\n"
"#send-btn:disabled{background:#555;cursor:not-allowed}\n"
"</style></head><body>\n"
"<div id=\"header\"><h1>Moltar</h1><span class=\"status\" id=\"status\">Loading...</span></div>\n"
"<div id=\"chat\"></div>\n"
"<div id=\"input-bar\">\n"
"<input id=\"msg-input\" placeholder=\"Type a message...\" autocomplete=\"off\">\n"
"<button id=\"send-btn\">Send</button>\n"
"</div>\n"
"<script>\n"
"const chat=document.getElementById('chat'),input=document.getElementById('msg-input'),btn=document.getElementById('send-btn'),status=document.getElementById('status');\n"
"let token='';\n"
"async function api(path,options={}){\n"
"  const headers=new Headers(options.headers);\n"
"  if(token)headers.set('Authorization','Bearer '+token);\n"
"  let r=await fetch(path,{...options,headers});\n"
"  if(r.status===401){\n"
"    token=window.prompt('Moltar access token')||'';\n"
"    if(token){headers.set('Authorization','Bearer '+token);r=await fetch(path,{...options,headers});}\n"
"  }\n"
"  const data=await r.json();if(!r.ok)throw new Error(data.error||r.statusText);return data;\n"
"}\n"
"function addMsg(text,cls){const d=document.createElement('div');d.className='msg '+cls;d.textContent=text;chat.appendChild(d);chat.scrollTop=chat.scrollHeight;return d;}\n"
"async function refreshStatus(){try{const s=await api('/api/status');status.textContent='Turns: '+s.turns+' | RAG: '+(s.rag?'ON ('+s.rag_chunks+')':'OFF');}catch(e){status.textContent=e.message;}}\n"
"async function send(){\n"
"  const text=input.value.trim();if(!text)return;\n"
"  input.value='';btn.disabled=true;\n"
"  addMsg(text,'user');\n"
"  const thinking=addMsg('Thinking...','thinking');\n"
"  try{\n"
"    const j=await api('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text})});\n"
"    thinking.remove();\n"
"    addMsg(j.response,'bot');\n"
"    refreshStatus();\n"
"  }catch(e){thinking.textContent='Error: '+e.message;}\n"
"  btn.disabled=false;input.focus();\n"
"}\n"
"btn.onclick=send;\n"
"input.onkeydown=e=>{if(e.key==='Enter'&&!btn.disabled)send();};\n"
"refreshStatus();input.focus();\n"
"</script></body></html>\n";

/* ---------- HTTP Server ---------- */

static int write_all(int fd, const char *buf, size_t len) {
    while (len) {
        ssize_t n = write(fd, buf, len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        buf += n;
        len -= (size_t)n;
    }
    return 0;
}

static void http_respond(int fd, int code, const char *content_type,
                         const char *body, int body_len) {
    const char *status_text =
        (code == 200) ? "OK" :
        (code == 400) ? "Bad Request" :
        (code == 401) ? "Unauthorized" :
        (code == 403) ? "Forbidden" :
        (code == 404) ? "Not Found" :
        (code == 408) ? "Request Timeout" :
        (code == 413) ? "Payload Too Large" :
        (code == 500) ? "Internal Server Error" :
        (code == 503) ? "Service Unavailable" : "Error";
    char header[512];
    int hlen = snprintf(header, sizeof(header),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %d\r\n"
        "Cache-Control: no-store\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Connection: close\r\n"
        "%s"
        "\r\n",
        code, status_text, content_type, body_len,
        code == 401 ? "WWW-Authenticate: Bearer\r\n" : "");
    if (hlen > 0 && (size_t)hlen < sizeof(header) &&
        write_all(fd, header, (size_t)hlen) == 0)
        (void)write_all(fd, body, (size_t)body_len);
}

static void http_json(int fd, int code, const char *json) {
    http_respond(fd, code, "application/json", json, (int)strlen(json));
}

static volatile sig_atomic_t g_running = 1;

static void handle_signal(int sig) {
    (void)sig;
    g_running = 0;
}

static void http_body_error(int fd, int code) {
    http_json(fd, code, code == 413 ? "{\"error\":\"request too large\"}" :
                                    "{\"error\":\"invalid JSON body\"}");
}

static void handle_request(int client_fd, const char *method, const char *path,
                           const char *body) {
    char json_buf[MAX_TURN_TEXT * 6 + 128];

    /* GET /api/status */
    if (strcmp(method, "GET") == 0 && strcmp(path, "/api/status") == 0) {
        snprintf(json_buf, sizeof(json_buf),
            "{\"turns\":%d,\"rag_chunks\":%d,\"rag\":%s,\"memory\":%s}",
            n_turns, rag_cfg.n_chunks,
            rag_cfg.enabled ? "true" : "false",
            g_use_memory ? "true" : "false");
        http_json(client_fd, 200, json_buf);
        return;
    }

    /* POST /api/chat */
    if (strcmp(method, "POST") == 0 && strcmp(path, "/api/chat") == 0) {
        char message[MAX_INPUT];
        api_json_field field = {.name = "message", .text = message, .capacity = sizeof(message)};
        int error = api_json_read(body, &field, 1);
        if (error || !field.present || !*message) {
            http_body_error(client_fd, error ? error : 400);
            return;
        }

        char response[MAX_TURN_TEXT];
        char escaped[MAX_TURN_TEXT * 6];
        int turn = do_chat(message, response, sizeof(response));

        if (turn < 0) {
            http_json(client_fd, 500, "{\"error\":\"inference failed\"}");
            return;
        }

        api_json_escape(response, escaped);
        snprintf(json_buf, sizeof(json_buf),
            "{\"response\":\"%s\",\"turn\":%d}", escaped, turn);
        http_json(client_fd, 200, json_buf);
        return;
    }

    /* POST /api/rag */
    if (strcmp(method, "POST") == 0 && strcmp(path, "/api/rag") == 0) {
        api_json_field field = {.name = "enabled", .boolean = !rag_cfg.enabled};
        int error = *body ? api_json_read(body, &field, 1) : 0;
        if (error) {
            http_body_error(client_fd, error);
            return;
        }
        rag_cfg.enabled = field.boolean;
        if (rag_cfg.enabled && rag_cfg.n_chunks == 0)
            rag_cfg.n_chunks = rag_load_manifest(&rag_cfg);
        snprintf(json_buf, sizeof(json_buf),
            "{\"rag\":%s,\"rag_chunks\":%d}",
            rag_cfg.enabled ? "true" : "false", rag_cfg.n_chunks);
        http_json(client_fd, 200, json_buf);
        return;
    }

    /* POST /api/ingest */
    if (strcmp(method, "POST") == 0 && strcmp(path, "/api/ingest") == 0) {
        char file_path[PATH_MAX], text_buf[MAX_INPUT];
        api_json_field fields[] = {
            {.name = "file", .text = file_path, .capacity = sizeof(file_path)},
            {.name = "text", .text = text_buf, .capacity = sizeof(text_buf)}
        };
        int error = api_json_read(body, fields, 2);
        if (error) {
            http_body_error(client_fd, error);
            return;
        }
        int have_file = fields[0].present, have_text = fields[1].present;
        if (have_file == have_text || (have_text && !*text_buf)) {
            http_json(client_fd, 400, "{\"error\":\"provide one nonempty 'file' or 'text'\"}");
            return;
        }

        char dir[PATH_MAX], snapshot[PATH_MAX + 16];
        if (rag_temp_directory(dir) != 0) {
            http_json(client_fd, 500, "{\"error\":\"cannot create ingest workspace\"}");
            return;
        }
        snprintf(snapshot, sizeof(snapshot), "%s/input.txt", dir);
        int status = have_file ? snapshot_ingest_file(file_path, snapshot) :
                                 (rag_write_text(snapshot, text_buf) == 0 ? 0 : 500);
        int ok = status == 0 && rag_ingest(&rag_cfg, snapshot) == 0;
        unlink(snapshot);
        rmdir(dir);
        if (status) {
            http_json(client_fd, status,
                      "{\"error\":\"ingest requires text or a regular file under the ingest root\"}");
            return;
        }
        if (ok) {
            rag_cfg.n_chunks = rag_load_manifest(&rag_cfg);
            rag_cfg.enabled = 1;
            rag_prefetch_model(g_model_path);
        }

        snprintf(json_buf, sizeof(json_buf),
            "{\"success\":%s,\"chunks\":%d}",
            ok ? "true" : "false", rag_cfg.n_chunks);
        http_json(client_fd, ok ? 200 : 500, json_buf);
        return;
    }

    /* POST /api/save */
    if (strcmp(method, "POST") == 0 && strcmp(path, "/api/save") == 0) {
        if (!g_session_path) {
            http_json(client_fd, 400, "{\"error\":\"no session file configured\"}");
            return;
        }
        int ok = (session_save(g_session_path) == 0);
        snprintf(json_buf, sizeof(json_buf),
            "{\"success\":%s,\"turns\":%d}", ok ? "true" : "false", n_turns);
        http_json(client_fd, 200, json_buf);
        return;
    }

    /* POST /api/load */
    if (strcmp(method, "POST") == 0 && strcmp(path, "/api/load") == 0) {
        if (!g_session_path) {
            http_json(client_fd, 400, "{\"error\":\"no session file configured\"}");
            return;
        }
        int ok = (session_load(g_session_path) == 0);
        snprintf(json_buf, sizeof(json_buf),
            "{\"success\":%s,\"turns\":%d}", ok ? "true" : "false", n_turns);
        http_json(client_fd, 200, json_buf);
        return;
    }

    /* 404 */
    http_json(client_fd, 404, "{\"error\":\"not found\"}");
}

/* ---------- Connection workers ---------- */

typedef struct {
    int fd;
} conn_t;

static pthread_mutex_t g_infer_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_conn_mutex  = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_conn_idle = PTHREAD_COND_INITIALIZER;
static int g_active_conns = 0;
#define MAX_CONNS 16
#define REQUEST_TIMEOUT_MS 10000

typedef struct {
    char *method, *path, *body;
    const char *host, *origin, *authorization;
    size_t body_len;
} http_request;

static int http_parse_headers(char *buf, char *end, http_request *req) {
    if (memchr(buf, '\0', (size_t)(end - buf))) return 400;
    *end = '\0';
    char *first_end = strstr(buf, "\r\n");
    if (!first_end) return 400;
    *first_end = '\0';

    char *target = strchr(buf, ' ');
    if (!target || target == buf) return 400;
    *target++ = '\0';
    char *version = strchr(target, ' ');
    if (!version || *target != '/') return 400;
    *version++ = '\0';
    if (strcmp(version, "HTTP/1.1") != 0 && strcmp(version, "HTTP/1.0") != 0) return 400;
    for (const char *p = target; *p; p++)
        if ((unsigned char)*p < 0x21 || (unsigned char)*p > 0x7e) return 400;
    req->method = buf;
    req->path = target;
    req->body = end + 4;

    int count = 0, have_length = 0;
    for (char *line = first_end + 2; line < end; ) {
        if (++count > MAX_HEADERS) return 413;
        char *line_end = strstr(line, "\r\n");
        if (!line_end) line_end = end;
        char *next_line = line_end + 2;
        *line_end = '\0';
        char *value = strchr(line, ':');
        if (!value || value == line) return 400;
        *value++ = '\0';
        const char *name_chars = "!#$%&'*+-.^_`|~0123456789"
                                 "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        if (line[strspn(line, name_chars)]) return 400;
        value += strspn(value, " \t");
        for (char *p = value; *p; p++)
            if (((unsigned char)*p < 0x20 && *p != '\t') || *p == 0x7f) return 400;
        while (line_end > value && (line_end[-1] == ' ' || line_end[-1] == '\t'))
            *--line_end = '\0';

        const char **slot = NULL;
        if (strcasecmp(line, "Host") == 0) slot = &req->host;
        else if (strcasecmp(line, "Origin") == 0) slot = &req->origin;
        else if (strcasecmp(line, "Authorization") == 0) slot = &req->authorization;
        else if (strcasecmp(line, "Transfer-Encoding") == 0) return 400;
        else if (strcasecmp(line, "Content-Length") == 0) {
            if (have_length++ || !*value) return 400;
            for (const char *p = value; *p; p++) {
                if (*p < '0' || *p > '9') return 400;
                req->body_len = req->body_len * 10 + (size_t)(*p - '0');
                if (req->body_len >= HTTP_BUF_SIZE) return 413;
            }
        }
        if (slot) {
            if (*slot || !*value) return 400;
            *slot = value;
        }
        line = next_line;
    }
    return req->host ? 0 : 400;
}

static int64_t monotonic_ms(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) return -1;
    return (int64_t)time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

static int http_read_request(int fd, char *buf, http_request *req) {
    int64_t start = monotonic_ms();
    if (start < 0) return 500;
    size_t have = 0, expected = 0;
    while (have < HTTP_BUF_SIZE - 1) {
        int64_t now = monotonic_ms();
        if (now < 0) return 500;
        int64_t remaining = start + REQUEST_TIMEOUT_MS - now;
        if (remaining <= 0) return 408;

        struct pollfd input = {.fd = fd, .events = POLLIN};
        int ready = poll(&input, 1, (int)remaining);
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0) return ready == 0 ? 408 : 400;
        size_t search_from = have > 3 ? have - 3 : 0;
        ssize_t n = read(fd, buf + have, HTTP_BUF_SIZE - 1 - have);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 400;
        have += (size_t)n;
        buf[have] = '\0';
        if (!expected) {
            char *end = strstr(buf + search_from, "\r\n\r\n");
            if (!end) continue;
            int error = http_parse_headers(buf, end, req);
            if (error) return error;
            expected = (size_t)(req->body - buf) + req->body_len;
            if (expected >= HTTP_BUF_SIZE) return 413;
        }
        if (have >= expected) {
            if (memchr(req->body, '\0', req->body_len)) return 400;
            buf[expected] = '\0';
            return 0;
        }
    }
    return 413;
}

static int local_host(const char *host) {
    size_t len = strcspn(host, ":");
    if (!((len == 9 && strncasecmp(host, "localhost", len) == 0) ||
          (len == strlen(g_listen_ip) && strncmp(host, g_listen_ip, len) == 0)))
        return 0;
    /* Also accept ports assigned by adb forwarding. */
    if (!host[len]) return 1;
    const char *port = host + len + 1;
    size_t digits = strspn(port, "0123456789");
    return digits > 0 && digits <= 5 && port[digits] == '\0';
}

static int same_origin(const http_request *req) {
    const char *origin = req->origin;
    if (!origin) return 1;
    if (strncmp(origin, "http://", 7) == 0) origin += 7;
    else if (strncmp(origin, "https://", 8) == 0) origin += 8;
    else return 0;
    return strcasecmp(origin, req->host) == 0;
}

static void *conn_worker(void *arg) {
    conn_t *conn = arg;
    int fd = conn->fd;
    free(conn);

    char *buf = malloc(HTTP_BUF_SIZE);
    http_request req = {0};
    int error = buf ? http_read_request(fd, buf, &req) : 503;
    if (error) {
        http_json(fd, error,
                  error == 413 ? "{\"error\":\"request too large\"}" :
                  error == 408 ? "{\"error\":\"request timed out\"}" :
                  "{\"error\":\"cannot read request\"}");
    } else if ((!*g_token && !local_host(req.host)) || !same_origin(&req)) {
        http_json(fd, 403, "{\"error\":\"invalid Host or Origin\"}");
    } else if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/") == 0) {
        http_respond(fd, 200, "text/html; charset=utf-8", WEB_UI, (int)strlen(WEB_UI));
    } else if (!request_is_authorized(req.authorization)) {
        http_json(fd, 401, "{\"error\":\"unauthorized\"}");
    } else {
        pthread_mutex_lock(&g_infer_mutex);
        handle_request(fd, req.method, req.path, req.body);
        pthread_mutex_unlock(&g_infer_mutex);
    }

    free(buf);
    close(fd);
    pthread_mutex_lock(&g_conn_mutex);
    g_active_conns--;
    if (g_active_conns == 0) pthread_cond_signal(&g_conn_idle);
    pthread_mutex_unlock(&g_conn_mutex);
    return NULL;
}

/* ---------- Main ---------- */

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: moltar-server <model.gguf> [options]\n\n"
            "Options:\n"
            "  -t N         threads (default: 2)\n"
            "  -c N         context size (default: 3072)\n"
            "  -n N         max tokens per response (default: %d)\n"
            "  -p PORT      HTTP port (default: %d)\n"
            "  --host HOST  IPv4 bind address (default: 127.0.0.1)\n"
            "  --token T    API bearer token (or set MOLTAR_TOKEN)\n"
            "  --ingest-root DIR  only ingest regular files under DIR (default: %s)\n"
            "  --temp F     temperature (default: 0.4)\n"
            "  --rag        enable ColBERT RAG\n"
            "  --session F  session file for persistence\n"
            "  --no-memory  disable working memory\n",
            MAX_RESPONSE, DEFAULT_PORT, DEFAULT_INGEST_ROOT);
        return 1;
    }

    g_model_path = argv[1];
    int n_threads = 2, n_ctx = 3072, port = DEFAULT_PORT;
    float temp = 0.4f;
    int top_k = 40;
    float top_p = 0.9f;
    g_session_path = NULL;

    const char *host = "127.0.0.1";
    const char *ingest_root = NULL;
    g_token = getenv("MOLTAR_TOKEN");
    if (!g_token) g_token = "";

    rag_cfg.enabled = 0;
    snprintf(rag_cfg.colbert_model, sizeof(rag_cfg.colbert_model), "%s", RAG_COLBERT);
    snprintf(rag_cfg.embedding_bin, sizeof(rag_cfg.embedding_bin), "%s", RAG_EMBEDDING);
    snprintf(rag_cfg.search_bin, sizeof(rag_cfg.search_bin), "%s", RAG_SEARCH);
    snprintf(rag_cfg.index_dir, sizeof(rag_cfg.index_dir), "%s", RAG_INDEX);
    rag_cfg.top_k = RAG_TOP_K;
    rag_cfg.n_chunks = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) n_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) g_n_predict = atoi(argv[++i]);
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc)
            host = argv[++i];
        else if (strcmp(argv[i], "--token") == 0 && i + 1 < argc)
            g_token = argv[++i];
        else if (strcmp(argv[i], "--ingest-root") == 0 && i + 1 < argc)
            ingest_root = argv[++i];
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--rag") == 0) rag_cfg.enabled = 1;
        else if (strcmp(argv[i], "--session") == 0 && i + 1 < argc) g_session_path = argv[++i];
        else if (strcmp(argv[i], "--no-memory") == 0) g_use_memory = 0;
        else if (strcmp(argv[i], "--rag-index") == 0 && i + 1 < argc)
            snprintf(rag_cfg.index_dir, sizeof(rag_cfg.index_dir), "%s", argv[++i]);
        else { fprintf(stderr, "Unknown option: %s\n", argv[i]); return 1; }
    }

    if (port <= 0 || port > 65535) {
        fprintf(stderr, "[server] ERROR: invalid port %d\n", port);
        return 1;
    }
    if (n_ctx < 512 || n_ctx > 131072) {
        fprintf(stderr, "[server] ERROR: invalid context size %d\n", n_ctx);
        return 1;
    }
    if (n_threads < 1 || n_threads > 64) {
        fprintf(stderr, "[server] ERROR: invalid thread count %d\n", n_threads);
        return 1;
    }

    if (strcmp(host, "localhost") == 0) host = "127.0.0.1";
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[server] invalid IPv4 bind address '%s'\n", host);
        return 1;
    }
    snprintf(g_listen_ip, sizeof(g_listen_ip), "%s", host);
    for (const unsigned char *p = (const unsigned char *)g_token; *p; p++) {
        if (*p < 0x21 || *p > 0x7e || p - (const unsigned char *)g_token >= 255) {
            fprintf(stderr, "[server] token must be at most 255 printable ASCII bytes without spaces\n");
            return 1;
        }
    }
    if ((ntohl(addr.sin_addr.s_addr) >> 24) != 127 && !*g_token) {
        fprintf(stderr,
            "[server] ERROR: refusing to bind %s without --token/MOLTAR_TOKEN\n",
            host);
        return 1;
    }

    const char *root = ingest_root ? ingest_root : DEFAULT_INGEST_ROOT;
    if (realpath(root, g_ingest_root))
        g_ingest_fd = open(g_ingest_root, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (ingest_root && g_ingest_fd < 0) {
        fprintf(stderr, "[server] cannot open ingest root '%s'\n", ingest_root);
        return 1;
    }

    /* Initialize RAG */
    if (rag_cfg.enabled) {
        rag_cfg.n_chunks = rag_load_manifest(&rag_cfg);
        if (rag_cfg.n_chunks > 0)
            fprintf(stderr, "[server] RAG: %d chunks in %s\n", rag_cfg.n_chunks, rag_cfg.index_dir);
        else { fprintf(stderr, "[server] WARN: RAG enabled but no index\n"); rag_cfg.enabled = 0; }
    }

    /* Initialize LLM */
    fprintf(stderr, "[server] Loading backends...\n");
    ggml_backend_load_all();

    fprintf(stderr, "[server] Loading model: %s\n", g_model_path);
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    g_model = llama_model_load_from_file(g_model_path, mp);
    if (!g_model) { fprintf(stderr, "[server] ERROR: model load failed\n"); return 1; }

    g_vocab = llama_model_get_vocab(g_model);
    g_n_embd = llama_model_n_embd(g_model);

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx;
    cp.n_threads = n_threads; cp.n_threads_batch = n_threads;
    cp.embeddings = 1; cp.no_perf = 1;
    g_ctx = llama_init_from_model(g_model, cp);
    if (!g_ctx) { fprintf(stderr, "[server] ERROR: context init failed\n"); return 1; }

    struct llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    sp.no_perf = 1;
    g_smpl = llama_sampler_chain_init(sp);
    if (temp < 0.01f) {
        llama_sampler_chain_add(g_smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(g_smpl, llama_sampler_init_top_k(top_k));
        llama_sampler_chain_add(g_smpl, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(g_smpl, llama_sampler_init_min_p(0.05f, 1));
        llama_sampler_chain_add(g_smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(g_smpl, llama_sampler_init_penalties(
            64, 1.1f, 0.0f, 0.0f));
        llama_sampler_chain_add(g_smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    /* Initialize memory */
    if (g_use_memory) {
        moltar_proj_init(&proj, g_n_embd, PROJ_SEED);
        if (posix_memalign(&topo_buf, 64, MAX_TURNS * sizeof(lcvdb_topo_t)) != 0 ||
            posix_memalign(&vec_buf, 64, MAX_TURNS * sizeof(lcvdb_vec_t)) != 0) {
            fprintf(stderr, "[server] ERROR: LCVDB alloc failed\n"); return 1;
        }
        lcvdb_init(&vdb, topo_buf, vec_buf, MAX_TURNS);
        if (g_session_path && session_load(g_session_path) == 0)
            fprintf(stderr, "[server] Session restored: %d turns\n", n_turns);
    }

    g_prompt_tokens = (llama_token *)malloc(MAX_PROMPT_TOKENS * sizeof(llama_token));
    g_prompt_buf = (char *)malloc(MAX_PROMPT_BUF);

    /* Start HTTP server */
    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);
    signal(SIGPIPE, SIG_IGN);

    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) { perror("socket"); return 1; }
    if (fcntl(server_fd, F_SETFD, FD_CLOEXEC) < 0 ||
        fcntl(server_fd, F_SETFL, O_NONBLOCK) < 0) {
        perror("configure listener"); close(server_fd); return 1;
    }

    int opt = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    if (bind(server_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("bind"); close(server_fd); return 1;
    }
    if (listen(server_fd, 16) < 0) {
        perror("listen"); close(server_fd); return 1;
    }

    fprintf(stderr, "\n[server] Moltar listening on http://%s:%d\n", host, port);
    fprintf(stderr, "[server] Auth: %s | Ingest root: %s\n",
            g_token[0] ? "bearer token" : "disabled (loopback only)",
            g_ingest_fd >= 0 ? g_ingest_root : "disabled");
    fprintf(stderr, "[server] Memory: %s | RAG: %s | Threads: %d | Temp: %.1f\n\n",
            g_use_memory ? "ON" : "OFF", rag_cfg.enabled ? "ON" : "OFF", n_threads, temp);

    /* Accept loop. Each connection gets its own worker so that a slow client
     * cannot block new connections; model state is serialized by
     * g_infer_mutex. */
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0 ||
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED) != 0 ||
        pthread_attr_setstacksize(&attr, 2 * 1024 * 1024) != 0) {
        fprintf(stderr, "[server] cannot configure HTTP workers\n");
        close(server_fd);
        return 1;
    }

    int exit_status = 0;
    while (g_running) {
        struct pollfd listener = {.fd = server_fd, .events = POLLIN};
        int ready = poll(&listener, 1, 250);
        if (ready < 0 && errno == EINTR) continue;
        if (ready < 0 || (listener.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            fprintf(stderr, "[server] listener failed\n");
            exit_status = 1;
            break;
        }
        if (!g_running || !(listener.revents & POLLIN)) continue;

#if defined(__linux__)
        int client_fd = accept4(server_fd, NULL, NULL, SOCK_CLOEXEC);
#else
        int client_fd = accept(server_fd, NULL, NULL);
#endif
        if (client_fd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ||
                errno == ECONNABORTED)
                continue;
            perror("accept");
            exit_status = 1;
            break;
        }

        const struct timeval tv = {.tv_sec = REQUEST_TIMEOUT_MS / 1000};
        if (fcntl(client_fd, F_SETFD, FD_CLOEXEC) < 0 ||
            fcntl(client_fd, F_SETFL, 0) < 0 ||
            setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) < 0 ||
            setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) < 0) {
            close(client_fd);
            continue;
        }

        pthread_mutex_lock(&g_conn_mutex);
        if (g_active_conns >= MAX_CONNS) {
            pthread_mutex_unlock(&g_conn_mutex);
            http_json(client_fd, 503, "{\"error\":\"busy\"}");
            close(client_fd);
            continue;
        }
        g_active_conns++;
        pthread_mutex_unlock(&g_conn_mutex);

        conn_t *conn = (conn_t *)malloc(sizeof(*conn));
        if (!conn) {
            pthread_mutex_lock(&g_conn_mutex);
            g_active_conns--;
            pthread_mutex_unlock(&g_conn_mutex);
            close(client_fd);
            continue;
        }
        conn->fd = client_fd;

        pthread_t tid;
        if (pthread_create(&tid, &attr, conn_worker, conn) != 0) {
            free(conn);
            pthread_mutex_lock(&g_conn_mutex);
            g_active_conns--;
            pthread_mutex_unlock(&g_conn_mutex);
            close(client_fd);
        }
    }
    close(server_fd);
    pthread_attr_destroy(&attr);

    /* Let in-flight requests finish before tearing down the model. */
    pthread_mutex_lock(&g_conn_mutex);
    while (g_active_conns > 0)
        pthread_cond_wait(&g_conn_idle, &g_conn_mutex);
    pthread_mutex_unlock(&g_conn_mutex);

    /* Cleanup */
    fprintf(stderr, "\n[server] Shutting down...\n");
    if (g_session_path && g_use_memory && n_turns > 0) {
        if (session_save(g_session_path) == 0)
            fprintf(stderr, "[server] Session saved: %d turns\n", n_turns);
    }

    if (g_ingest_fd >= 0) close(g_ingest_fd);
    free(g_prompt_tokens);
    free(g_prompt_buf);
    llama_sampler_free(g_smpl);
    llama_free(g_ctx);
    llama_model_free(g_model);
    llama_backend_free();
    if (g_use_memory) { free(topo_buf); free(vec_buf); }

    return exit_status;
}
