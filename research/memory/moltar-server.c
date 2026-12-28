/* ==========================================================================
 * Moltar Server — HTTP API for Three-Layer Memory Agent
 * ==========================================================================
 * Thread-per-connection HTTP server embedding the full moltar-agent:
 *   - LFM2 inference via libllama.so
 *   - LCVDB working memory (question-dependent lexical recall)
 *   - ColBERT RAG knowledge retrieval (via subprocess)
 *   - Session persistence (save/load LCVDB + turns)
 *
 * API:
 *   GET  /              → embedded web chat UI
 *   POST /api/chat      → {"message":"..."} → {"response":"...","turn":N}
 *   POST /api/chat/stream → same message, NDJSON deltas and terminal record
 *   POST /api/ingest    → {"file":"..."} or {"text":"..."} → {"chunks":N}
 *   GET  /api/status    → {"turns":N,"rag_chunks":N,"rag":bool}
 *   GET  /api/status?ticket=1 → status and a single-use chat ticket
 *   POST /api/rag       → {"enabled":bool}
 *   POST /api/save      → save session
 *   POST /api/load      → load session; {"confirm":true} to discard edits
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
#include <netinet/tcp.h>
#include <arpa/inet.h>

#include "chat.h"
#include "http_stream.h"
#include "http_ticket.h"

/* ---------- HTTP Configuration ---------- */

#define DEFAULT_PORT    8080
#define HTTP_BUF_SIZE   65536
#define MAX_HEADERS     64

/* ---------- Turn storage ---------- */

static session_t memory;
static chat_t chat;
static chat_tickets tickets;

/* ---------- RAG Configuration ---------- */

static rag_config_t rag_cfg;

/* Serialize turns, reloads and ranker changes in that order of locking:
 * inference first, then session. Only status and save may take the session
 * lock alone. They see the last committed turn while the index is busy. */
static pthread_mutex_t g_infer_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_session_mutex = PTHREAD_MUTEX_INITIALIZER;

static void search_wait(int waiting) {
    if (waiting) pthread_mutex_unlock(&g_session_mutex);
    else pthread_mutex_lock(&g_session_mutex);
}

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
        if (n < sizeof(buf)) break;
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

/* ---------- Embedded Web UI ---------- */

#define WEB_NUMBER_(n) #n
#define WEB_NUMBER(n) WEB_NUMBER_(n)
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
".pending::after{content:' ▍';color:#e94560}\n"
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
"let token='',ticket='',statusRequest=0;\n"
"class ApiError extends Error {}\n"
"async function api(path,options={}){\n"
"  const headers=new Headers(options.headers);\n"
"  if(token)headers.set('Authorization','Bearer '+token);\n"
"  let r=await fetch(path,{...options,headers,redirect:'error'});\n"
"  if(r.status===401&&!options.method){\n"
"    token=window.prompt('Moltar access token')||'';\n"
"    if(token){headers.set('Authorization','Bearer '+token);r=await fetch(path,{...options,headers,redirect:'error'});}\n"
"  }\n"
"  if(!r.ok){\n"
"    const body=await readJSON(r);\n"
"    if(!validText(body.error)||!body.error||'response' in body||('stored' in body&&body.stored!==false))throw new Error('Invalid error');\n"
"    // A network retry can hit a busy server after the first POST committed.\n"
"    const uncertain=options.method&&r.status>=500&&body.stored!==false;\n"
"    throw new ApiError(body.error+(uncertain?'\\nCheck the turn count before resending.':''));\n"
"  }\n"
"  if(r.status!==200)throw new Error('Incomplete reply');\n"
"  return r;\n"
"}\n"
"function addMsg(text,cls){const d=document.createElement('div');d.className='msg '+cls;d.textContent=text;chat.appendChild(d);chat.scrollTop=chat.scrollHeight;return d;}\n"
"const count=n=>Number.isSafeInteger(n)&&n>=0;\n"
"const validTurn=n=>count(n)&&n<=" WEB_NUMBER(MAX_TURNS) ";\n"
"const validText=s=>typeof s==='string'&&!/[\\u0000\\ud800-\\udfff]/u.test(s);\n"
"const maxBytes=" WEB_NUMBER(MAX_ANSWER_BYTES) ",maxLine=6*maxBytes+1024;\n"
"const encoder=typeof TextEncoder==='undefined'?null:new TextEncoder();\n"
"const utf8Size=s=>encoder?encoder.encode(s).length:new Blob([s]).size;\n"
"const validIds=(a,n,max,limit)=>Array.isArray(a)&&a.length===n&&n<=max&&new Set(a).size===n&&a.every(i=>count(i)&&i<limit);\n"
"const passages=(a,n)=>validIds(a,n," WEB_NUMBER(RAG_TOP_K) "," WEB_NUMBER(COLBERT_MAX_DOCS) ");\n"
"async function refreshStatus(){\n"
"  const request=++statusRequest;\n"
"  try{\n"
"    const s=await readJSON(await api('/api/status?ticket=1'));\n"
"    if(request!==statusRequest)return;\n"
"    if(!validTurn(s.turns)||!['disabled','empty','failed','enabled','busy'].includes(s.rag_status)||\n"
"       typeof s.ticket!=='string'||!/^[0-9a-f]{" WEB_NUMBER(CHAT_TICKET_LEN) "}$/.test(s.ticket))throw new Error('Invalid status');\n"
"    ticket=s.ticket;status.textContent='Turns: '+s.turns+' | RAG: '+s.rag_status;\n"
"  }catch(e){if(request===statusRequest){ticket='';status.textContent=e.message;}}\n"
"}\n"
"function parseRecord(text){\n"
"  // JSON.parse keeps only the last value of a repeated key. Compare the\n"
"  // number of field separators on the wire to the surviving object keys.\n"
"  let fields=0,quoted=false;\n"
"  const result=JSON.parse(text,(key,value)=>{\n"
"    if(value&&typeof value==='object'&&!Array.isArray(value))fields+=Object.keys(value).length;\n"
"    return value;\n"
"  });\n"
"  for(let i=0;i<text.length;i++){\n"
"    if(text[i]==='\\\\')i++;\n"
"    else if(text[i]==='\"')quoted=!quoted;\n"
"    else if(!quoted&&text[i]===':')fields--;\n"
"  }\n"
"  if(fields||!result||typeof result!=='object'||Array.isArray(result))throw new Error('Invalid record');\n"
"  return result;\n"
"}\n"
"async function readJSON(r){\n"
"  // Response.json() silently replaces invalid UTF-8 with replacement characters.\n"
"  const bytes=new Uint8Array(await r.arrayBuffer());\n"
"  if(bytes.length>maxLine)throw new Error('Oversized reply');\n"
"  const json=typeof TextDecoder!=='undefined'?new TextDecoder('utf-8',{fatal:true}).decode(bytes):\n"
"    decodeURIComponent(Array.from(bytes,b=>'%'+b.toString(16).padStart(2,'0')).join(''));\n"
"  return parseRecord(json);\n"
"}\n"
"async function readReply(r){return replyText(await readJSON(r));}\n"
"function validVerification(r){\n"
"  if(r.verification===undefined)return true;\n"
"  const v=r.verification,subset=(a,b)=>Array.isArray(a)&&new Set(a).size===a.length&&a.every(i=>b.includes(i));\n"
"  if(!v||r.evidence!==undefined||r.finish_reason!=='stop'||!['strict','shadow'].includes(v.mode)||\n"
"     !subset(v.passage_ids,r.passage_ids)||!subset(v.history_ids,r.history_ids))return false;\n"
"  const sources=v.passage_ids.length+v.history_ids.length;\n"
"  if(v.reason==='supported')return sources>0&&['keep','replace'].includes(v.decision);\n"
"  if(['unknown','missing','conflict','tie'].includes(v.reason))return v.decision==='qualify';\n"
"  return ['question','source','incomplete'].includes(v.reason)&&v.decision==='defer'&&!sources;\n"
"}\n"
"function validEvidence(r){\n"
"  if(r.evidence===undefined)return true;\n"
"  const {mode,decision,candidates}=r.evidence||{};\n"
"  if(!['shadow','filter','guarded'].includes(mode)||!Array.isArray(candidates)||\n"
"     !candidates.every(c=>Array.isArray(c)&&c.length===2&&Number.isInteger(c[1])&&Math.abs(c[1])<=1000000000))return false;\n"
"  const ids=candidates.map(c=>c[0]),abstain=r.finish_reason==='abstain';\n"
"  if(!ids.length)return decision==='bypass'&&!abstain;\n"
"  if(!passages(ids,ids.length))return false;\n"
"  if(abstain)return mode!=='shadow'&&(decision==='abstain'||(mode==='guarded'&&decision==='defer'));\n"
"  if(decision==='select')return mode!=='shadow'&&r.passages===1&&!r.history_turns&&ids.includes(r.passage_ids[0]);\n"
"  return ((mode==='shadow'&&decision==='observe')||(mode==='filter'&&decision==='defer'))&&\n"
"    r.passages>0&&r.passage_ids.every((id,i)=>id===ids[i]);\n"
"}\n"
"function replyText(r){\n"
"  if(r&&r.departure!==undefined&&(r.verification!==undefined||r.evidence!==undefined||r.finish_reason!=='stop'||\n"
"     !['literal','withdrawal','verified','consensus','unknown','conflict','unsupported','ambiguous','insufficient','incomplete'].includes(r.departure)))\n"
"    throw new Error('Invalid departure');\n"
"  if(!r||'error' in r||'status' in r||!validText(r.response)||utf8Size(r.response)>maxBytes||!validTurn(r.turn)||r.stored!==(r.turn>0)||\n"
"     !count(r.prompt_tokens)||r.prompt_tokens>=" WEB_NUMBER(MAX_CONTEXT) "||!passages(r.passage_ids,r.passages)||\n"
"     !validIds(r.history_ids,r.history_turns," WEB_NUMBER(MAX_HISTORY) ",r.turn-1)||!validEvidence(r)||\n"
"     !r.history_ids.every((id,i,a)=>i===0||a[i-1]<id)||!validVerification(r))throw new Error('Invalid chat result');\n"
"  if(r.finish_reason==='abstain'){\n"
"    if(r.response!=='UNKNOWN'||r.prompt_tokens||r.passages||r.history_turns)throw new Error('Invalid abstention');\n"
"  }else if(!r.prompt_tokens||r.finish_reason!=='stop')throw new Error('Invalid generation');\n"
"  return r.response;\n"
"}\n"
"async function showReply(response,bubble){\n"
"  const reader=response.body.getReader(),decoder=new TextDecoder('utf-8',{fatal:true});\n"
"  let buffer='',answer='',bytes=0,complete=false,failure='';\n"
"  try{\n"
"    for(;;){\n"
"      const {value,done}=await reader.read();\n"
"      buffer+=decoder.decode(value,{stream:!done});\n"
"      let end;\n"
"      while((end=buffer.indexOf('\\n'))!==-1){\n"
"        if(end>maxLine)throw new Error('Oversized record');\n"
"        const item=parseRecord(buffer.slice(0,end));buffer=buffer.slice(end+1);\n"
"        if(complete)throw new Error('Unexpected data after reply');\n"
"        if(Object.keys(item).length!==(item.type==='error'?4:2))throw new Error('Invalid record');\n"
"        if(item.type==='error'&&item.stored===false&&count(item.status)&&item.status>=400&&item.status<600&&validText(item.error)&&item.error){\n"
"          failure=item.error;complete=true;continue;\n"
"        }\n"
"        if(item.type==='done'&&replyText(item.result)===answer){complete=true;continue;}\n"
"        if(item.type!=='delta'||!validText(item.text)||!item.text)throw new Error('Invalid reply');\n"
"        bytes+=utf8Size(item.text);\n"
"        if(bytes>maxBytes)throw new Error('Oversized reply');\n"
"        const follow=chat.scrollHeight-chat.scrollTop-chat.clientHeight<40;\n"
"        if(!answer){bubble.className='msg bot pending';bubble.textContent='';}\n"
"        answer+=item.text;bubble.append(item.text);\n"
"        if(follow)chat.scrollTop=chat.scrollHeight;\n"
"      }\n"
"      if(buffer.length>maxLine)throw new Error('Oversized record');\n"
"      if(done)break;\n"
"    }\n"
"    if(!complete||buffer)throw new Error('Missing terminal record');\n"
"    if(failure)throw new ApiError(failure);\n"
"    bubble.className='msg bot';bubble.textContent=answer;\n"
"  }catch(e){reader.cancel().catch(()=>{});throw e;}finally{reader.releaseLock();}\n"
"}\n"
"async function send(){\n"
"  const text=input.value.trim();if(!text||btn.disabled)return;\n"
"  input.value='';btn.disabled=true;\n"
"  addMsg(text,'user');\n"
"  const thinking=addMsg('Thinking...','thinking');\n"
"  try{\n"
"    if(!ticket)await refreshStatus();\n"
"    if(!ticket)throw new ApiError('Message not sent. Could not get a chat ticket.');\n"
"    const body=JSON.stringify({message:text,ticket});ticket='';\n"
"    const stream=typeof ReadableStream!=='undefined'&&typeof TextDecoder!=='undefined'&&'body' in Response.prototype;\n"
"    const r=await api(stream?'/api/chat/stream':'/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body});\n"
"    if(stream)await showReply(r,thinking);\n"
"    else{thinking.textContent=await readReply(r);thinking.className='msg bot';}\n"
"  }catch(e){\n"
"    thinking.className='msg thinking';\n"
"    thinking.textContent='Error: '+(e instanceof ApiError?e.message:'Reply interrupted. Check the turn count before resending.');\n"
"  }\n"
"  btn.disabled=false;input.focus();refreshStatus();\n"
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

static int http_respond(int fd, int code, const char *content_type,
                        const char *body, int body_len, int keep) {
    const char *status_text =
        (code == 200) ? "OK" :
        (code == 400) ? "Bad Request" :
        (code == 401) ? "Unauthorized" :
        (code == 403) ? "Forbidden" :
        (code == 404) ? "Not Found" :
        (code == 408) ? "Request Timeout" :
        (code == 409) ? "Conflict" :
        (code == 413) ? "Payload Too Large" :
        (code == 422) ? "Unprocessable Content" :
        (code == 500) ? "Internal Server Error" :
        (code == 507) ? "Insufficient Storage" :
        (code == 503) ? "Service Unavailable" : "Error";
    char header[512];
    int hlen = snprintf(header, sizeof(header),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %d\r\n"
        "Cache-Control: no-store\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Connection: %s\r\n"
        "%s"
        "\r\n",
        code, status_text, content_type, body_len, keep ? "keep-alive" : "close",
        code == 401 ? "WWW-Authenticate: Bearer\r\n" : "");
    return hlen > 0 && (size_t)hlen < sizeof(header) &&
           !write_all(fd, header, (size_t)hlen) && !write_all(fd, body, (size_t)body_len) && keep;
}

static void http_json(int fd, int code, const char *json) {
    http_respond(fd, code, "application/json", json, (int)strlen(json), 0);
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

/* IDs are bounded by MAX_TURNS and COLBERT_MAX_DOCS. Leave room for
 * an arbitrary int, the comma and the terminating NUL per element. */
static void json_ids(char *dst, const int *ids, int count) {
    *dst = 0;
    for (int i = 0; i < count; ++i) {
        snprintf(dst, 13, "%s%d", i ? "," : "", ids[i]);
        dst += strlen(dst);
    }
}

static void handle_request(int client_fd, const char *method, const char *path,
                           const char *body, int *reuse) {
    char json_buf[512];
    int keep = *reuse;
    *reuse = 0;  /* Only reuse a fully written, explicitly framed response. */

    /* Both paths share the same ticket pool and final answer format. */
    int streaming = !strcmp(path, "/api/chat/stream");
    if (!strcmp(method, "POST") && (streaming || !strcmp(path, "/api/chat"))) {
        char message[MAX_USER_BYTES + 1], ticket[CHAT_TICKET_LEN + 1];
        api_json_field fields[] = {
            {.name = "message", .text = message, .capacity = sizeof(message)},
            {.name = "ticket", .text = ticket, .capacity = sizeof(ticket), .fixed = 1}
        };
        int error = api_json_read(body, fields, 2);
        if (error || !fields[0].present || !*message) {
            http_body_error(client_fd, error ? error : 400);
            return;
        }
        /* Consume before inference, even if the first write or decode fails.
         * A repeated request cannot tell whether the first turn was stored. */
        if (fields[1].present && (error = take_ticket(&tickets, ticket))) {
            http_json(client_fd, error, error == 409 ?
                "{\"error\":\"Chat ticket used or expired. Check the turn count before resending.\"}" :
                "{\"error\":\"invalid chat ticket\"}");
            return;
        }

        chat_reply reply;
        char *buf = malloc(6 * MAX_ANSWER_BYTES + 1024 + STREAM_OVERHEAD);
        if (!buf) {
            http_json(client_fd, 503, "{\"error\":\"out of memory\"}");
            return;
        }
        http_stream s = {.fd = client_fd, .keep = keep, .line = buf + STREAM_HEADROOM};
        int rc = streaming ? chat_stream(&chat, message, &reply, stream_delta, &s) :
                             chat_turn(&chat, message, &reply, NULL);
        char *json = s.line;
        if (rc) {
            if (s.started) {
                snprintf(json, 512, "{\"type\":\"error\",\"status\":%d,\"error\":\"%s\",\"stored\":false}",
                         rc, chat_error(rc));
                *reuse = !stream_line(&s, 1) && keep;
            } else {
                snprintf(json, 512, "{\"error\":\"%s\",\"stored\":false}", chat_error(rc));
                http_json(client_fd, rc, json);
            }
        } else {
            if (streaming) {
                static const char prefix[] = "{\"type\":\"done\",\"result\":";
                memcpy(json, prefix, sizeof(prefix) - 1);
                json += sizeof(prefix) - 1;
            }
            char chunks[13 * RAG_TOP_K], history[13 * MAX_HISTORY];
            json_ids(chunks, reply.passage_ids, reply.passages);
            json_ids(history, reply.history, reply.history_count);
            char evidence[256] = "";
            if (rag_cfg.evidence) chat_evidence(&chat, &reply, evidence);
            if (chat.verify) chat_verification(&chat, &reply, evidence);
            if (reply.departure) snprintf(evidence, sizeof(evidence), "\"%s\"", reply.departure);
            int start = snprintf(json, 1024,
                "{\"turn\":%u,\"stored\":%s,\"finish_reason\":\"%s\","
                "\"passages\":%d,\"history_turns\":%d,\"prompt_tokens\":%d,"
                "\"passage_ids\":[%s],\"history_ids\":[%s]%s%s,\"response\":\"",
                memory.db.node_count, chat.memory ? "true" : "false",
                reply.abstained ? "abstain" : "stop",
                reply.passages, reply.history_count, reply.prompt_tokens, chunks, history,
                chat.verify ? ",\"verification\":" : rag_cfg.evidence ? ",\"evidence\":" :
                reply.departure ? ",\"departure\":" : "", evidence);
            api_json_escape(reply.text, json + start);
            strcat(json + start, streaming ? "\"}}" : "\"}");
            if (streaming) *reuse = !stream_line(&s, 1) && keep;
            else *reuse = http_respond(client_fd, 200, "application/json", json, (int)strlen(json), keep);
        }
        free(buf);
        return;
    }

    /* POST /api/rag */
    if (strcmp(method, "POST") == 0 && strcmp(path, "/api/rag") == 0) {
        api_json_field field = {.name = "enabled"};
        int error = api_json_read(body, &field, 1);
        if (error || !field.present) {
            http_body_error(client_fd, error ? error : 400);
            return;
        }
        rag_cfg.enabled = field.boolean;
        if (!rag_cfg.enabled) rag_stop(&rag_cfg);
        rag_cfg.n_chunks = rag_cfg.enabled ? rag_count_locked(rag_cfg.index_dir, LOCK_NB) : 0;
        if (rag_cfg.n_chunks == RAG_INDEX_BUSY) {
            http_json(client_fd, 503, "{\"error\":\"index busy\",\"rag\":true,\"rag_status\":\"busy\"}");
            return;
        }
        if (rag_cfg.enabled && rag_cfg.n_chunks <= 0) {
            http_json(client_fd, 503, "{\"error\":\"index empty or invalid\",\"rag\":true}");
            return;
        }
        snprintf(json_buf, sizeof(json_buf),
            "{\"rag\":%s,\"rag_chunks\":%d}",
            rag_cfg.enabled ? "true" : "false", rag_cfg.n_chunks < 0 ? 0 : rag_cfg.n_chunks);
        http_json(client_fd, 200, json_buf);
        return;
    }

    /* POST /api/ingest */
    if (strcmp(method, "POST") == 0 && strcmp(path, "/api/ingest") == 0) {
        char file_path[PATH_MAX], text_buf[MAX_USER_BYTES + 1];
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
        /* Both the writer and the subsequent manifest read can wait for
         * an external writer. Publish their result together after the wait. */
        pthread_mutex_unlock(&g_session_mutex);
        int chunks = !status && !rag_ingest(&rag_cfg, snapshot) ? rag_load_manifest(&rag_cfg) : -1;
        pthread_mutex_lock(&g_session_mutex);
        unlink(snapshot);
        rmdir(dir);
        if (status) {
            http_json(client_fd, status,
                      "{\"error\":\"ingest requires text or a regular file under the ingest root\"}");
            return;
        }
        if (chunks > 0) {
            rag_cfg.n_chunks = chunks;
            rag_cfg.enabled = 1;
            rag_cfg.failed = 0;
            rag_prefetch_model(chat.model_path);
            snprintf(json_buf, sizeof(json_buf), "{\"success\":true,\"chunks\":%d}", rag_cfg.n_chunks);
            http_json(client_fd, 200, json_buf);
        } else {
            http_json(client_fd, 500, "{\"success\":false,\"error\":\"ingestion failed; check index, model and input\"}");
        }
        return;
    }

    /* POST /api/save or /api/load */
    if (!strcmp(method, "POST") && (!strcmp(path, "/api/save") || !strcmp(path, "/api/load"))) {
        int load = !strcmp(path, "/api/load");
        api_json_field confirm = {.name = "confirm"};
        int error = api_json_read(body, &confirm, load ? 1 : 0);
        if (error || (confirm.present && !confirm.boolean)) {
            http_body_error(client_fd, error ? error : 400);
            return;
        }
        if (!memory.path) {
            http_json(client_fd, 400, "{\"error\":\"working memory and a session file are required\"}");
            return;
        }
        if (load && memory.dirty && !confirm.boolean) {
            http_json(client_fd, 409, "{\"success\":false,\"error\":\"unsaved changes; save first or set confirm to true\"}");
            return;
        }
        int result = load ? session_load(&memory) : session_save(&memory);
        if (load && !result) tickets = (chat_tickets){0};
        int code = !result ? 200 : result == SESSION_CONFLICT ? 409 : result == SESSION_MISSING ? 404 : 500;
        if (result)
            snprintf(json_buf, sizeof(json_buf), "{\"success\":false,\"turns\":%u,\"error\":\"%s\"}",
                     memory.db.node_count, result == SESSION_CONFLICT ? "session changed on disk" :
                     result == SESSION_MISSING ? "session missing" : "session I/O or validation failed");
        else
            snprintf(json_buf, sizeof(json_buf), "{\"success\":true,\"turns\":%u}", memory.db.node_count);
        http_json(client_fd, code, json_buf);
        return;
    }

    /* 404 */
    http_json(client_fd, 404, "{\"error\":\"not found\"}");
}

/* ---------- Connection workers ---------- */

typedef struct {
    int fd;
} conn_t;

static pthread_mutex_t g_conn_mutex  = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_conn_idle = PTHREAD_COND_INITIALIZER;
static int g_active_conns = 0, g_persistent = 0;
#define MAX_CONNS 16
#define REQUEST_TIMEOUT_MS 10000
#define MAX_REQUESTS 32
#define IDLE_TIMEOUT_MS 5000

/* Snapshot session state and copy the ticket under the same lock used to
 * consume it. The index path is fixed at startup. Inspecting the directory
 * and writing the response must not hold up inference or session saves. */
static int serve_status(int fd, int want_ticket, int keep) {
    char extra[64] = "", json[512];
    pthread_mutex_lock(&g_session_mutex);
    unsigned turns = memory.db.node_count;
    int dirty = memory.dirty, has_memory = chat.memory != NULL;
    int enabled = rag_cfg.enabled, failed = rag_cfg.failed;
    if (want_ticket) {
        const char *ticket = issue_ticket(&tickets);
        if (ticket) snprintf(extra, sizeof(extra), ",\"ticket\":\"%s\"", ticket);
    }
    pthread_mutex_unlock(&g_session_mutex);
    if (want_ticket && !*extra) {
        http_json(fd, 503, "{\"error\":\"chat ticket unavailable\"}");
        return 0;
    }

    int count = enabled ? rag_count_locked(rag_cfg.index_dir, LOCK_NB) : 0;
    const char *status = !enabled ? "disabled" : count == RAG_INDEX_BUSY ? "busy" :
                         count < 0 || failed ? "failed" : !count ? "empty" : "enabled";
    snprintf(json, sizeof(json),
        "{\"turns\":%u,\"rag_chunks\":%d,\"rag\":%s,\"memory\":%s,"
        "\"dirty\":%s,\"rag_status\":\"%s\"%s}",
        turns, count < 0 ? 0 : count, enabled ? "true" : "false",
        has_memory ? "true" : "false", dirty ? "true" : "false", status, extra);
    return http_respond(fd, 200, "application/json", json, (int)strlen(json), keep);
}

typedef struct {
    char *method, *path, *body;
    const char *host, *origin, *authorization, *connection;
    size_t body_len;
    int keep;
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
        else if (strcasecmp(line, "Connection") == 0) slot = &req->connection;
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
    req->keep = !strcmp(version, "HTTP/1.1") && req->connection &&
                !strcasecmp(req->connection, "keep-alive") &&
                (have_length || !strcmp(req->method, "GET"));
    return req->host ? 0 : 400;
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
            if (have != expected) req->keep = 0;  /* No pipelining. */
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

static int serve_request(int fd, char *buf, int *reserved, int more) {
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
        http_respond(fd, 200, "text/html; charset=utf-8", WEB_UI, (int)strlen(WEB_UI), 0);
    } else if (!request_is_authorized(req.authorization)) {
        http_json(fd, 401, "{\"error\":\"unauthorized\"}");
    } else {
        /* Leave at least half the connection slots for new clients. */
        if (req.keep && more && !*reserved) {
            pthread_mutex_lock(&g_conn_mutex);
            if (g_persistent < MAX_CONNS / 2) {
                ++g_persistent;
                *reserved = 1;
            }
            pthread_mutex_unlock(&g_conn_mutex);
        }
        int reuse = req.keep && more && *reserved;
        int want_ticket = !strcmp(req.path, "/api/status?ticket=1");
        if (!strcmp(req.method, "GET") && (want_ticket || !strcmp(req.path, "/api/status")))
            return serve_status(fd, want_ticket, reuse);
        int save = !strcmp(req.method, "POST") && !strcmp(req.path, "/api/save");
        if (!save) pthread_mutex_lock(&g_infer_mutex);
        pthread_mutex_lock(&g_session_mutex);
        handle_request(fd, req.method, req.path, req.body, &reuse);
        pthread_mutex_unlock(&g_session_mutex);
        if (!save) pthread_mutex_unlock(&g_infer_mutex);
        return reuse;
    }
    return 0;
}

/* Idle connections never own the inference lock or delay a clean shutdown
 * for the full keep-alive timeout. Recheck auth and framing on every request. */
static int next_request(int fd) {
    struct pollfd input = {fd, POLLIN, 0};
    for (int i = 0; g_running && i < IDLE_TIMEOUT_MS / 250; ++i) {
        int ready = poll(&input, 1, 250);
        if (ready > 0) {
            char byte;
            return g_running && (input.revents & POLLIN) && recv(fd, &byte, 1, MSG_PEEK) == 1;
        }
        if (ready < 0 && errno != EINTR) break;
    }
    return 0;
}

static void *conn_worker(void *arg) {
    conn_t *conn = arg;
    int fd = conn->fd;
    free(conn);
    int reserved = 0;
    char *buf = malloc(HTTP_BUF_SIZE);
    for (int n = 1; n <= MAX_REQUESTS; ++n) {
        if (!serve_request(fd, buf, &reserved, n < MAX_REQUESTS && g_running) || !next_request(fd)) break;
    }
    free(buf);
    close(fd);
    pthread_mutex_lock(&g_conn_mutex);
    g_persistent -= reserved;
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
            "  -p PORT      HTTP port (default: %d)\n"
            "  --host HOST  IPv4 bind address (default: 127.0.0.1)\n"
            "  --token T    API bearer token (or set MOLTAR_TOKEN)\n"
            "  --ingest-root DIR  only ingest regular files under DIR (default: %s/ingest)\n"
            "  --rag-index DIR  knowledge index directory\n"
            "  --answer-notes  add experimental name history to default count notes\n"
            "  --no-answer-notes  disable both; keep basic arithmetic hints\n"
            "  --no-departure-recovery  use ordinary generation for bus times\n"
            "  --evidence shadow|filter|guarded  experimental document support for quantities\n"
            "  --verify shadow|strict  observe or enforce bounded source checks after generation\n"
            "  --temp F     temperature (default: 0, greedy)\n"
            "  --top-k N    top-k sampling (default: 40)\n"
            "  --top-p F    top-p sampling (default: 0.9)\n"
            "  --rag        require retrieval even for an empty index\n"
            "  --no-rag     skip automatic retrieval at startup\n"
            "  --rag-per-query  release the native encoder after each query\n"
            "  --session F  session file for persistence\n"
            "  --no-memory  disable working memory\n",
            DEFAULT_PORT, rag_base());
        return 1;
    }

    chat = (chat_t){.model_path = argv[1], .memory = &memory, .rag = &rag_cfg};
    int n_threads = 2, n_ctx = 3072, port = DEFAULT_PORT;
    float temp = DEFAULT_TEMPERATURE;
    int top_k = 40;
    float top_p = 0.9f;
    const char *session_path = NULL;

    const char *host = "127.0.0.1";
    const char *ingest_root = NULL;
    g_token = getenv("MOLTAR_TOKEN");
    if (!g_token) g_token = "";

    if (rag_config_init(&rag_cfg)) return 1;
    rag_cfg.search_wait = search_wait;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) n_threads = chat_integer(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) n_ctx = chat_integer(argv[++i]);
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) port = chat_integer(argv[++i]);
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc)
            host = argv[++i];
        else if (strcmp(argv[i], "--token") == 0 && i + 1 < argc)
            g_token = argv[++i];
        else if (strcmp(argv[i], "--ingest-root") == 0 && i + 1 < argc)
            ingest_root = argv[++i];
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = chat_real(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = chat_integer(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = chat_real(argv[++i]);
        else if (strcmp(argv[i], "--rag") == 0) rag_cfg.enabled = 1;
        else if (strcmp(argv[i], "--no-rag") == 0) rag_cfg.enabled = 0;
        else if (strcmp(argv[i], "--rag-per-query") == 0) rag_cfg.per_query = 1;
        else if (!strcmp(argv[i], "--answer-notes")) chat.answer_notes = NOTES_ALL;
        else if (!strcmp(argv[i], "--no-answer-notes")) chat.answer_notes = NOTES_OFF;
        else if (!strcmp(argv[i], "--no-departure-recovery")) chat.no_departure_recovery = 1;
        else if (!strcmp(argv[i], "--verify") && i + 1 < argc) {
            if (verify_parse(argv[++i], &chat.verify)) {
                fprintf(stderr, "Expected --verify shadow or strict\n");
                return 1;
            }
        } else if (!strcmp(argv[i], "--evidence") && i + 1 < argc) {
            if (parse_evidence(argv[++i], &rag_cfg.evidence)) {
                fprintf(stderr, "Expected --evidence shadow, filter or guarded\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--session") == 0 && i + 1 < argc && *argv[i+1]) session_path = argv[++i];
        else if (strcmp(argv[i], "--no-memory") == 0) chat.memory = NULL;
        else if (strcmp(argv[i], "--rag-index") == 0 && i + 1 < argc && *argv[i+1]) {
            if (snprintf(rag_cfg.index_dir, sizeof(rag_cfg.index_dir), "%s", argv[++i]) >=
                (int)sizeof(rag_cfg.index_dir)) {
                fprintf(stderr, "[server] RAG index path is too long\n");
                return 1;
            }
        }
        else { fprintf(stderr, "Unknown option: %s\n", argv[i]); return 1; }
    }

    if (port <= 0 || port > 65535) {
        fprintf(stderr, "[server] ERROR: invalid port %d\n", port);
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

    char default_root[PATH_MAX];
    snprintf(default_root, sizeof(default_root), "%s/ingest", rag_base());
    const char *root = ingest_root ? ingest_root : default_root;
    if (realpath(root, g_ingest_root))
        g_ingest_fd = open(g_ingest_root, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (ingest_root && g_ingest_fd < 0) {
        fprintf(stderr, "[server] cannot open ingest root '%s'\n", ingest_root);
        return 1;
    }

    rag_start(&rag_cfg);
    session_init(&memory, chat.memory ? session_path : NULL);
    if (memory.path && session_load(&memory) == SESSION_INVALID) {
        fprintf(stderr, "[server] Cannot read session %s\n", session_path);
        return 1;
    }
    if (chat_init(&chat, n_ctx, n_threads, temp, top_k, top_p)) {
        session_destroy(&memory);
        return 1;
    }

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
            chat.memory ? "ON" : "OFF", rag_cfg.enabled ? "ON" : "OFF", n_threads, temp);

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
        /* Small, time-sensitive records must not wait for a delayed ACK. */
        (void)setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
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
    if (session_finish(&memory)) exit_status = 1;
    if (g_ingest_fd >= 0) close(g_ingest_fd);
    chat_close(&chat);

    return exit_status;
}
