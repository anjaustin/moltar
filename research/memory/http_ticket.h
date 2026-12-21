#ifndef MOLTAR_HTTP_TICKET_H
#define MOLTAR_HTTP_TICKET_H

#include <string.h>
#include <sys/random.h>

/* A browser can retransmit a POST before seeing response headers. Keep
 * only outstanding tickets, never messages or answers. The server holds
 * the inference mutex for both issuance and consumption. */
#define CHAT_TICKETS 32
#define CHAT_TICKET_LEN 32
typedef struct {
    char pending[CHAT_TICKETS][CHAT_TICKET_LEN + 1];
    unsigned next;
} chat_tickets;

static inline const char *issue_ticket(chat_tickets *tickets) {
    static const char hex[] = "0123456789abcdef";
    unsigned char bytes[CHAT_TICKET_LEN / 2];
    if (getentropy(bytes, sizeof(bytes)) != 0) return NULL;
    char *ticket = tickets->pending[tickets->next];
    tickets->next = (tickets->next + 1) % CHAT_TICKETS;
    for (size_t i = 0; i < sizeof(bytes); ++i) {
        ticket[2*i] = hex[bytes[i] >> 4];
        ticket[2*i+1] = hex[bytes[i] & 15];
    }
    ticket[CHAT_TICKET_LEN] = '\0';
    return ticket;
}

static inline int take_ticket(chat_tickets *tickets, const char *ticket) {
    if (strlen(ticket) != CHAT_TICKET_LEN || strspn(ticket, "0123456789abcdef") != CHAT_TICKET_LEN)
        return 400;
    for (int i = 0; i < CHAT_TICKETS; ++i) {
        if (!strcmp(tickets->pending[i], ticket)) {
            tickets->pending[i][0] = '\0';
            return 0;
        }
    }
    return 409;
}

#endif
