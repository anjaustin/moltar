#ifndef LCVDB_INTERNAL_H
#define LCVDB_INTERNAL_H

#include "lcvdb.h"

static inline int lcvdb_state_valid(const lcvdb_t *db) {
    if (!db || !db->topo_array || !db->vec_array ||
        db->max_nodes > LCVDB_MAX_NODES || db->node_count > db->max_nodes)
        return 0;
    return db->node_count == 0 ? db->entry_point == LCVDB_INVALID_ID :
                                 db->entry_point < db->node_count;
}

static inline unsigned int lcvdb_neighbor_limit(const lcvdb_topo_t *node) {
    return node->neighbor_count < LCVDB_M ? node->neighbor_count : LCVDB_M;
}

/* Walk the single adjacency graph until no edge improves the score. */
static inline uint16_t lcvdb_greedy_start(const lcvdb_t *db, const int8_t *query,
        uint32_t count, int skip_deleted, int32_t (*dot)(const int8_t *, const int8_t *)) {
    uint16_t current = db->entry_point;
    int32_t best = dot(query, db->vec_array[current].vector);
    for (;;) {
        const lcvdb_topo_t *node = &db->topo_array[current];
        uint16_t next = current;
        unsigned int neighbors = lcvdb_neighbor_limit(node);
        for (unsigned int i = 0; i < neighbors; i++) {
            uint16_t id = node->neighbors[i];
            if (id >= count || id == current ||
                (skip_deleted && (db->topo_array[id].flags & LCVDB_FLAG_DELETED))) continue;
            int32_t score = dot(query, db->vec_array[id].vector);
            if (score > best) {
                best = score;
                next = id;
            }
        }
        if (next == current) return current;
        current = next;
    }
}

#endif
