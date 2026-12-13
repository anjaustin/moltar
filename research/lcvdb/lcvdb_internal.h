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

#endif
