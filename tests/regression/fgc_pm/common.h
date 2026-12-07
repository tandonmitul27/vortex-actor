#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>
#include "../fgc_common/fgc_actor_args.h"

// Permute matrix, column relabeling (HClib permute_selector, its third finish
// scope, "essentially an indexgather"): every actor owns R rows of a directed
// Erdos-Renyi matrix whose rows are already in their permuted places, and
// the column permutation's entries for the R column ids it owns (column c is
// actor c % N's local c / N). For every nonzero an actor sends a REQUEST with
// the nonzero's index and its column's local index to the column's owner,
// whose handler sends a RESPONSE with the column's new id back; the asker's
// handler writes it over the nonzero's column.
//
// The row redistribution (HClib's first two finish scopes) moves updates to
// data and is left to transpose matrix; the host applies the row permutation.
//
// config 0: non-actor reference, one direct load per nonzero.
// config 1: the actor runtime (fgc_actor.h).
enum { CFG_NON_ACTOR = 0, CFG_ACTOR = 1, CFG_COUNT };
enum { MB_REQUEST = 0, MB_RESPONSE = 1, NUM_MB = 2 };

typedef struct {
  uint32_t idx;   // the nonzero's index in cols
  uint32_t val;   // REQUEST: the column's local index at its owner; RESPONSE: its new id
} pm_pkt_t;

typedef struct {
  uint32_t config;
  uint32_t num_actors;    // N
  uint32_t rows;          // R rows (and columns) per actor
  uint32_t pad;
  uint64_t offsets_addr;  // uint32_t[N * R + 1], by storage index owner * R + local
  uint64_t cols_addr;     // uint32_t[nnz]: global column ids, relabeled in place
  uint64_t cperm_addr;    // uint32_t[N * R]: each column's new id, by storage index
  uint64_t time_addr;     // uint64_t[cores][2]: each core's start and end cycle
  fgc_rt_args_t rt;
} kernel_arg_t;

#endif
