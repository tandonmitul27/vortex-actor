#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>
#include "../fgc_common/fgc_actor_args.h"

// Transpose matrix (HClib transpose_selector): every actor owns R rows of a
// directed Erdos-Renyi matrix (global row r is actor r % N's local row r / N)
// and, in the transpose, the R columns with the same ids. Two finish scopes:
// 1. count: for every nonzero (y, c) an actor sends c's local index to c's
//    owner, whose handler counts it; each actor then turns its counts into
//    offsets in its slice of the transpose;
// 2. place: for every nonzero an actor sends (y, c) to c's owner, whose
//    handler appends row y to column c.
// The slice of the transpose each actor owns (HClib's init_matrix, a local
// allocation per PE) is given by the host as a base in one shared array.
// Rows within a column come out in arrival order; the host sorts before it
// checks.
//
// config 0: non-actor reference, atomic counts and atomic slot claims; global
//           barriers separate the phases.
// config 1: the actor runtime (fgc_actor.h), one epoch per phase.
enum { CFG_NON_ACTOR = 0, CFG_ACTOR = 1, CFG_COUNT };
enum { MB_TRANS = 0, NUM_MB = 1 };

typedef struct {
  uint32_t row;  // place: the global row id; count: unused
  uint32_t col;  // c's local index at its owner
} tm_pkt_t;

typedef struct {
  uint32_t config;
  uint32_t num_actors;    // N
  uint32_t rows;          // R rows (and columns) per actor
  uint32_t num_cores;     // global barrier participants (non-actor)
  uint64_t offsets_addr;  // uint32_t[N * R + 1], by storage index owner * R + local
  uint64_t cols_addr;     // uint32_t[nnz], global column ids
  uint64_t cnt_addr;      // uint32_t[N * R]: nonzeros per column, by storage index
  uint64_t toff_addr;     // uint32_t[N * (R + 1)]: each actor's column offsets in its slice
  uint64_t wrk_addr;      // uint32_t[N * R]: rows placed per column so far
  uint64_t tbase_addr;    // uint32_t[N]: each actor's slice of trows
  uint64_t trows_addr;    // uint32_t[nnz]: out, the transpose's row ids
  uint64_t time_addr;     // uint64_t[cores][2]: each core's start and end cycle
  fgc_rt_args_t rt;
} kernel_arg_t;

#endif
