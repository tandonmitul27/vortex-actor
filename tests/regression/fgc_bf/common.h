#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>
#include "../fgc_common/fgc_actor_args.h"

// Breadth-first search (HClib bfs_custom.c, the Graph500 BFS selector): every
// actor owns R vertices of an undirected Erdos-Renyi graph (global vertex v is
// actor v % N's local vertex v / N). Level by level, one finish scope each: an
// actor sends a VISIT with the target's local index and its own vertex's
// local index to the owner of every neighbor of every vertex in its frontier;
// the owner's handler, if the target is not yet visited, marks it, records
// the sender's vertex as its parent and queues it for the next frontier.
// After each level the actors add up the next frontier's size (HClib's
// aml_long_allsum) behind a global barrier; an empty frontier ends the search.
//
// config 0: non-actor reference, level-synchronous: a frontier vertex claims
//           each unvisited neighbor's parent with compare-and-swap and queues
//           it at the owner with an atomic slot claim; a global barrier ends a
//           level.
// config 1: the actor runtime (fgc_actor.h), one epoch per level.
enum { CFG_NON_ACTOR = 0, CFG_ACTOR = 1, CFG_COUNT };
enum { MB_VISIT = 0, NUM_MB = 1 };

#define BF_UNVISITED 0xFFFFFFFFu

typedef struct {
  uint32_t vloc;   // the target's local index at its owner
  uint32_t vfrom;  // the sender's frontier vertex, local to the sender
} bf_pkt_t;

typedef struct {
  uint32_t config;
  uint32_t num_actors;    // N
  uint32_t rows;          // R vertices per actor
  uint32_t num_cores;     // global barrier participants
  uint32_t root;          // global id of the search's root
  uint32_t max_levels;    // levels the runtime and the level sums were allocated for
  uint64_t offsets_addr;  // uint32_t[N * R + 1], by storage index owner * R + local
  uint64_t cols_addr;     // uint32_t[nnz], global vertex ids
  uint64_t pred_addr;     // uint32_t[N * R]: out, each vertex's parent (BF_UNVISITED if not reached)
  uint64_t visited_addr;  // uint32_t[N * W]: each actor's visited bitmap, W = (R + 31) / 32
  uint64_t queue_addr;    // uint32_t[2][N * R]: each actor's frontier and next frontier
  uint64_t qcnt_addr;     // uint32_t[2][N]: config 0's next-frontier sizes
  uint64_t level_addr;    // uint32_t[max_levels]: each level's next-frontier size
  uint64_t time_addr;     // uint64_t[cores][2]: each core's start and end cycle
  fgc_rt_args_t rt;
} kernel_arg_t;

#endif
