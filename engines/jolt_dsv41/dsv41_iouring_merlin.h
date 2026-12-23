#ifndef DSV41_IOURING_MERLIN_H
#define DSV41_IOURING_MERLIN_H

/*
 * dsv41_iouring_merlin.h — Zero-Dependency Pure-C11 Linux io_uring + O_DIRECT
 * Merlin Tunnel Async DMA Streamer (QD=32, Fixed Registered Buffers <= 4 MiB RLIMIT_MEMLOCK,
 * Dedicated Async L+1 Lookahead Prefetch Thread, 0 OS Page Cache).
 *
 * Uses raw <linux/io_uring.h> syscalls directly (requires ZERO liburing-dev install).
 */

#include <stdint.h>
#include <stddef.h>
#include <pthread.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DSV41_IOU_QD            32U
#define DSV41_IOU_MAX_REG_BUFS  16U
#define DSV41_IOU_FIXED_SLOTS   4U
#define DSV41_IOU_FIXED_CHUNK_B (1024U * 1024U) /* 4 x 1 MiB = 4 MiB <= 8 MiB RLIMIT_MEMLOCK! */
#define DSV41_IOU_ASYNC_QCAP    64U

typedef struct {
    void     *dst;
    uint64_t  offset;
    uint32_t  len;
    uint32_t  tag;
} Dsv41IouAsyncJob;

typedef struct {
    int       ring_fd;
    int       file_fd;
    int       o_direct_active;
    int       iouring_active;
    int       fixed_bufs_registered;
    uint32_t  sq_entries;
    uint32_t  cq_entries;

    /* mmap'd io_uring rings */
    void     *sq_ring_ptr;
    size_t    sq_ring_sz;
    void     *cq_ring_ptr;
    size_t    cq_ring_sz;
    void     *sqes_ptr;
    size_t    sqes_sz;

    /* ring field pointers */
    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_ring_mask;
    uint32_t *sq_array;

    uint32_t *cq_head;
    uint32_t *cq_tail;
    uint32_t *cq_ring_mask;
    void     *cqes_ptr;

    /* 4 x 1 MiB pre-registered fixed buffers (guaranteed <= 8 MiB default RLIMIT_MEMLOCK!) */
    void     *fixed_slab[DSV41_IOU_FIXED_SLOTS];
    size_t    fixed_len[DSV41_IOU_FIXED_SLOTS];

    /* Dedicated async L+1 lookahead prefetch worker */
    pthread_t       async_thread;
    pthread_mutex_t async_mtx;
    pthread_cond_t  async_cv_work;
    pthread_cond_t  async_cv_done;
    int             async_running;
    int             async_stop;
    uint32_t        async_head;
    uint32_t        async_tail;
    uint32_t        async_pending;
    int             async_last_err;
    Dsv41IouAsyncJob async_q[DSV41_IOU_ASYNC_QCAP];

    /* telemetry */
    uint64_t  total_reads_submitted;
    uint64_t  total_reads_completed;
    uint64_t  total_bytes_read;
    uint64_t  fixed_reads_completed;
    uint32_t  inflight;
} Dsv41IoUringMerlin;

int  dsv41_iou_init(Dsv41IoUringMerlin *m, const char *path, int try_o_direct);
int  dsv41_iou_register_buffers(Dsv41IoUringMerlin *m, void **bufs, const size_t *lens, uint32_t count);
int  dsv41_iou_prep_read(Dsv41IoUringMerlin *m, void *dst, uint32_t len,
                         uint64_t offset, uint64_t user_tag, int buf_idx);
int  dsv41_iou_submit_and_wait(Dsv41IoUringMerlin *m, uint32_t to_submit, uint32_t min_complete);
int  dsv41_iou_reap(Dsv41IoUringMerlin *m, uint64_t *out_tags, int32_t *out_res, uint32_t max_reap);
int  dsv41_iou_read_batched(Dsv41IoUringMerlin *m, void **dsts, const uint64_t *offsets,
                            const uint32_t *lens, const int *buf_idxs, uint32_t count);

/* Dedicated background async L+1 lookahead prefetch thread API */
int  dsv41_iou_async_start(Dsv41IoUringMerlin *m);
int  dsv41_iou_async_enqueue(Dsv41IoUringMerlin *m, void *dst, uint64_t offset, uint32_t len, uint32_t tag);
int  dsv41_iou_async_wait_all(Dsv41IoUringMerlin *m);
void dsv41_iou_async_stop(Dsv41IoUringMerlin *m);

void dsv41_iou_destroy(Dsv41IoUringMerlin *m);

#ifdef __cplusplus
}
#endif

#endif /* DSV41_IOURING_MERLIN_H */
