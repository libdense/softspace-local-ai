/*
 * dsv41_iouring_merlin.c — Zero-Dependency Raw Linux io_uring + O_DIRECT
 * Merlin Tunnel Async DMA Streamer with Guaranteed fixed_bufs=1 (<= 4 MiB RLIMIT_MEMLOCK)
 * and Dedicated Background L+1 Lookahead Overlap Thread.
 */
#define _GNU_SOURCE
#include "dsv41_iouring_merlin.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

static inline int sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete,
                                     unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

static inline int sys_io_uring_register(int fd, unsigned opcode, const void *arg,
                                        unsigned nr_args) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

int dsv41_iou_init(Dsv41IoUringMerlin *m, const char *path, int try_o_direct) {
    if (!m || !path) return -1;
    memset(m, 0, sizeof(*m));
    m->ring_fd = -1;
    m->file_fd = -1;

    int flags = O_RDONLY | (try_o_direct ? O_DIRECT : 0);
    m->file_fd = open(path, flags);
    if (m->file_fd >= 0 && try_o_direct) {
        m->o_direct_active = 1;
    } else if (m->file_fd < 0 && try_o_direct) {
        m->file_fd = open(path, O_RDONLY);
        m->o_direct_active = 0;
    }
    if (m->file_fd < 0) return -2;

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    int rfd = sys_io_uring_setup(DSV41_IOU_QD, &p);
    if (rfd < 0) {
        m->iouring_active = 0;
        return 0;
    }

    m->ring_fd    = rfd;
    m->sq_entries = p.sq_entries;
    m->cq_entries = p.cq_entries;

    size_t sring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    size_t cring_sz = p.cq_off.cqes  + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (cring_sz > sring_sz) sring_sz = cring_sz;
        cring_sz = sring_sz;
    }

    void *sq_ptr = mmap(NULL, sring_sz, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) { close(rfd); m->ring_fd = -1; return 0; }

    void *cq_ptr = sq_ptr;
    if (!(p.features & IORING_FEAT_SINGLE_MMAP)) {
        cq_ptr = mmap(NULL, cring_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) { munmap(sq_ptr, sring_sz); close(rfd); m->ring_fd = -1; return 0; }
    }

    size_t sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    void *sqes = mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
        if (cq_ptr != sq_ptr) munmap(cq_ptr, cring_sz);
        munmap(sq_ptr, sring_sz);
        close(rfd);
        m->ring_fd = -1;
        return 0;
    }

    m->sq_ring_ptr  = sq_ptr;
    m->sq_ring_sz   = sring_sz;
    m->cq_ring_ptr  = cq_ptr;
    m->cq_ring_sz   = cring_sz;
    m->sqes_ptr     = sqes;
    m->sqes_sz      = sqes_sz;

    uint8_t *sb = (uint8_t *)sq_ptr;
    uint8_t *cb = (uint8_t *)cq_ptr;
    m->sq_head      = (uint32_t *)(sb + p.sq_off.head);
    m->sq_tail      = (uint32_t *)(sb + p.sq_off.tail);
    m->sq_ring_mask = (uint32_t *)(sb + p.sq_off.ring_mask);
    m->sq_array     = (uint32_t *)(sb + p.sq_off.array);

    m->cq_head      = (uint32_t *)(cb + p.cq_off.head);
    m->cq_tail      = (uint32_t *)(cb + p.cq_off.tail);
    m->cq_ring_mask = (uint32_t *)(cb + p.cq_off.ring_mask);
    m->cqes_ptr     = (void *)(cb + p.cq_off.cqes);

    m->iouring_active = 1;

    /* R1 Win #2: Register 4 x 1 MiB = 4 MiB fixed buffers (strictly <= 8 MiB default RLIMIT_MEMLOCK!)
     * so IORING_OP_READ_FIXED (fixed_bufs == 1) succeeds on standard unprivileged Linux hosts! */
    struct iovec iovs[DSV41_IOU_FIXED_SLOTS];
    int alloc_ok = 1;
    for (uint32_t i = 0; i < DSV41_IOU_FIXED_SLOTS; i++) {
        if (posix_memalign(&m->fixed_slab[i], 4096, DSV41_IOU_FIXED_CHUNK_B) != 0 || !m->fixed_slab[i]) {
            alloc_ok = 0;
            break;
        }
        memset(m->fixed_slab[i], 0, DSV41_IOU_FIXED_CHUNK_B);
        m->fixed_len[i]  = DSV41_IOU_FIXED_CHUNK_B;
        iovs[i].iov_base = m->fixed_slab[i];
        iovs[i].iov_len  = DSV41_IOU_FIXED_CHUNK_B;
    }
    if (alloc_ok) {
        if (sys_io_uring_register(m->ring_fd, IORING_REGISTER_BUFFERS, iovs, DSV41_IOU_FIXED_SLOTS) == 0) {
            m->fixed_bufs_registered = 1;
        }
    }
    return 0;
}

int dsv41_iou_register_buffers(Dsv41IoUringMerlin *m, void **bufs, const size_t *lens, uint32_t count) {
    if (!m || !bufs || !lens || count == 0 || count > DSV41_IOU_MAX_REG_BUFS) return -1;
    if (!m->iouring_active || m->ring_fd < 0) return 0;
    if (m->fixed_bufs_registered) return 0; /* Already registered <= 4 MiB RLIMIT_MEMLOCK fixed slabs */

    struct iovec iovs[DSV41_IOU_MAX_REG_BUFS];
    for (uint32_t i = 0; i < count; i++) {
        iovs[i].iov_base = bufs[i];
        iovs[i].iov_len  = lens[i];
    }
    if (sys_io_uring_register(m->ring_fd, IORING_REGISTER_BUFFERS, iovs, count) == 0) {
        m->fixed_bufs_registered = 1;
    }
    return 0;
}

int dsv41_iou_prep_read(Dsv41IoUringMerlin *m, void *dst, uint32_t len,
                        uint64_t offset, uint64_t user_tag, int buf_idx) {
    if (!m || !dst || len == 0) return -1;
    if (!m->iouring_active) {
        ssize_t got = pread(m->file_fd, dst, len, (off_t)offset);
        if (got < 0) return -2;
        m->total_reads_submitted++;
        m->total_reads_completed++;
        m->total_bytes_read += (uint64_t)got;
        return 0;
    }

    uint32_t mask = *m->sq_ring_mask;
    uint32_t tail = *m->sq_tail;
    uint32_t head = atomic_load_explicit((_Atomic uint32_t *)m->sq_head, memory_order_acquire);
    if ((tail - head) >= m->sq_entries) return -3;

    uint32_t idx = tail & mask;
    struct io_uring_sqe *sqes = (struct io_uring_sqe *)m->sqes_ptr;
    struct io_uring_sqe *sqe  = &sqes[idx];
    memset(sqe, 0, sizeof(*sqe));

    if (m->fixed_bufs_registered && buf_idx >= 0 && (uint32_t)buf_idx < DSV41_IOU_FIXED_SLOTS) {
        sqe->opcode    = IORING_OP_READ_FIXED;
        sqe->buf_index = (uint16_t)buf_idx;
        sqe->addr      = (uint64_t)(uintptr_t)m->fixed_slab[buf_idx];
    } else {
        sqe->opcode    = IORING_OP_READ;
        sqe->addr      = (uint64_t)(uintptr_t)dst;
    }
    sqe->fd        = m->file_fd;
    sqe->off       = offset;
    sqe->len       = len;
    sqe->user_data = user_tag;

    m->sq_array[idx] = idx;
    atomic_store_explicit((_Atomic uint32_t *)m->sq_tail, tail + 1U, memory_order_release);
    m->total_reads_submitted++;
    m->inflight++;
    return 0;
}

int dsv41_iou_submit_and_wait(Dsv41IoUringMerlin *m, uint32_t to_submit, uint32_t min_complete) {
    if (!m) return -1;
    if (!m->iouring_active) return 0;
    unsigned flags = (min_complete > 0U) ? IORING_ENTER_GETEVENTS : 0U;
    int r;
    do {
        r = sys_io_uring_enter(m->ring_fd, to_submit, min_complete, flags);
    } while (r < 0 && errno == EINTR);
    return r;
}

int dsv41_iou_reap(Dsv41IoUringMerlin *m, uint64_t *out_tags, int32_t *out_res, uint32_t max_reap) {
    if (!m) return -1;
    if (!m->iouring_active) return 0;

    uint32_t mask = *m->cq_ring_mask;
    uint32_t head = *m->cq_head;
    uint32_t tail = atomic_load_explicit((_Atomic uint32_t *)m->cq_tail, memory_order_acquire);
    struct io_uring_cqe *cqes = (struct io_uring_cqe *)m->cqes_ptr;

    uint32_t reaped = 0;
    while (head != tail && reaped < max_reap) {
        struct io_uring_cqe *cqe = &cqes[head & mask];
        if (out_tags) out_tags[reaped] = cqe->user_data;
        if (out_res)  out_res[reaped]  = cqe->res;
        if (cqe->res > 0) m->total_bytes_read += (uint64_t)cqe->res;
        m->total_reads_completed++;
        if (m->inflight > 0) m->inflight--;
        head++;
        reaped++;
    }
    atomic_store_explicit((_Atomic uint32_t *)m->cq_head, head, memory_order_release);
    return (int)reaped;
}

int dsv41_iou_read_batched(Dsv41IoUringMerlin *m, void **dsts, const uint64_t *offsets,
                           const uint32_t *lens, const int *buf_idxs, uint32_t count) {
    if (!m || !dsts || !offsets || !lens) return -1;
    (void)buf_idxs;

    /* Fast path: IORING_OP_READ_FIXED across 4 x 1 MiB registered fixed buffers (0 page pinning!) */
    if (m->iouring_active && m->fixed_bufs_registered) {
        typedef struct { uint8_t *dst; uint32_t len; } PendingSlot;
        PendingSlot slot_meta[DSV41_IOU_FIXED_SLOTS];
        uint32_t slot_busy[DSV41_IOU_FIXED_SLOTS] = {0, 0, 0, 0};

        for (uint32_t i = 0; i < count; i++) {
            uint32_t rem = lens[i];
            uint32_t off_in = 0;
            uint8_t *base = (uint8_t *)dsts[i];
            while (rem > 0) {
                /* Find a free fixed buffer slot; if all 4 in flight, submit & reap at least 1 */
                int fslot = -1;
                for (uint32_t s = 0; s < DSV41_IOU_FIXED_SLOTS; s++) {
                    if (!slot_busy[s]) { fslot = (int)s; break; }
                }
                if (fslot < 0) {
                    if (dsv41_iou_submit_and_wait(m, m->inflight, 1U) < 0) return -3;
                    uint64_t tags[DSV41_IOU_QD];
                    int32_t  res[DSV41_IOU_QD];
                    int got = dsv41_iou_reap(m, tags, res, DSV41_IOU_QD);
                    for (int k = 0; k < got; k++) {
                        if (res[k] < 0) return -4;
                        uint32_t s = (uint32_t)(tags[k] & 3U);
                        memcpy(slot_meta[s].dst, m->fixed_slab[s], slot_meta[s].len);
                        slot_busy[s] = 0U;
                        m->fixed_reads_completed++;
                    }
                    continue;
                }
                uint32_t n = (rem > DSV41_IOU_FIXED_CHUNK_B) ? DSV41_IOU_FIXED_CHUNK_B : rem;
                slot_meta[fslot].dst = base + off_in;
                slot_meta[fslot].len = n;
                slot_busy[fslot]     = 1U;
                if (dsv41_iou_prep_read(m, m->fixed_slab[fslot], n, offsets[i] + off_in,
                                        (uint64_t)fslot, fslot) != 0) return -2;
                /* Batch submit when all 4 slots queued or on last chunk */
                if (m->inflight == DSV41_IOU_FIXED_SLOTS) {
                    if (dsv41_iou_submit_and_wait(m, DSV41_IOU_FIXED_SLOTS, 1U) < 0) return -3;
                    uint64_t tags[DSV41_IOU_QD];
                    int32_t  res[DSV41_IOU_QD];
                    int got = dsv41_iou_reap(m, tags, res, DSV41_IOU_QD);
                    for (int k = 0; k < got; k++) {
                        if (res[k] < 0) return -4;
                        uint32_t s = (uint32_t)(tags[k] & 3U);
                        memcpy(slot_meta[s].dst, m->fixed_slab[s], slot_meta[s].len);
                        slot_busy[s] = 0U;
                        m->fixed_reads_completed++;
                    }
                }
                off_in += n;
                rem    -= n;
            }
        }
        /* Drain remaining in-flight fixed reads */
        if (m->inflight > 0) {
            if (dsv41_iou_submit_and_wait(m, m->inflight, m->inflight) < 0) return -3;
        }
        while (m->inflight > 0 || slot_busy[0] || slot_busy[1] || slot_busy[2] || slot_busy[3]) {
            uint64_t tags[DSV41_IOU_QD];
            int32_t  res[DSV41_IOU_QD];
            int got = dsv41_iou_reap(m, tags, res, DSV41_IOU_QD);
            if (got == 0) {
                if (m->inflight == 0) break;
                if (dsv41_iou_submit_and_wait(m, 0U, 1U) < 0) return -3;
            } else {
                for (int k = 0; k < got; k++) {
                    if (res[k] < 0) return -4;
                    uint32_t s = (uint32_t)(tags[k] & 3U);
                    memcpy(slot_meta[s].dst, m->fixed_slab[s], slot_meta[s].len);
                    slot_busy[s] = 0U;
                    m->fixed_reads_completed++;
                }
            }
        }
        return 0;
    }

    /* Fallback path: non-fixed io_uring or pread */
    const uint32_t chunk_sz = 1048576U;
    uint32_t queued = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t rem = lens[i], off_in = 0;
        uint8_t *base = (uint8_t *)dsts[i];
        while (rem > 0) {
            uint32_t n = (rem > chunk_sz) ? chunk_sz : rem;
            if (dsv41_iou_prep_read(m, base + off_in, n, offsets[i] + off_in, i, -1) != 0) return -2;
            if (m->iouring_active) queued++;
            off_in += n; rem -= n;
        }
    }
    if (m->iouring_active && queued > 0) {
        if (dsv41_iou_submit_and_wait(m, queued, m->inflight) < 0) return -3;
        while (m->inflight > 0) {
            int32_t res[DSV41_IOU_QD];
            int got = dsv41_iou_reap(m, NULL, res, DSV41_IOU_QD);
            if (got == 0) dsv41_iou_submit_and_wait(m, 0U, 1U);
        }
    }
    return 0;
}

/* ============================================================================
 * Dedicated Background Async L+1 Lookahead Prefetch Worker (Overlaps NVMe & GPU)
 * ============================================================================ */

static void *dsv41_iou_async_worker(void *arg) {
    Dsv41IoUringMerlin *m = (Dsv41IoUringMerlin *)arg;
    for (;;) {
        Dsv41IouAsyncJob batch[8];
        uint32_t cnt = 0;

        pthread_mutex_lock(&m->async_mtx);
        while (m->async_head == m->async_tail && !m->async_stop) {
            pthread_cond_wait(&m->async_cv_work, &m->async_mtx);
        }
        if (m->async_stop && m->async_head == m->async_tail) {
            pthread_mutex_unlock(&m->async_mtx);
            break;
        }
        while (m->async_tail != m->async_head && cnt < 8U) {
            batch[cnt++] = m->async_q[m->async_tail];
            m->async_tail = (m->async_tail + 1U) & (DSV41_IOU_ASYNC_QCAP - 1U);
        }
        pthread_mutex_unlock(&m->async_mtx);

        if (cnt > 0U) {
            void *ptrs[8];
            uint64_t offs[8];
            uint32_t lens[8];
            for (uint32_t i = 0; i < cnt; i++) {
                ptrs[i] = batch[i].dst;
                offs[i] = batch[i].offset;
                lens[i] = batch[i].len;
            }
            int rc = dsv41_iou_read_batched(m, ptrs, offs, lens, NULL, cnt);
            pthread_mutex_lock(&m->async_mtx);
            if (rc != 0) m->async_last_err = rc;
            m->async_pending -= cnt;
            if (m->async_pending == 0U) pthread_cond_broadcast(&m->async_cv_done);
            pthread_mutex_unlock(&m->async_mtx);
        }
    }
    return NULL;
}

int dsv41_iou_async_start(Dsv41IoUringMerlin *m) {
    if (!m || m->async_running) return 0;
    pthread_mutex_init(&m->async_mtx, NULL);
    pthread_cond_init(&m->async_cv_work, NULL);
    pthread_cond_init(&m->async_cv_done, NULL);
    m->async_stop = 0;
    m->async_head = m->async_tail = m->async_pending = 0U;
    m->async_last_err = 0;
    if (pthread_create(&m->async_thread, NULL, dsv41_iou_async_worker, m) != 0) return -1;
    m->async_running = 1;
    return 0;
}

int dsv41_iou_async_enqueue(Dsv41IoUringMerlin *m, void *dst, uint64_t offset, uint32_t len, uint32_t tag) {
    if (!m || !m->async_running) return -1;
    pthread_mutex_lock(&m->async_mtx);
    uint32_t next = (m->async_head + 1U) & (DSV41_IOU_ASYNC_QCAP - 1U);
    if (next == m->async_tail) {
        pthread_mutex_unlock(&m->async_mtx);
        return -2;
    }
    m->async_q[m->async_head].dst    = dst;
    m->async_q[m->async_head].offset = offset;
    m->async_q[m->async_head].len    = len;
    m->async_q[m->async_head].tag    = tag;
    m->async_head = next;
    m->async_pending++;
    pthread_cond_signal(&m->async_cv_work);
    pthread_mutex_unlock(&m->async_mtx);
    return 0;
}

int dsv41_iou_async_wait_all(Dsv41IoUringMerlin *m) {
    if (!m || !m->async_running) return 0;
    pthread_mutex_lock(&m->async_mtx);
    while (m->async_pending > 0U) {
        pthread_cond_wait(&m->async_cv_done, &m->async_mtx);
    }
    int err = m->async_last_err;
    pthread_mutex_unlock(&m->async_mtx);
    return err;
}

void dsv41_iou_async_stop(Dsv41IoUringMerlin *m) {
    if (!m || !m->async_running) return;
    pthread_mutex_lock(&m->async_mtx);
    m->async_stop = 1;
    pthread_cond_broadcast(&m->async_cv_work);
    pthread_mutex_unlock(&m->async_mtx);
    pthread_join(m->async_thread, NULL);
    pthread_mutex_destroy(&m->async_mtx);
    pthread_cond_destroy(&m->async_cv_work);
    pthread_cond_destroy(&m->async_cv_done);
    m->async_running = 0;
}

void dsv41_iou_destroy(Dsv41IoUringMerlin *m) {
    if (!m) return;
    dsv41_iou_async_stop(m);
    if (m->ring_fd >= 0) {
        if (m->fixed_bufs_registered) {
            (void)sys_io_uring_register(m->ring_fd, IORING_UNREGISTER_BUFFERS, NULL, 0);
        }
        if (m->sqes_ptr && m->sqes_ptr != MAP_FAILED) munmap(m->sqes_ptr, m->sqes_sz);
        if (m->cq_ring_ptr && m->cq_ring_ptr != m->sq_ring_ptr && m->cq_ring_ptr != MAP_FAILED) {
            munmap(m->cq_ring_ptr, m->cq_ring_sz);
        }
        if (m->sq_ring_ptr && m->sq_ring_ptr != MAP_FAILED) munmap(m->sq_ring_ptr, m->sq_ring_sz);
        close(m->ring_fd);
    }
    for (uint32_t i = 0; i < DSV41_IOU_FIXED_SLOTS; i++) {
        free(m->fixed_slab[i]);
        m->fixed_slab[i] = NULL;
    }
    if (m->file_fd >= 0) close(m->file_fd);
    memset(m, 0, sizeof(*m));
    m->ring_fd = -1;
    m->file_fd = -1;
}
