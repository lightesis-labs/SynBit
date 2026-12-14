"""Tìm embedding trên card CUDA: nhiều truy vấn, lọc quyền, điểm mới và top-K trong một đường chạy.

Điểm của vector t với truy vấn j = dot(v_t, q_j) + wf / (1 + (now - ts_t) * decay).
Vector thuộc nhóm quyền không được xem bị bỏ qua trước khi đọc (xếp dữ liệu liền nhau
theo nhóm thì mới tiết kiệm được, xem results/fused_rank.md). Số học f32 cộng tuần tự,
không FMA, nên điểm trùng từng bit với `reference_scores`.
"""

import numpy as np

from . import rust_core
from .backends import Runner

BLOCKED = np.float32(-1e30)
GROUP = 64          # số điểm mỗi nhóm khi chọn top-K
MAX_CANDIDATE_GROUPS = 256


def _rank_source(nq):
    lines = ["def rank(t: index, v: f32s, q: f32s, ts: f32s, grp: i32s, ok: i32s, o: f32s,"
             " dim: i32, n: i32, now: f32, decay: f32, wf: f32) -> None:",
             "    if ok[grp[t]] == 0:"]
    lines += [f"        o[{j} * n + t] = -1e30" for j in range(nq)]
    lines += ["        return"]
    lines += [f"    s{j} = 0.0" for j in range(nq)]
    lines += ["    i = 0", "    while i < dim:", "        x = v[i * n + t]"]
    lines += [f"        s{j} += x * q[{j} * dim + i]" for j in range(nq)]
    lines += ["        i += 1", "    fresh = wf / (1.0 + (now - ts[t]) * decay)"]
    lines += [f"    o[{j} * n + t] = s{j} + fresh" for j in range(nq)]
    return "\n".join(lines) + "\n"


GROUP_MAX = f'''def gmax(g: index, sc: f32s, n: i32, groups: i32) -> f32:
    base = (g // groups) * n
    first = (g % groups) * {GROUP}
    last = first + {GROUP}
    if last > n:
        last = n
    m = -3.0e38
    i = first
    while i < last:
        if sc[base + i] > m:
            m = sc[base + i]
        i += 1
    return m
'''

GATHER = f'''def gather(j: index, sc: f32s, gid: i32s, n: i32, per_query: i32) -> f32:
    slot = j // {GROUP}
    g = gid[slot]
    i = g * {GROUP} + j % {GROUP}
    if g < 0:
        return -3.0e38
    if i >= n:
        return -3.0e38
    return sc[(slot // per_query) * n + i]
'''


def reference_scores(colmat, queries, ts, grp, ok, now, decay, wf):
    """Đường chuẩn NumPy, cùng thứ tự cộng với kernel (mỗi truy vấn một hàng)."""
    queries = np.asarray(queries, np.float32)
    out = np.zeros((len(queries), colmat.shape[1]), np.float32)
    for j, q in enumerate(queries):
        for i in range(colmat.shape[0]):
            out[j] += colmat[i] * q[i]
    fresh = np.float32(wf) / (np.float32(1) + (np.float32(now) - ts) * np.float32(decay))
    return np.where(ok[grp] == 0, BLOCKED, out + fresh).astype(np.float32)


def top_k_reference(scores, k):
    """k điểm lớn nhất của một hàng điểm, hòa thì số thứ tự nhỏ trước, bỏ vector bị chặn."""
    order = np.lexsort((np.arange(scores.size), -scores))[:k]
    order = order[scores[order] != BLOCKED]
    return order, scores[order]


class EmbeddingIndex:
    """Vector đặt cột-trước trên card; `search` trả (ids, điểm) cho từng truy vấn."""

    def __init__(self, gpu, vectors, timestamps, groups, max_queries=16, group_count=None):
        vectors = np.asarray(vectors, np.float32)
        if vectors.ndim != 2:
            raise ValueError("vectors phải có dạng [n, dim]")
        self.gpu, self.max_queries = gpu, max_queries
        self.n, self.dim = vectors.shape
        self.ts = np.asarray(timestamps, np.float32)
        self.grp = np.asarray(groups, np.int32)
        if self.ts.shape != (self.n,) or self.grp.shape != (self.n,):
            raise ValueError("timestamps và groups phải có n phần tử")
        if self.grp.size and self.grp.min() < 0:
            raise ValueError("số nhóm không được âm")
        needed = int(self.grp.max()) + 1 if self.n else 1
        self.group_count = needed if group_count is None else group_count
        if self.group_count < needed:
            raise ValueError("group_count nhỏ hơn số nhóm đang dùng")
        self.col = np.ascontiguousarray(vectors.T)
        self.d_col = self._put(self.col)
        self.d_ts = self._put(self.ts)
        self.d_grp = self._put(self.grp)
        self.d_scores = gpu.alloc(4 * max_queries * self.n).zero()
        self.d_dummy = gpu.alloc(4 * self.n).zero()
        self.blocks = -(-self.n // GROUP)
        self.d_gmax = gpu.alloc(4 * max_queries * self.blocks).zero()
        slots = max_queries * MAX_CANDIDATE_GROUPS
        self.d_gid = gpu.alloc(4 * slots).zero()
        self.d_cand = gpu.alloc(4 * slots * GROUP).zero()
        self._rank = {}
        self._gmax = Runner(gpu, rust_core.compile_source(GROUP_MAX))
        self._gather = Runner(gpu, rust_core.compile_source(GATHER))

    def _put(self, array):
        return self.gpu.alloc(array.nbytes).upload(array.view(np.uint32)), array.size

    def close(self):
        for buf in (self.d_col[0], self.d_ts[0], self.d_grp[0], self.d_scores, self.d_dummy,
                    self.d_gmax, self.d_gid, self.d_cand):
            buf.free()

    def _run(self, runner, count, out, scalars, arrays):
        runner.reset_status()
        runner.launch(count, out, scalars, arrays)
        runner.check()

    def scores(self, queries, allowed, now, decay, weight):
        """Điểm đầy đủ [Q, n] (để kiểm tra); vector bị chặn nhận BLOCKED."""
        q, ok = self._prepare(queries, allowed)
        self._score(q, ok, now, decay, weight)
        return self.d_scores.download(len(q) * self.n).view(np.float32).reshape(len(q), self.n)

    def search(self, queries, allowed, now, decay, weight, k):
        """`allowed[g]` khác 0 nếu nhóm g được xem. Trả danh sách (ids, điểm) cho mỗi truy vấn."""
        if k <= 0:
            raise ValueError("k phải dương")
        q, ok = self._prepare(queries, allowed)
        nq = len(q)
        self._score(q, ok, now, decay, weight)
        self._run(self._gmax, nq * self.blocks, self.d_gmax, [self.n, self.blocks],
                  [(self.d_scores, nq * self.n)])
        gmax = self.d_gmax.download(nq * self.blocks).view(np.float32).reshape(nq, self.blocks)
        return self._pick(gmax, k)

    def _prepare(self, queries, allowed):
        q = np.atleast_2d(np.asarray(queries, np.float32))
        if q.shape[1] != self.dim or not 0 < len(q) <= self.max_queries:
            raise ValueError(f"cần 1..{self.max_queries} truy vấn, mỗi truy vấn {self.dim} chiều")
        ok = np.asarray(allowed, np.int32)
        if ok.shape != (self.group_count,):
            raise ValueError(f"allowed phải có {self.group_count} phần tử, mỗi nhóm một")
        return np.ascontiguousarray(q), ok

    def _score(self, q, ok, now, decay, weight):
        nq = len(q)
        if nq not in self._rank:
            self._rank[nq] = Runner(self.gpu, rust_core.compile_source(_rank_source(nq)))
        d_q, d_ok = self._put(q), self._put(ok)
        try:
            self._run(self._rank[nq], self.n, self.d_dummy,
                      [self.dim, self.n, float(now), float(decay), float(weight)],
                      [self.d_col, (d_q[0], q.size), self.d_ts, self.d_grp, (d_ok[0], ok.size),
                       (self.d_scores, nq * self.n)])
        finally:
            d_q[0].free()
            d_ok[0].free()

    def _pick(self, gmax, k):
        """k lớn nhất của mỗi truy vấn. k nhóm khác nhau đều có điểm >= ngưỡng (max nhóm thứ k)
        nên điểm thứ k toàn cục >= ngưỡng: chỉ nhóm có max >= ngưỡng mới có ứng viên.
        Mọi truy vấn chép ứng viên về trong một lượt; quá nhiều hòa hoặc k lớn thì lấy hết."""
        nq = len(gmax)
        lists = [None] * nq
        if k <= self.blocks:
            for j in range(nq):
                threshold = np.partition(gmax[j], self.blocks - k)[self.blocks - k]
                # nhóm bị chặn hết (max = BLOCKED) không bao giờ cho ứng viên
                gids = np.flatnonzero((gmax[j] >= threshold) & (gmax[j] != BLOCKED)).astype(np.int32)
                if len(gids) <= MAX_CANDIDATE_GROUPS:
                    lists[j] = gids
        found = [None] * nq
        if any(g is not None for g in lists):
            per_query = max(1, *(len(g) for g in lists if g is not None))
            table = np.full((nq, per_query), -1, np.int32)
            for j, gids in enumerate(lists):
                if gids is not None:
                    table[j, :len(gids)] = gids
            self.d_gid.upload(table.ravel().view(np.uint32))
            count = nq * per_query * GROUP
            self._run(self._gather, count, self.d_cand, [self.n, per_query],
                      [(self.d_scores, self.max_queries * self.n), (self.d_gid, table.size)])
            cand = self.d_cand.download(count).view(np.float32).reshape(nq, per_query * GROUP)
            index = (table[:, :, None].astype(np.int64) * GROUP + np.arange(GROUP)).reshape(nq, -1)
            for j, gids in enumerate(lists):
                if gids is not None:
                    found[j] = self._finish(index[j], cand[j], k)
        return [r if r is not None else self._pick_all(j, k) for j, r in enumerate(found)]

    def _finish(self, index, cand, k):
        keep = (index >= 0) & (index < self.n)
        index, cand = index[keep], cand[keep]
        order = np.lexsort((index, -cand))[:k]
        order = order[cand[order] != BLOCKED]
        return index[order], cand[order]

    def _pick_all(self, j, k):
        row = self.d_scores.download((j + 1) * self.n).view(np.float32)[j * self.n:]
        return top_k_reference(row, k)
