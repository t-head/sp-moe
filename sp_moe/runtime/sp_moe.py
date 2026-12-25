"""W4A8 workspace, launch plan and routed scratch storage."""

from operator import index
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .. import _C
from ..jit_kernels.heuristics.sp_moe import TILE_HEIGHTS, compact_decode, get_dispatch_ces, get_ring_tokens
from ..jit_kernels.impls.sp_moe import prepare_kernel
from ..layout.sp_moe import (
    HEADER_BYTES, LOCAL_RANKS, MAX_RANKS, MAX_RETURN_SLOTS, SPBufferLayout, align, check_weight_dimensions,
)


def _check_peer_status(group, error):
    errors = [None] * group.size()
    dist.all_gather_object(errors, error, group=group)
    for rank, message in enumerate(errors):
        if message is not None:
            raise RuntimeError(f'SP MoE requires directly mapped ICN peers (rank {rank}): {message}')


class SPSymmBuffer:
    """Own caller-staged inputs, peer mailboxes and local decode scratch.

    All ranks use the same capacity and issue calls in the same order. Serialize
    every use of this workspace, including input staging, on ordered streams.
    Warm up before graph capture and keep all captured buffers and weights alive.
    Call destroy() before destroying the process group.
    """

    def __init__(self, group, num_experts, num_max_tokens_per_rank, num_topk,
                 hidden, intermediate_hidden, activation='swiglu', num_shared_experts=0,
                 *, cache_dir=None, shared_fp8_fp8_ptpc=None):
        if shared_fp8_fp8_ptpc is None:
            shared_fp8_fp8_ptpc = bool(num_shared_experts)
        hidden, intermediate_hidden = index(hidden), index(intermediate_hidden)
        num_experts, num_topk = index(num_experts), index(num_topk)
        check_weight_dimensions(hidden, intermediate_hidden)
        capacity = num_max_tokens_per_rank
        ranks = group.size()
        if (isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1
                or not 1 <= ranks <= MAX_RANKS
                or not ranks <= num_experts <= 65535 or num_experts % ranks
                or not 1 <= num_topk <= min(16, num_experts)
                or activation != 'swiglu' or num_shared_experts not in (0, 1)
                or bool(num_shared_experts) != shared_fp8_fp8_ptpc):
            raise ValueError('invalid decode capacity, EP size, activation or shared-expert configuration')
        if torch.cuda.is_current_stream_capturing():
            raise ValueError('allocate the workspace outside graph capture')
        show_occupancy = int(os.environ.get('SP_MOE_SHOW_OCCUPANCY', '0'))
        layout = SPBufferLayout(ranks, num_experts, capacity, num_topk, hidden)
        max_routes = layout.max_routes
        local_experts = layout.local_experts
        max_tiles = (max_routes + 15) // 16 + local_experts
        self.dispatch_ces = get_dispatch_ces(layout, intermediate_hidden)
        rows = max_tiles * 16 + local_experts * (max(TILE_HEIGHTS) - 16)
        # M16 uses N128. The combined W1 and W2 schedule uses signed job indices.
        max_jobs = max_tiles * ((2 * intermediate_hidden + hidden) // 128)
        if (capacity * num_topk > MAX_RETURN_SLOTS
                or rows >= (1 << 31) or max_jobs >= (1 << 31)):
            raise ValueError('decode capacity exceeds SP MoE workspace indexing limits')
        self.group, self.rank_idx = group, group.rank()
        self.num_experts, self.num_topk = num_experts, num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_max_tokens_per_rank = capacity
        self.num_shared_experts = num_shared_experts
        self._device = device = torch.device('cuda', torch.cuda.current_device())
        cache = Path(cache_dir or Path.home() / '.cache/sp_moe').expanduser().resolve()
        self._module = prepare_kernel(layout, intermediate_hidden, self.dispatch_ces, cache)
        native_header_bytes = self._module.header_bytes
        if align(native_header_bytes, HEADER_BYTES) != layout.header_bytes:
            raise RuntimeError(
                f'SP MoE Header ABI mismatch: native={native_header_bytes} B '
                f'(aligned={align(native_header_bytes, HEADER_BYTES)} B) vs layout={layout.header_bytes} B'
            )

        self.layout = layout
        if ranks > 1:
            import torch.distributed._symmetric_memory as symm_mem

            self.buffer = symm_mem.empty(layout.nbytes, dtype=torch.uint8, device=device)
            try:
                self._handle = symm_mem.rendezvous(self.buffer, group=group)
                peers = self._handle.buffer_ptrs
                error = None
                if ranks > LOCAL_RANKS and (len(set(peers)) != ranks or len(peers) != ranks
                                            or any(not ptr or ptr % 16 for ptr in peers)
                                            or peers[self.rank_idx] != self.buffer.data_ptr()):
                    error = 'symmetric memory rendezvous did not provide all peer mappings'
            except (RuntimeError, AttributeError) as exc:
                if ranks <= LOCAL_RANKS:
                    raise
                error = str(exc)
            if ranks > LOCAL_RANKS:
                _check_peer_status(group, error)
        else:
            self.buffer = torch.empty(layout.nbytes, dtype=torch.uint8, device=device)
            self._handle = None
            peers = [self.buffer.data_ptr()]
        self.buffer[:layout.header_bytes].zero_()
        for view in layout.views:
            tensor = self.buffer.narrow(0, view.offset, view.nbytes).view(view.dtype).view(view.shape)
            setattr(self, view.name, tensor)
        self._offsets = tuple(view.offset for view in layout.views)
        self.topk_idx.fill_(-1)
        self.topk_weights.zero_()
        self._peers = torch.tensor(peers, dtype=torch.int64, device=device)
        if ranks > LOCAL_RANKS:
            self._probe_icn_peers()

        show = int(show_occupancy and self.rank_idx == 0)
        self._plan = _C.SPPlan(self._module, show)
        self._ring_rows = get_ring_tokens(layout, intermediate_hidden, self._plan.routed_blocks())
        self._role_meta = torch.zeros(17 + 2 * layout.local_experts, dtype=torch.int32, device=device)
        self._placement = None
        if int(os.environ.get('SP_MOE_VERIFY_MASK', '0')):
            # Four words per role, then a sticky W1 completion observation.
            self._placement = torch.zeros(21, dtype=torch.int32, device=device)
        self._allocate_routed(layout, device, rows, max_tiles)
        self._retired = torch.empty(max_tiles * 2, dtype=torch.int32, device=device)
        self._tile_ready = torch.empty(max_tiles, dtype=torch.int32, device=device)
        self.shared_x = self.shared_x_sf = self._silu_table = None
        self._shared_scratch = ()
        dispatch_units = None
        stream = torch.cuda.current_stream(device)
        if shared_fp8_fp8_ptpc:
            self.shared_x = torch.empty((capacity, hidden), dtype=torch.float8_e4m3fn, device=device)
            self.shared_x_sf = torch.empty((capacity, 1), dtype=torch.float32, device=device)
            self._shared_scratch = tuple(torch.empty(shape, device=device, dtype=dtype) for shape, dtype in (
                ((capacity, intermediate_hidden), torch.bfloat16), ((capacity, intermediate_hidden), torch.uint8),
                ((capacity, 1), torch.float32), ((capacity, hidden), torch.bfloat16),
            ))
            self._silu_table = torch.empty(65536, dtype=torch.float32, device=device)
            # One CU ID per SiLU initialization block, collected only at setup.
            if local_experts > 32 and compact_decode(layout, intermediate_hidden):
                dispatch_units = torch.empty(256, dtype=torch.int32, device=device)
            status = self._module.init_silu(self._silu_table.data_ptr(),
                                            dispatch_units.data_ptr() if dispatch_units is not None else None,
                                            stream.cuda_stream)
            if status:
                raise RuntimeError(f'SiLU initialization failed with HGGC status {status}')
        self._make_streams(stream, shared_fp8_fp8_ptpc)
        if dispatch_units is None:
            stream.synchronize()
            active = 0
        else:
            active = len(set(dispatch_units.tolist()))
        self._plan.bind(self, active)
        dist.barrier(group)

    def _probe_icn_peers(self):
        stream = torch.cuda.current_stream(self._device)
        stream.synchronize()
        dist.barrier(self.group)
        status = self._module.probe_peers(self._peers.data_ptr(), self.rank_idx, stream.cuda_stream)
        error = f'peer store probe failed with HGGC status {status}' if status else None
        try:
            stream.synchronize()
        except RuntimeError as exc:
            error = str(exc)
        _check_peer_status(self.group, error)
        ranks = self.group.size()
        written = self.buffer[:ranks * 16].view(torch.int32).view(ranks, 4).cpu()
        values = torch.arange(1, ranks + 1, dtype=torch.int32, device='cpu')[:, None].expand_as(written)
        _check_peer_status(self.group, None if torch.equal(written, values) else 'peer store contents differ')
        self.buffer[:self.layout.header_bytes].zero_()

    def _allocate_routed(self, layout, device, rows, max_tiles):
        # Compact dispatch also indexes received slots. All routes can
        # target one rank, including repeated or skewed expert choices.
        route_index = torch.empty(layout.max_routes, dtype=torch.int64, device=device)
        # The compact input packer uses two counters, cleared at finalize.
        route_counts = torch.zeros(2 * layout.experts, dtype=torch.int32, device=device)
        self._route_index = (route_index, route_counts)
        h, i = self.hidden, self.intermediate_hidden
        ring = self._ring_rows
        self._scratch = tuple(torch.empty(shape, device=device, dtype=dtype) for shape, dtype in (
            ((ring, h), torch.uint8), ((ring, 1), torch.float32),
            ((rows,), torch.int32), ((max_tiles, 2), torch.int32),
            # W1 stores BF16. Its final CTA quantizes each row in place.
            ((ring, 2 * i), torch.uint8), ((ring, 1), torch.float32),
        ))
        self._finished_first = torch.empty(max_tiles, dtype=torch.int32, device=device)

    def _make_streams(self, stream, shared):
        # The caller may later reuse any stream from the pool. Reserve one
        # spare so native submission can swap out a collision during capture.
        taken = {stream.cuda_stream}

        def reserve():
            for _ in range(len(taken) + 1):
                candidate = torch.cuda.Stream(device=self._device)
                if candidate.cuda_stream not in taken:
                    taken.add(candidate.cuda_stream)
                    return candidate
            raise RuntimeError('SP MoE requires distinct streams for concurrent roles')

        side = reserve()
        first, last = torch.cuda.Event(), torch.cuda.Event()
        first.record()
        last.record()
        self._shared_pipeline = None
        if shared:
            se_stream = reserve()
            done = torch.cuda.Event()
            done.record()
            self._shared_pipeline = (se_stream, done)
        self._pipeline = (side, first, last, reserve())

    def cu_placement(self):
        """Return CU bitmaps for dispatch, compute, finalize and shared outside capture."""
        if self._placement is None:
            return None
        return tuple(sum((v & 0xffffffff) << (32 * i) for i, v in enumerate(words))
                     for words in self._placement[:16].view(4, 4).cpu().tolist())

    def destroy(self):
        """Release local resources after all peers have drained their writes."""
        if self.buffer is None:
            return
        torch.cuda.synchronize(self._device)
        if self.group.size() > 1:
            # Combine waits for selected owners only. Even empty ranks can
            # still receive a final outputs_ready write from a slower peer.
            dist.barrier(group=self.group)
        error = None
        if self._placement is not None and self._plan.launched:
            dispatch, compute, finalize, shared = self.cu_placement()
            helper = sum((v & 0xffffffff) << (32 * i)
                         for i, v in enumerate(self._placement[16:20].cpu().tolist()))
            print(f'[SP MoE] rank={self.rank_idx} dispatch={dispatch:x} compute={compute:x} finalize={finalize:x} '
                  f'shared={shared:x} helper={helper:x} w1_tile_done_before_pull_publish={self._placement[20].item()}',
                  flush=True)
            if not (dispatch and compute and finalize) or (self._plan.shared_launched and not shared):
                error = 'missing CU placement for a launched SP MoE role'
            elif (dispatch | helper) & (compute | finalize | shared):
                error = 'SP MoE dispatch and compute partitions overlap'
        self._plan = self._module = None
        self.buffer = self._handle = self.group = self._peers = None
        self._scratch = self._shared_scratch = ()
        for view in self.layout.views:
            setattr(self, view.name, None)
        self.shared_x = self.shared_x_sf = self._silu_table = None
        self._route_index = ()
        self._finished_first = self._retired = self._tile_ready = self._role_meta = None
        self._pipeline = self._shared_pipeline = self._placement = None
        if error is not None:
            raise RuntimeError(error)
