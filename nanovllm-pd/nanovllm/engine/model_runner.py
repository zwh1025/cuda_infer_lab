import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, slot_for_position
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.attention import plan_attention
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(
        self,
        config: Config,
        rank: int,
        event: Event | list[Event],
        *,
        device_index: int | None = None,
    ):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.device_index = int(rank if device_index is None else device_index)
        self.event = event

        # Bind the device before NCCL init and any model/buffer allocation.
        torch.cuda.set_device(self.device_index)
        dist.init_process_group("nccl", f"tcp://localhost:{config.dist_port}", world_size=self.world_size, rank=rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler(greedy=bool(getattr(config, "strict_greedy", False)))
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        props = torch.cuda.get_device_properties(self.device_index)
        self.device_uuid = str(getattr(props, "uuid", props.name))
        self.kv_shape = tuple(self.kv_cache.shape)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        if config.num_kvcache_blocks <= 0:
            free, total = torch.cuda.mem_get_info()
            used = total - free
            peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
            current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
            config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def gather_kv_blocks(self, block_ids, out_layers=None, hooks=None) -> list[torch.Tensor]:
        """把指定 block 的全部层 KV gather 到 pinned host，按 layer 顺序返回。

        ``out_layers`` 可传入预分配槽缓冲（每层 shape
        ``[2, max_blocks, B, H, D]``），本次只写入前 ``len(block_ids)`` 块并
        返回视图，避免逐请求分配 pinned tensor。``hooks`` 可选包含
        ``after_pack`` / ``after_d2h`` 回调，用于 V0 分阶段事件打点。
        """
        idx = torch.tensor(block_ids, dtype=torch.long, device=self.kv_cache.device)
        n = len(block_ids)
        num_layers = self.kv_cache.shape[1]
        if out_layers is not None:
            if len(out_layers) != num_layers:
                raise ValueError(
                    f"out_layers has {len(out_layers)} layers, expected {num_layers}"
                )
            dsts = [t[:, :n] for t in out_layers]
        else:
            dsts = []
        with torch.inference_mode():
            for layer in range(num_layers):
                src = self.kv_cache[:, layer, idx]
                if out_layers is None:
                    pinned = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
                    pinned.copy_(src, non_blocking=True)
                    dsts.append(pinned)
                else:
                    dsts[layer].copy_(src, non_blocking=True)
            if hooks and hooks.get("after_pack") is not None:
                hooks["after_pack"]()
            torch.cuda.current_stream().synchronize()
            if hooks and hooks.get("after_d2h") is not None:
                hooks["after_d2h"]()
        return dsts

    def upload_kv_blocks(self, layers: list[tuple[int, torch.Tensor]]):
        """H2D：把 CPU pinned 分层 KV 拷到 GPU，返回 [(layer, gpu_tensor)]。"""
        with torch.inference_mode():
            out = []
            for layer, tensor in layers:
                out.append((
                    layer,
                    tensor.to(self.kv_cache.device, non_blocking=True),
                ))
            torch.cuda.current_stream().synchronize()
        return out

    def write_kv_blocks(self, block_ids, gpu_layers) -> None:
        """把 GPU 上的分层 KV 写回 paged cache 的指定 block。"""
        idx = torch.tensor(block_ids, dtype=torch.long, device=self.kv_cache.device)
        with torch.inference_mode():
            for layer, tensor in gpu_layers:
                self.kv_cache[:, layer, idx] = tensor
            torch.cuda.current_stream().synchronize()

    def scatter_kv_blocks(self, block_ids, layers: list[tuple[int, torch.Tensor]]) -> None:
        """把 pinned KV 按层写回指定 block（保留旧接口）。"""
        gpu_layers = self.upload_kv_blocks(layers)
        self.write_kv_blocks(block_ids, gpu_layers)

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        qo_indptr = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        use_paged = all(seq.block_table for seq in seqs)
        paged_kv_indptr = [0]
        paged_kv_indices = []
        paged_kv_last_page_len = []
        for seq in seqs:
            seqlen = len(seq)
            start = min(seq.num_cached_tokens, seqlen - 1)
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            # FlashInfer 的因果对齐假设 query 是 KV 的末尾 seqlen_q 个 token，
            # 所以这里用 end（已缓存前缀 + 本 chunk），而不是整段 seqlen。
            kv_len = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            qo_indptr.append(qo_indptr[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + kv_len)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(kv_len, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            n_pages = (kv_len + self.block_size - 1) // self.block_size
            if use_paged:
                paged_kv_indices.extend(seq.block_table[:n_pages])
                paged_kv_indptr.append(len(paged_kv_indices))
                paged_kv_last_page_len.append(
                    kv_len - (n_pages - 1) * self.block_size
                )
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        qo_indptr = torch.tensor(qo_indptr, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        if use_paged:
            paged_kv_indptr = torch.tensor(paged_kv_indptr, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
            paged_kv_indices = torch.tensor(paged_kv_indices, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
            paged_kv_last_page_len = torch.tensor(paged_kv_last_page_len, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        else:
            paged_kv_indptr = paged_kv_indices = paged_kv_last_page_len = None
        set_context(
            True, qo_indptr, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            slot_mapping, None, None,
            qo_indptr=qo_indptr,
            paged_kv_indptr=paged_kv_indptr,
            paged_kv_indices=paged_kv_indices,
            paged_kv_last_page_len=paged_kv_last_page_len,
            block_size=self.block_size,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        paged_kv_indptr = [0]
        paged_kv_indices = []
        paged_kv_last_page_len = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            # block_table may contain preallocated tail blocks for future
            # outputs; write to the logical block containing this position.
            slot_mapping.append(
                slot_for_position(seq.block_table, len(seq) - 1, self.block_size)
            )
            n_pages = (len(seq) + self.block_size - 1) // self.block_size
            paged_kv_indices.extend(seq.block_table[:n_pages])
            paged_kv_indptr.append(len(paged_kv_indices))
            paged_kv_last_page_len.append(
                len(seq) - (n_pages - 1) * self.block_size
            )
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        paged_kv_indptr = torch.tensor(paged_kv_indptr, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        paged_kv_indices = torch.tensor(paged_kv_indices, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        paged_kv_last_page_len = torch.tensor(paged_kv_last_page_len, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(
            False, slot_mapping=slot_mapping, context_lens=context_lens,
            paged_kv_indptr=paged_kv_indptr,
            paged_kv_indices=paged_kv_indices,
            paged_kv_last_page_len=paged_kv_last_page_len,
            block_size=self.block_size,
        )
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        context = get_context()
        hf_config = self.config.hf_config
        head_dim = getattr(
            hf_config, "head_dim",
            hf_config.hidden_size // hf_config.num_attention_heads,
        )
        plan_attention(
            context,
            hf_config.num_attention_heads // self.world_size,
            hf_config.num_key_value_heads // self.world_size,
            head_dim,
            self.block_size,
            head_dim ** -0.5,
            hf_config.dtype,
            use_ragged=not hasattr(self, "kv_cache"),
        )
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
