# Async transfer validation

## A3 RDMA session and request events

On Ascend 910, use `engine=pld.CommEngine.RDMA` with
`pld.tensor.put_async_event(dst, peer, src)` or
`pld.tensor.get_async_event(dst, peer, src)`. Both return `(dst_alias, event)`.
The destination is read/write and the source is read-only. The event must be
waited or deferred exactly once in the submitting InCore function, in the same
branch and loop iteration. Direct HOST, CHIP and SPMD submissions are rejected.
The destination-only `put_async/get_async` APIs retain their URMA contract.

Tile code can explicitly build `pld.system.make_session(ctx,
engine=pld.CommEngine.RDMA)` and reuse it with
`pld.tile.put_async(dst, peer, src, session)` / `get_async`. A session belongs
to this AIV invocation and workspace; peer is supplied on every request. The
compiler materializes Tensor sessions and plans 512 bytes of UB storage. Its
upper 256 bytes provide native scratch at a nonzero relative address, satisfying
the ISA's non-null requirement even when the allocation begins at UB0.
Scratch remains live through the last
completion operation. It is never assigned a hard-coded address in user kernels.

Both endpoints must be contiguous, same-dtype registered views of the same
RDMA-only DEVICE domain. Each request uses QP 0, is 64-byte aligned, and has a
positive byte count no greater than INT32_MAX. There is no local staging,
Host send path, batching or scatter/gather. Tensor descriptor start offsets and
named-window offsets are included once by the existing pointer/view lowering;
the adapter translates the remote view offset to the provider's peer MR.
Use `pl.tensor.view(window, [1, count], offsets=[0, offset])` to select a GM range;
`pl.slice` in InCore lowers to a tile load and is not a registered RDMA endpoint.

`pld.system.wait_event(event[, session])` executes the ISA native
`event.Wait(session)` on the submitting AIV and returns BOOL. A false result
also records a task failure; it cannot release a consumer. A successful GET
wait permits reading the destination in the same kernel.
`pld.system.defer_wait_event(event[, session])` registers the real completion
token once. Only after that AIV's FIN does AICPU take over polling; both kernel
success and every deferred completion gate downstream tasks. Submission itself
does not register defer. All sessions share an invocation-local reservation
counter so accepted, unresolved events retain completion-tracking capacity.

The native adapter is compiled into the business AIV kernel and checks its
runtime helper ABI. It reuses Simpler's checked, non-CQ-consuming submission
core and existing IN_DIE completion token. The original SDK checked wrappers
keep their combined submit-and-defer contract. Compiler flags, including the
existing RDMA capability defines, come from Simpler's full SDK command token.
Use an SDK/runtime built with the existing RDMA workspace overlay enabled;
missing support produces a build failure instead of selecting another engine.

`compiled.prepare(rdma_config=...)` accepts a Simpler `RdmaConfig` or a mapping
of its fields (`qp_num`, `base_port`, `roce_ips`). The same normalized settings
are projected onto generated, persistent and external RDMA domains.
`worker.create_comm_domain(..., rdma_config=...)` can override them for an
external domain. Host code only prepares resources and dispatches normal tasks.

Compilation and host tests do not establish device correctness. Device
acceptance must cover same-kernel GET wait/consume and deferred downstream
consumers, data canaries, repeated submissions and CQ wraparound. Concurrent
independent tasks sharing a physical CQ remain a common URMA/RDMA validation
item; this path introduces no pre-FIN AICPU progress service or new queue lock.

The development checks rebuild the local extension, exercise both memory
planners and completion modes, and compile complete kernels through the
production PyPTO/SDK command. After activating the project environment and
the matching CANN SDK, run:

```bash
export PYTHONPATH="$PWD/python"
export SIMPLER_ENABLE_PTO_RDMA_WORKSPACE=1
# Set PTOAS_ROOT to the toolchain-pinned PTOAS installation first.
bash tests/scripts/build_rdma_development.sh
bash tests/scripts/verify_rdma_development.sh /path/to/runtime-pinned-pto-isa
```

JUnit reports and device ELF files are written under `build/rdma-native`.
The distributed `--codegen-only` check prepares two-rank PUT/GET programs at
256 B, 4 KiB and 64 KiB, including native wait/consume and deferred consumers.
PUT verifies the remote destination after both ranks finish; its local consumer
reads the unchanged source, because local completion does not order a peer's PUT.
These results are compile checks; run the same system tests on assigned idle
devices without `--codegen-only` for device acceptance. Build the full replay
bundle before requesting cards, then submit one selected case per allocation:

```bash
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard --operation=put
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard --layer=tile
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard --layer=tile --operation=put
task-submit --device auto --device-num 2 --max-time 300 --run \
  'bash runtime/.claude/skills/onboard-arch-precheck/check.sh a2a3 && \
   python -m pytest "tests/st/distributed/test_l3_rdma_events.py::test_registered_rdma_events[wait-256]" \
   --platform=a2a3 --device="$TASK_DEVICE" -n 0 --rdma-prepared-dir=build/rdma-onboard'
```

`--rdma-prepared-dir` requires complete binary manifests; it does not fall back
to compiling while cards are held. Repeat the allocation separately for each
remaining operation/payload/completion case. PUT uses the separate
`test_registered_rdma_put_events` test with the same parameter IDs.
The `test_registered_rdma_tile_events` cases exercise explicit Tile sessions
for PUT/GET with both completion modes at 256 bytes. The Tensor cases also
cover 4 KiB and 64 KiB. Every case reuses its registered windows for three
rounds and verifies the payload, unchanged source, and both 64-byte canaries.
Hardware cases skip when the existing RDMA overlay switch is disabled;
dedicated acceptance enables it and requires zero skipped cases.

## Existing A5 destination-only URMA transfers

`pld.tensor.put_async` and `pld.tensor.get_async` lower on the A5 backend to a
dtype-suffixed external helper call (`pypto_urma_{put,get}_async_<dtype>`). The
helper validates the request against both endpoint tensor extents and the
communication window, requests the URMA workspace from the IR `engines` field,
and submits through the existing runtime entry point; it never polls.
Completion is owned by the enclosing task: submission registers the request's
completion condition, so a later task that consumes the destination as an input
is released only after the transfer retires. The remote endpoint (`put_async.dst`
or `get_async.src`) must be a window-bound `DistributedTensor`. The local endpoint
(`put_async.src` or `get_async.dst`) accepts a plain `Tensor` or a
`DistributedTensor` from another communication domain. Both endpoints must be
dense row-major. The caller supplies memory accessible to URMA; this API adds no
automatic MR registration or staging. The result preserves the type and storage
of `dst`; returning from the op does not imply completion.

Adapter symbols and C++ element types reuse the shared dtype conversions.

- Python builders require `engine=pld.CommEngine.URMA` (also the default).
  Integers, floats, booleans, strings, and unrelated enums are rejected before
  integer conversion. Raw IR stores the engine as integer `1`.
- `peer` must be an integer/index scalar. Negative constant ranks are rejected;
  this check does not establish runtime rank bounds for a communication domain.
- `dst_offsets`, `src_offsets`, and `shape` must be supplied together. A region
  must be contiguous on both endpoints: skip leading transfer dimensions known
  to equal one, then require every dimension after the first non-singleton to
  span its full extent. Dynamic extents may exceed one and are not skipped.
  Thus `[1, 32]` inside `[16, 64]` and `[1, 2, 64]` inside `[2, 4, 64]` are
  contiguous, but `[2, 32]` and `[2, 1, 64]`, respectively, are not.

## Explicit-session Scatter GET and Gather PUT on A5 TMR

`pld.tile.get_async(dst, peer, src, session)` submits one contiguous range of 1 byte through 256 MiB. The helper writes one ScatterSegment and one ScatterSource into task-owned GM scratch, then calls Simpler's combined submission and completion-registration entry point. Each physical AIV has its own descriptor cache line. A session is local to the issuing AIV and reads its URMA workspace from the source window's communication domain. See [Explicit PUT and GET completion](distributed_ops.md#explicit-put-and-get-completion-frontend-and-ir) for the event pairing requirement.

The entire `src` byte range must lie in the memory region registered for `peer` in the session's domain.
The local `dst` may be ordinary device GM or a window in another domain.

`pld.tile.put_async(dst, peer, src, session)` is the mirror and shares the emitter, the descriptor scratch line and the event-pairing rules. Both adapters use the issuing AIV’s native session by reference and select its descriptor slot from the queue group assigned by PTO-ISA. The session takes its URMA workspace and remote offset from `dst`. The entire destination range must lie in the MR registered for `peer`. The source may be ordinary local GM or a locally readable window in any communication domain. For either source type, the compiler orders potentially aliasing writes before submission. A pending MTE3 Tile store requires a GM fence. The compiler retains whole-cache maintenance and a fence when it cannot establish the write effects. Descriptor publication has separate synchronization.

Each Gather PUT request is limited to 256 MiB. Fixed extents above this limit are rejected at compile time. For dynamic extents and view offsets, the caller must ensure at execution time that the byte count stays within the limit and both endpoint ranges remain valid; the adapter does not perform runtime capacity or bounds checks.

## Supported tensor async transfers

| Dimension | Current support | Not yet supported |
| --------- | --------------- | ----------------- |
| Ops | `pld.tensor.put_async` / `get_async` | native PTOAS async ops |
| Engine | URMA only (`pld.CommEngine.URMA`); SDMA/RDMA rejected by name | URMA / SDMA / RDMA selection |
| Target | A5 (Ascend 950) InCore/AIV body | additional targets once the helper ABI is ported |
| Payload | one contiguous region per call; the runtime splits transfers above 256 MiB internally | multi-SGE / scatter-gather lists |
| Completion | enclosing AIV task (normal done + registered async conditions); producer `InOut` → consumer `In` | explicit events, `wait`/`test`, per-request release |
| Registration | remote endpoint is window-bound; local endpoint may be a plain `Tensor` or belong to another domain | automatic MR registration / implicit staging |
| Source lifetime | caller must not overwrite `src` until the transfer task retires | runtime-managed lifetime |
| Remote visibility | receiver still needs the existing cross-rank notify/wait protocol | completion-ordered remote consumption |

**Usage pattern.** The transfer runs in the InCore body that owns the
destination. The destination is the producer's `InOut` output, and a later
task consumes it as `In`:

```python
data = pl.store(row, [my_rank, 0], data)
for peer in pl.range(nranks):
    if peer != my_rank:
        pld.tensor.put_async(
            data,
            peer=peer,
            src=data,
            dst_offsets=[my_rank, 0],
            src_offsets=[my_rank, 0],
            shape=[1, SIZE],
            engine=pld.CommEngine.URMA,
        )
return data
```

Returning from the op does **not** mean the bytes have moved. The consumer's
`In` dependency on `data` is the ordering point, and `src` must not be
overwritten until that task retires. Other compute in the producer task may
run before or after the submission, but it must not overwrite `src` while the
transfer is outstanding. A remote consumer still needs the
existing cross-rank notify/wait protocol: local task completion orders the
issuer, not the peer's reads.

**ABI note.** `CommContext` is 1104 bytes with four workspace engine slots
(SDMA, URMA, RDMA, CCU). The CCU slot extends the previous 1088-byte layout
without changing the rank or window offsets. The change is global, including
A2/A3 builds, so codegen and the runtime must move together. The async helper
reads the URMA workspace from `comm_workspace<CommWorkspaceKind::URMA>(*ctx)` and requires the domain
to request `workspace_engines=("urma",)`. `MaterializeCommDomainScopes` traces
this requirement to the remote buffer and groups it separately from MTE buffers;
a single allocation used by both primitive families is rejected.

**Failure diagnostics.** Capacity is enforced transitively:
`allocation >= window view >= transfer region`. When a window is
materialized, its dense byte size (`product(shape) * dtype_bytes`) must fit the
allocation's logical size; an oversized view is rejected even if the program
only accesses a prefix. The physical cache-line padding of a slot is not
addressable through a view. The verifier also rejects a non-window remote endpoint, a
non-contiguous region, a missing offset/shape argument, a negative constant
peer, an invalid engine, and a transfer region that does not fit its endpoint
view. A symbolic view or slot size is checked on the host when the window declaration
executes, before its consumers. The generated helper rejects at runtime an invalid peer
(`peer < 0`, `peer >= nranks`, or `peer == rankId`), an out-of-range endpoint
or window byte range, a zero/unaligned byte count, and a missing workspace. All
failures are loud; there is no silent SDMA/RDMA fallback.

**Compatibility.** The return type (`dst`) and completion guarantee are stable.
Capacity validation adds no generated-kernel ABI change; symbolic view/slot
sizes are checked in host orchestration. Static window declarations are now
validated at compile time, so an existing program whose window view exceeds its
backing allocation is rejected instead of compiling. The explicit-session GET path is described above. In-kernel `wait`/`test`, native PTOAS lowering and multi-SGE transfers are future work.
