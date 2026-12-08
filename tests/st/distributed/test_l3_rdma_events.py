# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821
"""A3 registered-window PUT/GET: native wait and deferred task dependency.

Codegen-only preparation is distinct from hardware acceptance. Hardware runs
require two assigned, idle A3 devices and an RDMA-enabled matching runtime.
"""

import os
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto import DataType
from pypto.backend import BackendType
from pypto.ir import DistributedCompiledProgram, DistributedConfig
from pypto.runtime import DomainBufferSpec, ExecutionMode, RunConfig


def _programs(nbytes, completion, operation="get", layer="tensor"):
    count, guard = nbytes // 4, 16
    columns = count + 2 * guard

    @pl.jit.incore
    def fill(
        data: pl.Tensor[[1, columns], pl.FP32],
        src: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
    ):
        tile = pl.load(data, [0, 0], [1, columns])
        src = pl.store(tile, [0, 0], src)
        dst = pl.store(tile, [0, 0], dst)
        return src, dst

    @pl.jit
    def fill_chip(
        data: pl.Tensor[[1, columns], pl.FP32],
        src: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
    ):
        return fill(data, src, dst)

    @pl.jit.host
    def fill_all(
        data: pl.Tensor[[2, 1, columns], pl.FP32],
        src: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
    ):
        for rank in pl.range(2):
            src, dst = fill_chip(data[rank], src, dst, worker=rank)

    @pl.jit.incore
    def get_wait(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        output: pl.Out[pl.Tensor[[1, count], pl.FP32]],
    ):
        peer = 1 - pld.rank(pld.get_comm_ctx(src))
        source = pl.tensor.view(src, [1, count], offsets=[0, guard])
        target = pl.tensor.view(dst, [1, count], offsets=[0, guard])
        target, event = pld.tensor.get_async_event(target, peer, source, engine=pld.CommEngine.RDMA)
        if pld.system.wait_event(event):
            value = pl.load(target, [0, 0], [1, count])
            output = pl.store(pl.add(value, 1.0), [0, 0], output)
        return dst, output

    @pl.jit.incore
    def get_defer(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
    ) -> pld.DistributedTensor[[1, columns], pl.FP32]:
        peer = 1 - pld.rank(pld.get_comm_ctx(src))
        source = pl.tensor.view(src, [1, count], offsets=[0, guard])
        target = pl.tensor.view(dst, [1, count], offsets=[0, guard])
        target, event = pld.tensor.get_async_event(target, peer, source, engine=pld.CommEngine.RDMA)
        pld.system.defer_wait_event(event)
        return dst

    @pl.jit.incore
    def consume(
        dst: pld.DistributedTensor[[1, columns], pl.FP32],
        output: pl.Out[pl.Tensor[[1, count], pl.FP32]],
    ):
        value = pl.load(dst, [0, guard], [1, count])
        return pl.store(pl.add(value, 1.0), [0, 0], output)

    @pl.jit.incore
    def put_wait(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        output: pl.Out[pl.Tensor[[1, count], pl.FP32]],
    ):
        peer = 1 - pld.rank(pld.get_comm_ctx(src))
        source = pl.tensor.view(src, [1, count], offsets=[0, guard])
        target = pl.tensor.view(dst, [1, count], offsets=[0, guard])
        target, event = pld.tensor.put_async_event(target, peer, source, engine=pld.CommEngine.RDMA)
        if pld.system.wait_event(event):
            value = pl.load(source, [0, 0], [1, count])
            output = pl.store(pl.add(value, 1.0), [0, 0], output)
        return dst, output

    @pl.jit.incore
    def put_defer(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
    ) -> pld.DistributedTensor[[1, columns], pl.FP32]:
        peer = 1 - pld.rank(pld.get_comm_ctx(src))
        source = pl.tensor.view(src, [1, count], offsets=[0, guard])
        target = pl.tensor.view(dst, [1, count], offsets=[0, guard])
        target, event = pld.tensor.put_async_event(target, peer, source, engine=pld.CommEngine.RDMA)
        pld.system.defer_wait_event(event)
        return dst

    @pl.jit.incore
    def consume_after_put(
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        output: pl.Out[pl.Tensor[[1, count], pl.FP32]],
    ):
        # Depend on this rank's PUT task, but read only its unchanged source.
        # A local PUT completion does not prove that the peer has written dst.
        value = pl.load(src, [0, guard], [1, count])
        output = pl.store(pl.add(value, 1.0), [0, 0], output)
        return dst, output

    if layer == "tile":

        @pl.jit.incore
        def get_wait(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
            output: pl.Out[pl.Tensor[[1, count], pl.FP32]],
        ):
            context = pld.get_comm_ctx(src)
            peer = 1 - pld.rank(context)
            source = pl.tensor.view(src, [1, count], offsets=[0, guard])
            target = pl.tensor.view(dst, [1, count], offsets=[0, guard])
            session = pld.system.make_session(context, engine=pld.CommEngine.RDMA)
            target, event = pld.tile.get_async(target, peer, source, session)
            if pld.system.wait_event(event, session):
                value = pl.load(target, [0, 0], [1, count])
                output = pl.store(pl.add(value, 1.0), [0, 0], output)
            return dst, output

        @pl.jit.incore
        def get_defer(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        ) -> pld.DistributedTensor[[1, columns], pl.FP32]:
            context = pld.get_comm_ctx(src)
            peer = 1 - pld.rank(context)
            source = pl.tensor.view(src, [1, count], offsets=[0, guard])
            target = pl.tensor.view(dst, [1, count], offsets=[0, guard])
            session = pld.system.make_session(context, engine=pld.CommEngine.RDMA)
            target, event = pld.tile.get_async(target, peer, source, session)
            pld.system.defer_wait_event(event, session)
            return dst

        @pl.jit.incore
        def put_wait(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
            output: pl.Out[pl.Tensor[[1, count], pl.FP32]],
        ):
            context = pld.get_comm_ctx(dst)
            peer = 1 - pld.rank(context)
            source = pl.tensor.view(src, [1, count], offsets=[0, guard])
            target = pl.tensor.view(dst, [1, count], offsets=[0, guard])
            session = pld.system.make_session(context, engine=pld.CommEngine.RDMA)
            target, event = pld.tile.put_async(target, peer, source, session)
            if pld.system.wait_event(event, session):
                value = pl.load(source, [0, 0], [1, count])
                output = pl.store(pl.add(value, 1.0), [0, 0], output)
            return dst, output

        @pl.jit.incore
        def put_defer(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        ) -> pld.DistributedTensor[[1, columns], pl.FP32]:
            context = pld.get_comm_ctx(dst)
            peer = 1 - pld.rank(context)
            source = pl.tensor.view(src, [1, count], offsets=[0, guard])
            target = pl.tensor.view(dst, [1, count], offsets=[0, guard])
            session = pld.system.make_session(context, engine=pld.CommEngine.RDMA)
            target, event = pld.tile.put_async(target, peer, source, session)
            pld.system.defer_wait_event(event, session)
            return dst

    if operation == "put" and completion == "wait":

        @pl.jit
        def transfer_chip(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
            output: pl.Out[pl.Tensor[[1, count], pl.FP32]],
        ):
            return put_wait(src, dst, output)
    elif operation == "put":

        @pl.jit
        def transfer_chip(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
            output: pl.Out[pl.Tensor[[1, count], pl.FP32]],
        ):
            updated = put_defer(src, dst)
            return consume_after_put(updated, src, output)
    elif completion == "wait":

        @pl.jit
        def transfer_chip(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
            output: pl.Out[pl.Tensor[[1, count], pl.FP32]],
        ):
            return get_wait(src, dst, output)
    else:

        @pl.jit
        def transfer_chip(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
            output: pl.Out[pl.Tensor[[1, count], pl.FP32]],
        ):
            received = get_defer(src, dst)
            result = consume(received, output)
            return received, result

    @pl.jit.host
    def transfer_all(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        output: pl.Out[pl.Tensor[[2, 1, count], pl.FP32]],
    ):
        for rank in pl.range(2):
            dst, updated = transfer_chip(src, dst, output[rank], worker=rank)

    @pl.jit.incore
    def readback(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pld.DistributedTensor[[1, columns], pl.FP32],
        a: pl.Out[pl.Tensor[[1, columns], pl.FP32]],
        b: pl.Out[pl.Tensor[[1, columns], pl.FP32]],
    ):
        a = pl.store(pl.load(src, [0, 0], [1, columns]), [0, 0], a)
        b = pl.store(pl.load(dst, [0, 0], [1, columns]), [0, 0], b)
        return a, b

    @pl.jit
    def readback_chip(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pld.DistributedTensor[[1, columns], pl.FP32],
        a: pl.Out[pl.Tensor[[1, columns], pl.FP32]],
        b: pl.Out[pl.Tensor[[1, columns], pl.FP32]],
    ):
        return readback(src, dst, a, b)

    @pl.jit.host
    def readback_all(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pld.DistributedTensor[[1, columns], pl.FP32],
        a: pl.Out[pl.Tensor[[2, 1, columns], pl.FP32]],
        b: pl.Out[pl.Tensor[[2, 1, columns], pl.FP32]],
    ):
        for rank in pl.range(2):
            readback_chip(src, dst, a[rank], b[rank], worker=rank)

    return fill_all, transfer_all, readback_all


@pytest.mark.platforms("a2a3", reason="A3 IN_DIE RDMA hardware acceptance")
@pytest.mark.parametrize("nbytes", [256, 4096, 65536])
@pytest.mark.parametrize("completion", ["wait", "defer"])
def test_registered_rdma_events(test_config, device_ids, tmp_path, nbytes, completion, request):
    _run_registered_rdma_events(test_config, device_ids, tmp_path, nbytes, completion, request, "get")


@pytest.mark.platforms("a2a3", reason="A3 IN_DIE RDMA hardware acceptance")
@pytest.mark.parametrize("nbytes", [256, 4096, 65536])
@pytest.mark.parametrize("completion", ["wait", "defer"])
def test_registered_rdma_put_events(test_config, device_ids, tmp_path, nbytes, completion, request):
    _run_registered_rdma_events(test_config, device_ids, tmp_path, nbytes, completion, request, "put")


@pytest.mark.platforms("a2a3", reason="A3 explicit Tile session/event hardware acceptance")
@pytest.mark.parametrize("operation", ["get", "put"])
@pytest.mark.parametrize("completion", ["wait", "defer"])
def test_registered_rdma_tile_events(test_config, device_ids, tmp_path, operation, completion, request):
    _run_registered_rdma_events(
        test_config, device_ids, tmp_path, 256, completion, request, operation, "tile"
    )


def _run_registered_rdma_events(
    test_config, device_ids, tmp_path, nbytes, completion, request, operation, layer="tensor"
):
    # Ordinary A3 SDK builds omit the optional RDMA overlay. Dedicated RDMA
    # acceptance enables the existing switch and must report zero skips.
    if not test_config.codegen_only and os.environ.get(
        "SIMPLER_ENABLE_PTO_RDMA_WORKSPACE", ""
    ).strip().upper() not in {"1", "ON", "TRUE", "YES", "Y"}:
        pytest.skip("requires SIMPLER_ENABLE_PTO_RDMA_WORKSPACE=ON and a matching RDMA-enabled SDK")
    prepared = request.config.getoption("--rdma-prepared-dir")
    names = ("fill_all", "transfer_all", "readback_all")
    if prepared:
        prefix = f"tile-{operation}-" if layer == "tile" else ("put-" if operation == "put" else "")
        artifact_root = Path(prepared) / f"{prefix}{completion}-{nbytes}"
        # Fail rather than silently compiling while the queue holds devices.
        for name in names:
            assert (artifact_root / name / "binary_manifest.json").is_file(), f"Unprepared {name}"
    else:
        artifact_root = tmp_path
        for entry in _programs(nbytes, completion, operation, layer):
            entry.compile(
                config=RunConfig(
                    backend_type=BackendType.Ascend910,
                    execution_mode=ExecutionMode.ONBOARD,
                    save_kernels_dir=str(artifact_root / entry.__name__),
                )
            )
    if test_config.codegen_only:
        return
    assert len(device_ids) >= 2, "hardware acceptance requires two assigned A3 devices"
    config = DistributedConfig(device_ids=device_ids[:2], num_sub_workers=0)
    compiled = [
        DistributedCompiledProgram.from_dir(artifact_root / name, distributed_config=config) for name in names
    ]
    count, columns = nbytes // 4, nbytes // 4 + 32
    # The prepared worker forks chip children. Shared Host buffers must exist
    # before prepare() and retain their storage across every dispatch.
    pattern = torch.arange(2 * columns, dtype=torch.float32).reshape(2, 1, columns)
    data = torch.empty_like(pattern).share_memory_()
    output = torch.zeros((2, 1, count), dtype=torch.float32).share_memory_()
    a = torch.zeros_like(pattern).share_memory_()
    b = torch.zeros_like(pattern).share_memory_()
    with compiled[0].prepare(extra_compiled=compiled[1:], rdma_config={"qp_num": 1}) as worker:
        with worker.create_comm_domain(
            members=[0, 1],
            workspace_engines=("rdma",),
            buffers=[DomainBufferSpec(name, (1, columns), DataType.FP32) for name in ("src", "dst")],
        ) as domain:
            src, dst = domain.tensor("src"), domain.tensor("dst")
            for round_index in range(3):
                data.copy_(pattern + round_index * 1000)
                output.zero_()
                a.zero_()
                b.zero_()
                worker.submit(compiled[0], data, src, dst).result()
                worker.submit(compiled[1], src, dst, output).result()
                worker.submit(compiled[2], src, dst, a, b).result()
                expected = data.flip(0)[:, :, 16:-16]
                expected_output = expected if operation == "get" else data[:, :, 16:-16]
                torch.testing.assert_close(output, expected_output + 1, rtol=0, atol=0)
                torch.testing.assert_close(a, data, rtol=0, atol=0)
                torch.testing.assert_close(b[:, :, 16:-16], expected, rtol=0, atol=0)
                torch.testing.assert_close(b[:, :, :16], data[:, :, :16], rtol=0, atol=0)
                torch.testing.assert_close(b[:, :, -16:], data[:, :, -16:], rtol=0, atol=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
