# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821
"""A3 RDMA event ownership, storage planning and generated native adapters."""

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import Error, backend, codegen, passes
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend._rdma_adapter import generate_rdma_adapter
from pypto.backend.pto_backend import _generate_kernel_wrapper, _run_ptoas
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import ir


@pytest.fixture(autouse=True)
def a3_backend():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    yield
    backend.reset_for_testing()


def _program_source(direction="get", completion="wait", tensor=True, extra=""):
    submit = (
        f"dst, event = pld.tensor.{direction}_async_event(dst, peer, src, engine=pld.CommEngine.RDMA)"
        if tensor
        else f"dst, event = pld.tile.{direction}_async(dst, peer, src, session)"
    )
    setup = (
        ""
        if tensor
        else "session = pld.system.make_session(pld.system.get_comm_ctx(src), engine=pld.CommEngine.RDMA)"
    )
    if direction == "put":
        setup = setup.replace("get_comm_ctx(src)", "get_comm_ctx(dst)")
    suffix = "" if tensor else ", session"
    finish = (
        f"ok = pld.system.wait_event(event{suffix})"
        if completion == "wait"
        else f"pld.system.defer_wait_event(event{suffix})"
    )
    return f"""@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pld.DistributedTensor[[1, 64], pl.FP32],
               src: pld.DistributedTensor[[1, 64], pl.FP32], peer: pl.Scalar[pl.INT32]):
        {setup}
        {submit}
        {finish}
        {extra}
"""


def program(direction="get", completion="wait", tensor=True, extra=""):
    return pl.parse_program(_program_source(direction, completion, tensor, extra))


@pytest.mark.parametrize("direction", ["put", "get"])
@pytest.mark.parametrize("completion", ["wait", "defer"])
@pytest.mark.parametrize("tensor", [True, False])
def test_rdma_native_event_codegen(direction, completion, tensor):
    source = program(direction, completion, tensor)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)
    mlir = codegen.PTOCodegen().generate(optimized)
    assert "@pypto_rdma_make_session" in mlir
    assert f"@pypto_rdma_{direction}_f32" in mlir
    assert f"@pypto_rdma_{completion}" in mlir
    assert "pypto_urma_scatter" not in mlir
    assert "rdma_scratch" in mlir
    ir.assert_structural_equal(optimized, pl.parse_program(str(optimized)))
    functions = [
        f
        for f in optimized.functions.values()
        if f.func_type in (ir.FunctionType.InCore, ir.FunctionType.AIV)
    ]
    adapter = generate_rdma_adapter(*functions)
    assert "backend/rdma/rdma_event_kernel.h" in adapter
    assert f"submit<{str(direction == 'put').lower()}>" in adapter


def test_rdma_enum_and_put_event_roundtrip():
    assert int(pld.CommEngine.RDMA) == 3
    source = program("put", "defer")
    assert "CommEngine.RDMA" in str(source)
    ir.assert_structural_equal(source, pl.parse_program(str(source)))


def test_rdma_double_defer_rejected():
    source = program("get", "defer", extra="pld.system.defer_wait_event(event)")
    with pytest.raises(Error, match="unconsumed|exactly one"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)


@pytest.mark.parametrize(
    "scope",
    [
        "level=pl.Level.HOST, role=pl.Role.Orchestrator",
        "level=pl.Level.CHIP, role=pl.Role.Orchestrator",
        "type=pl.FunctionType.Spmd",
    ],
)
def test_rdma_rejects_orchestration_submission(scope):
    source = pl.parse_program(_program_source().replace("type=pl.FunctionType.InCore", scope))
    with pytest.raises(ValueError, match="InCore"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)


def test_rdma_rejects_plain_local_tensor():
    source = pl.parse_program(_program_source().replace("dst: pld.DistributedTensor", "dst: pl.Tensor"))
    with pytest.raises(ValueError, match="registered|DistributedTensor"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)


def test_rdma_rejects_wrong_explicit_session():
    source = pl.parse_program("""@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pld.DistributedTensor[[1, 64], pl.FP32],
               src: pld.DistributedTensor[[1, 64], pl.FP32], peer: pl.Scalar[pl.INT32]):
        ctx = pld.system.get_comm_ctx(src)
        first = pld.system.make_session(ctx, engine=pld.CommEngine.RDMA)
        second = pld.system.make_session(ctx, engine=pld.CommEngine.RDMA)
        dst, event = pld.tile.get_async(dst, peer, src, first)
        ok = pld.system.wait_event(event, second)
""")
    with pytest.raises(ValueError, match="same session|producing session"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)


def test_rdma_reuses_session_across_peers_and_mixed_completion():
    source = pl.parse_program("""@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pld.DistributedTensor[[1, 64], pl.FP32],
               src: pld.DistributedTensor[[1, 64], pl.FP32], peer: pl.Scalar[pl.INT32]):
        ctx = pld.system.get_comm_ctx(src)
        session = pld.system.make_session(ctx, engine=pld.CommEngine.RDMA)
        dst, first = pld.tile.get_async(dst, peer, src, session)
        pld.system.defer_wait_event(first, session)
        dst, second = pld.tile.get_async(dst, peer + 1, src, session)
        ok = pld.system.wait_event(second, session)
""")
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)
    mlir = codegen.PTOCodegen().generate(optimized)
    assert mlir.count("= func.call @pypto_rdma_make_session(") == 1
    assert mlir.count("= func.call @pypto_rdma_get_f32(") == 2
    assert "func.call @pypto_rdma_defer(" in mlir
    assert "func.call @pypto_rdma_wait(" in mlir


def test_rdma_tensor_put_destination_alias_reuses_workspace_session():
    source = program(
        "put",
        "defer",
        extra="""dst, next_event = pld.tensor.put_async_event(dst, peer + 1, src, engine=pld.CommEngine.RDMA)
        pld.system.defer_wait_event(next_event)""",
    )
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)
    mlir = codegen.PTOCodegen().generate(optimized)
    assert mlir.count("= func.call @pypto_rdma_make_session(") == 1
    assert mlir.count("= func.call @pypto_rdma_put_f32(") == 2


@pytest.mark.parametrize("direction", ["put", "get"])
def test_rdma_contiguous_window_view_preserves_offset(direction):
    source = pl.parse_program(f"""@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pld.DistributedTensor[[1, 96], pl.FP32],
               src: pld.DistributedTensor[[1, 96], pl.FP32], peer: pl.Scalar[pl.INT32]):
        target = pl.tensor.view(dst, [1, 64], offsets=[0, 16])
        source = pl.tensor.view(src, [1, 64], offsets=[0, 16])
        target, event = pld.tensor.{direction}_async_event(target, peer, source, engine=pld.CommEngine.RDMA)
        pld.system.defer_wait_event(event)
""")
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)
    mlir = codegen.PTOCodegen().generate(optimized)
    assert f"@pypto_rdma_{direction}_f32" in mlir
    assert "pto.addptr" in mlir


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize("completion", ["wait", "defer"])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_rdma_native_adapter_ptoas(tmp_path, direction, completion, planner):
    if not find_ptoas_binary():
        pytest.skip("PTOAS is required for native adapter compilation")
    with passes.PassContext([], memory_planner=planner):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(
            program(direction, completion)
        )
    source, output = tmp_path / "rdma.pto", tmp_path / "rdma.cpp"
    addressed = planner == passes.MemoryPlanner.PYPTO
    source.write_text(codegen.PTOCodegen().generate(optimized, emit_tile_addr=addressed))
    level = "level3" if addressed else "level2"
    _run_ptoas(str(source), str(output), ["--pto-arch=a3", f"--pto-level={level}"])
    assert f"pypto_rdma_{direction}_f32" in output.read_text()
    func = next(f for f in optimized.functions.values() if f.name == "kernel")
    (tmp_path / "rdma_kernel.cpp").write_text(_generate_kernel_wrapper(func, output.read_text()))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
