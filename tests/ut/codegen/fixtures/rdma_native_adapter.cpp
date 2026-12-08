/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#include "backend/rdma/rdma_event_kernel.h"

extern "C" __global__ __aicore__ void rdma_native_adapter_probe(__gm__ int64_t* args, __gm__ int64_t* context,
                                                                __gm__ float* dst, __gm__ float* src) {
  using Scratch = pto::Tile<pto::TileType::Vec, uint8_t, 1, 512>;
  Scratch scratch;
  // This standalone compile fixture owns its complete UB allocation.
  pto::TASSIGN(scratch, 0);
  auto state = simpler::rdma::task_events(args);
  auto session = simpler::rdma::make_session(state, context, scratch);
  auto a = simpler::rdma::submit<true>(session, scratch, context, context, dst, src, 256, 1);
  simpler::rdma::defer(a, session);
  auto b = simpler::rdma::submit<false>(session, scratch, context, context, dst, src, 256, 1);
  (void)simpler::rdma::wait(b, session);
}

// Instantiate the original combined SDK entry points as well: splitting the
// common submit core must preserve their default submit-and-defer contract.
extern "C" __global__ __aicore__ void rdma_legacy_checked_probe(__gm__ int64_t* args,
                                                                __gm__ int64_t* context) {
  pto::Tile<pto::TileType::Vec, uint8_t, 1, 256> scratch;
  pto::TASSIGN(scratch, 256);
  auto state = simpler::rdma::task_events(args);
  const RdmaTransferArgsV1 request{reinterpret_cast<uint64_t>(context), 1, 0, 0, 256, 0};
  (void)simpler::rdma::rdma_put_async_checked(state.context, request, scratch, 0);
  (void)simpler::rdma::rdma_get_async_checked(state.context, request, scratch, 0);
}
