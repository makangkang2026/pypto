# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native RDMA event artifact contract shared by codegen and runtime loading."""

RDMA_EVENT_ABI = 1


def validate_rdma_event_abi(value: object, platform: str) -> None:
    """Reject incompatible fresh, from-dir and prebuilt event artifacts."""
    if value is None:
        return
    if type(value) is not int or value != RDMA_EVENT_ABI:
        raise ValueError("Unsupported RDMA event adapter ABI; regenerate the artifact")
    if platform != "a2a3":
        raise ValueError("RDMA event artifacts require the A3 hardware backend")
