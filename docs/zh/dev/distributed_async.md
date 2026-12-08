# 异步传输校验（Async Transfer Validation）

`pld.tensor.put_async` 和 `pld.tensor.get_async` 在 A5 后端下降为按 dtype 后缀命名的
外部 helper 调用（`pypto_urma_{put,get}_async_<dtype>`）。helper 会同时校验两端张量的
范围与通信窗口，通过 IR `engines` 字段申请 URMA workspace，并复用现有运行时入口提交；
它从不轮询。完成由所属任务拥有：提交时会注册该请求的完成条件，因此后续以目标为
输入的任务要等传输完成后才会被释放。
远端端点（`put_async.dst` 或 `get_async.src`）必须是窗口绑定的 `DistributedTensor`。
本地端点（`put_async.src` 或 `get_async.dst`）可以是普通 `Tensor`，也可以是另一通信域的
`DistributedTensor`。两端都必须采用稠密行主序（dense row-major）布局。
调用方需提供 URMA 可访问的内存；该接口不会自动注册 MR 或引入暂存。
结果保留 `dst` 的类型并与其共用存储；算子返回不代表传输完成。

adapter 符号与 C++ 元素类型复用公共 dtype 转换。

- Python builder 要求 `engine=pld.CommEngine.URMA`（也是默认值）。
  整数、浮点数、布尔值、字符串及其他枚举在整数转换前即被拒绝。
  原始 IR 将 engine 存储为整数 `1`。
- `peer` 必须是整数/index 标量。负的常量 rank 会被拒绝；
  该检查不保证通信域内运行时 rank 的边界合法。
- `dst_offsets`、`src_offsets` 和 `shape` 必须一起提供。区域在两端都必须连续：
  跳过传输形状开头已知等于一的维度，再要求第一个非单元素维度之后的各维取满。
  动态长度可能大于一，因此不能跳过。
  所以 `[16, 64]` 中的 `[1, 32]` 和 `[2, 4, 64]` 中的 `[1, 2, 64]` 连续，
  而对应的 `[2, 32]` 和 `[2, 1, 64]` 不连续。

## A5 TMR 上的显式 session Scatter GET 与 Gather PUT

`pld.tile.get_async(dst, peer, src, session)` 提交一个连续区间，支持 1 字节到 256 MiB（含边界）。helper 在 task 的 GM 临时缓冲中填入一个 ScatterSegment 和一个 ScatterSource，再调用 Simpler 组合接口完成提交和登记。每个物理 AIV 独占一条描述符缓存行。session 属于发起请求的 AIV，从源窗口所属通信域获取 URMA workspace。事件配对要求见[分布式算子文档](distributed_ops.md)。

`src` 的完整字节区间须落在 session 所属通信域为 `peer` 注册的内存区内。
本地 `dst` 可以是普通设备 GM 或其他通信域的窗口。

`pld.tile.put_async(dst, peer, src, session)` 是其镜像，复用同一个发射器、同一条描述符缓存行以及相同的事件配对规则。两个适配器均通过引用使用发起请求的 AIV 的原生 session，并根据 PTO-ISA 分配的队列组选择描述符槽位。session 从 `dst` 所属通信域获取 URMA workspace，远端偏移量也取自 `dst`。`dst` 的完整区间须落在该域为 `peer` 注册的 MR 内。`src` 可以是普通本地 GM 或任意通信域中本地可读的窗口。对于这两种源类型，编译器在提交前对可能与源别名的写入进行排序。尚未同步的 MTE3 Tile 写入需要 GM 栅栏。无法确定写入效果时，编译器保留整缓存维护和 GM 栅栏。描述符发布使用独立的同步。

每个 Gather PUT 请求最多传输 256 MiB。超过此上限的固定 extent 会在编译期报错。对于动态 extent 和 view offset，调用方必须确保运行时字节数不超过此上限，且两个端点的访问范围均有效；适配器不会执行运行时容量或边界检查。

## 支持的 tensor 异步传输

| 维度 | 当前支持 | 尚未支持 |
| ---- | -------- | -------- |
| 算子 | `pld.tensor.put_async` / `get_async` | PTOAS 原生异步算子 |
| 引擎 | 仅 URMA（`pld.CommEngine.URMA`）；SDMA/RDMA 按名称拒绝 | URMA / SDMA / RDMA 选择 |
| 目标 | A5（Ascend 950）InCore/AIV body | helper ABI 移植后的其他目标 |
| 载荷 | 每次调用一个连续区域；运行时在内部拆分超过 256 MiB 的传输 | 多 SGE / scatter-gather 列表 |
| 完成 | 所属 AIV task（正常完成 + 已注册的异步条件）；producer `InOut` → consumer `In` | 显式 event、`wait`/`test`、按请求释放 |
| 注册 | 远端为窗口绑定的 `DistributedTensor`；本地可为普通 `Tensor` 或属于另一通信域 | 自动 MR 注册 / 隐式暂存 |
| 源生命周期 | 调用方在传输 task 退役前不得覆盖 `src` | 运行时管理生命周期 |
| 远端可见性 | 接收方仍需现有的跨 rank notify/wait 协议 | 完成序的远端消费 |

**使用模式。** 传输必须在拥有目的地的 InCore body 中执行。目的地是 producer 的
`InOut` 输出，后续 task 以 `In` 消费：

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

算子返回**不**代表字节已经移动。消费者对 `data` 的 `In` 依赖才是排序点；
在该 task 退役前不得覆盖 `src`。生产者任务可以在提交前后执行其他计算，但在传输未完成前不得覆盖 `src`。远端消费者仍需要现有的跨 rank notify/wait
协议：本地 task 完成只排序发起方，不排序对端的读取。

**ABI 说明。** `CommContext` 为 1104 字节，包含四个工作区引擎（workspace engine）槽位：
SDMA、URMA、RDMA、CCU。CCU 槽位扩展了此前的 1088 字节布局，rank 和 window 的偏移保持不变。
该变化是全局的（包括 A2/A3 构建），codegen 与 runtime 必须一起
升级。异步 helper 通过 `comm_workspace<CommWorkspaceKind::URMA>(*ctx)` 读取
URMA workspace，并要求通信域申请 `workspace_engines=("urma",)`。
`MaterializeCommDomainScopes` 将该需求追踪到远端 buffer，并与 MTE buffer 分到不同域；
同一分配同时被两类原语使用时直接报错。

**失败诊断。** 容量按 `分配 >= 窗口视图 >= 传输区域` 传递地约束。窗口具化时，
其连续布局字节数（`product(shape) * dtype_bytes`）必须不超过分配的逻辑大小；即使程序只访问前缀，
过大的视图也会被拒绝。槽位的物理 cache-line 对齐填充不能通过视图访问。verifier
还拒绝非窗口的远端端点、非连续区域、缺少 offset/shape 参数、负的常量 peer、非法 engine，
以及不满足其端点视图的传输区域。符号化的视图或槽位大小在 host 执行 window 声明时检查，早于其消费者。
生成的 helper 在运行时拒绝非法 peer（`peer < 0`、`peer >= nranks` 或
`peer == rankId`）、越界的端点或窗口字节范围、为零/未对齐的字节数以及缺失的
workspace。所有失败都是显式的；不存在静默的 SDMA/RDMA 回退。

**兼容性。** 返回类型（`dst`）与完成保证保持稳定。容量校验不改变生成 kernel 的
ABI；符号化的视图/槽位大小在 host orchestration 中检查。静态窗口声明现在会在编译期
校验，因此窗口视图超出其后备分配的现有程序会被拒绝，而不是继续编译。显式 session GET 的支持范围见上文。核内 `wait`/`test`、PTOAS 原生 lowering 和多 SGE 传输属于后续工作。

## A3 RDMA session/event 接入

A3 InCore 使用 `pld.tensor.put_async_event/get_async_event(dst, peer, src,
engine=pld.CommEngine.RDMA)`，返回 `(dst 的别名, event)`。dst 为读写，src 为只读。
每个 event 必须在同一分支、同一循环迭代内恰好 wait 或 defer 一次；直接在
HOST、CHIP、SPMD 提交 RDMA 会报错。原有只返回 dst 的 put_async/get_async 保留 URMA 合同。

Tile 层显式调用 `pld.system.make_session(ctx, engine=pld.CommEngine.RDMA)`，再把
session 传给 `pld.tile.put_async/get_async`。同一 AIV invocation 可多次使用 session，
每次单独提供 peer。Tensor 层按需补 session；正常内存规划分配 512 字节 UB 空间，
其中后 256 字节用作原生 scratch，保证分配从 UB0 开始时仍满足 ISA 非空地址要求。
生存期延续到最后一个完成操作，不在用户内核里固定使用 UB 地址 0。

两端必须是同一 RDMA-only DEVICE 域内已注册的连续 GM 视图，dtype 一致。
默认 QP 0，地址和长度满足 64 字节对齐，长度为正且不超过 INT32_MAX。
既有 Tensor/view lowering 计算 start_offset 和命名窗口偏移，adapter 再用
真实 peer MR 基址加远端偏移，不重复累计偏移。不增加 Host 发包、staging 或批处理。
GM 子范围用 `pl.tensor.view(window, [1, count], offsets=[0, offset])` 表达；InCore 中的
`pl.slice` 会下降为 Tile 加载，不能把加载结果用作已注册的 RDMA 端点。

wait_event 在当前 AIV 执行 ISA 原生 event.Wait(session)，返回 BOOL；失败同时登记
task 错误，不能放行消费者。GET wait 成功后可在同核读取 dst。
defer_wait_event 才登记真实完成条件；AICPU 在该 AIV FIN 后接手，并在核成功且全部
deferred 请求成功后放行后继。提交不隐式 defer。各 session 共用 AIV 调用内的待处理
event 计数，在提交前保留完成跟踪容量。

native adapter 随业务 AIV 编译，并静态检查 runtime helper ABI；复用 Simpler 已有的
非消费式 checked 提交核心和 IN_DIE token。原 SDK checked wrapper 保持提交并移交的
合同。编译使用完整 SDK flags，需启用既有 RDMA workspace 能力；不支持时明确构建失败。

`compiled.prepare(rdma_config=...)` 接收 Simpler RdmaConfig 或其字段映射，统一投影到
生成域、persistent 域和外部域；`worker.create_comm_domain(..., rdma_config=...)`
可以覆盖外部域配置，参数校验复用 Simpler。Host 只准备资源和调度任务。

编译通过不代表实机通过。后续验证需覆盖 GET 同核 wait/消费、defer 后继消费、窗口
canary、连续请求及 CQ 绕回。独立 task 共享物理 CQ 的并发交接仍是 URMA/RDMA 共同待
验证项，不引入 FIN 前 AICPU 进度服务或 RDMA 私有队列锁。

激活项目环境和匹配的 CANN SDK 后，可复现本地编译检查：

```bash
export PYTHONPATH="$PWD/python"
export SIMPLER_ENABLE_PTO_RDMA_WORKSPACE=1
# 先将 PTOAS_ROOT 指向工具链固定版本的 PTOAS 安装目录。
bash tests/scripts/build_rdma_development.sh
bash tests/scripts/verify_rdma_development.sh /path/to/runtime-pinned-pto-isa
```

脚本覆盖两种内存规划、GET/PUT 和 wait/defer，并通过正式 PyPTO/SDK 编译入口生成
完整设备 ELF。JUnit 和 ELF 保存在 `build/rdma-native`。分布式 `--codegen-only`
检查准备 256 B、4 KiB、64 KiB 的双 rank PUT/GET 程序，覆盖同核 wait/消费与 defer 后继消费。
PUT 的远端目的数据在两个 rank 均结束后核对；本地后继只读取不变的源数据，
因为本地完成不能证明对端发起的 PUT 已经结束。
这些是编译检查；拿到已分配的空闲设备后，去掉 `--codegen-only` 才是实机验收。
先在队列外构建完整重放产物，再将单个用例提交为一次设备任务：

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

`test_registered_rdma_tile_events` 用例在 256 字节下覆盖显式 Tile session 的
PUT/GET 和两种完成模式；Tensor 用例还覆盖 4 KiB、64 KiB。每个用例复用已注册窗口
执行三轮，校验数据、未修改的源以及两侧各 64 字节的 canary。
未启用既有 RDMA overlay 开关时，实机用例按能力缺失跳过；专项验收必须显式启用并要求零跳过。

`--rdma-prepared-dir` 必须包含完整 binary manifest；缺少时直接失败，不在占卡期间
回退到编译。其余大小和等待模式分别提交，单个用例结束后由队列释放设备。
