# 硬件验证记录（R6 delta-01 · D06，V100）

> 约束：先只读探测；保持 MT-Pruning 研究队列优先；只能在 GPU 空闲时经 xModel-Ext 做有界真跑；禁止停止已有研究训练、禁止抢占 GPU、禁止绕过数据准入、禁止修改既有训练结果。机器可读记录：`v100-probe.json`（含原始输出）。

## 1. 只读探测（2026-12-27 21:25 CST，`cc@192.168.100.200`）

```
0, Tesla V100-SXM2-16GB, 4529 MiB, 16384 MiB, 31 %
2380204, /home/cc/venvs/mt-r39-dense-r1/bin/python, 4526 MiB
2380113  bash .../lease-idle-baseline.sh run --holder mt44 --project mt-pruning-platform --batch dev-mobile --kind gpu --max-minutes 175 --unit mtstudio-job-54ff31f005ad -- ... decode.py .../eval/mobile/m96
2380085  /usr/bin/python3 -Bu dispatch.py gpu
1108599  python3 tests/ui/integration/r45_t05b_browser_service.py --mode df13 --approve-gpu --port 8765 ... (r451-acceptance-hymt-1.8b)
```

GPU 0 正被 MT-Pruning 研究队列占用（`mt44` 租约，`--max-minutes 175`，自 21:20:01 CST 起），同时还有 Hy-MT3 1.8B 的 r451 验收服务常驻。探测只执行了 `nvidia-smi` 与 `ps`，未启动、停止或修改主机上的任何东西。

## 1b. 复探（同一只读命令，主机时间）

| 主机时间 | GPU | 占用进程 / 租约 |
|---|---|---|
| 2026-12-28 01:35:31 CST | 3979 MiB / 16384 MiB，45 % | `mt44`，batch `dev-legacy`（租约刚开始 36 s，max 175 min） |
| 2026-12-28 03:57:26 CST | 8809 MiB / 16384 MiB，72 % | `mt44`，batch `m96s1`（已运行 59 min，max 175 min） |
| 2026-12-28 04:34:49 CST | 8811 MiB / 16384 MiB，100 % | `mt44`，batch `m96s1`（已运行 1 h 36 min，max 175 min） |
| **2026-12-28 06:24:38 CST（回执前最后一次）** | **4529 MiB / 16384 MiB，27 %** | `mt44`，batch `dev-mobile`（新租约，已运行 7 min 47 s，max 175 min） |

研究队列在一个租约结束后立刻续下一个批次（`dev-mobile` → `dev-legacy` → `m96s1` → `dev-mobile`），从首次探测到最后一次探测（约 9 小时）GPU 没有空闲过。原始输出见 `v100-probe.json` 的 `re_probes`。

## 2. 结论

| 项 | 状态 | 说明 |
|---|---|---|
| V100_1_8B（Hy-MT3 1.8B 阶段 1 有界真跑） | **BLOCKED** | GPU 被研究队列占用；按约束不抢占。未启动任何运行，没有 execution_plan_id / task_id / 步数 / loss / tokens / 显存 / checkpoint / 评测记录可报 |
| V100_7B（阶段 2） | **BLOCKED** | 同上 |
| FORMAL_FIT（正式数据准入） | **BLOCKED** | 发行方正式 FIT 凭证与 HMAC verifier 配置不在本轮范围（本轮闭环使用的是测试签发的 FIT 凭证） |
| MODEL_QUALITY | **NOT_RUN** | 没有任何 GPU 训练，不作任何质量提升声明；CPU 闭环里的 tiny llama 指标不是质量证据 |

## 3. 恢复与最小复验

- 等 `mt44` 租约到期（最长 175 分钟）且队列空闲后重新探测；空闲时只经 xModel-Ext 派发（已登记的 V100 环境 + `native_hf` + 07B 租约），不使用独立脚本、不手动回填结果，并记录 execution_plan_id / task_id / params / optimizer steps / loss / tokens / tokens·s⁻¹ / 峰值显存 / checkpoint / eval / logs。
- 复验命令：`ssh cc@192.168.100.200 "nvidia-smi --query-compute-apps=pid,used_memory --format=csv; ps -eo pid,etime,cmd | grep -E 'lease-idle|dispatch.py gpu' | grep -v grep"`
- 终稿前的再次探测结果见 `delivery.md` 的 HARDWARE_STATUS。
