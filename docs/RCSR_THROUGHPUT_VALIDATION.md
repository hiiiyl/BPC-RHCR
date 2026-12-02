# 对完整 RCSR 的吞吐量与安全验证

## 设计

- RCSR 使用固定上游提交 `046e98c34411e0ff864ccdfa29079e79ceafe3e8` 的 Task-History、goal release、前向参考控制和两步提交。
- DG 使用相同的任务池和 sticky assignment 规则。对空闲 UAV 的新任务匹配，以延迟因果后验下，到任务服务区域的期望图距离为成本。已有分配不抢占。
- DG 保留 0.05 的连续风险预算和原有有序离散执行过滤。过滤前冲突预测阈值设为 0.25。所有臂保留按旧 0.05 口径记录的过滤前超预算指标，并单列各臂实际采用的策略阈值。
- 过滤前冲突计数涵盖被离散安全过滤器拦下的尝试。连续风险涵盖机间接近、障碍与边界事件。两者分别统计。
- 连续碰撞和近失使用共同的 PD 执行回放统计。修复了障碍接触检测在候选格下边界漏查相切格的问题。实际任务服务仍以离散执行状态为准。
- 复用同一规划周期内的物理滚动前缀和随机带，并跳过几何上不可能接近的配对。必要的预测事件和预算阈值保持一致。

## 数据冻结

开发种子为 9402–9407。先比较了仅更换任务分配、加入服务进度和前向快捷路径、以及分开设置过滤前与连续风险阈值的版本。正式面板冻结 DG 和完整 RCSR 两臂，使用未参与调参的种子 73000–73029，6／12／18 架 UAV，2／4／6 步延迟，120 步，共 540 个回合。同一种子和机群下面的六个比较单元共享随机带。每个回合保留实际代码、上游固定来源及随机带散列。

主要终点是每执行步完成的任务数。比较根据同种子、同机群规模、同延迟配对，总体以种子为聚类单位进行 5,000 次 bootstrap。按机群与延迟的分层结果同时报告。安全接触、近失、干预、响应时间、起点误差、风险校准和每执行步 CPU 开销作为次要终点。

## PowerShell 复现

```powershell
python -m pip install -e ".[experiment,test]"
$env:PYTHONPATH = "src;../RCSR-RHCR/experiments/simulator/src"
$env:RCSR_REPO_ROOT = (Resolve-Path ../RCSR-RHCR).Path
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m pytest -q
$seeds = 73000..73029
python scripts/upgrade_experiment.py --output ../heldout-73000 --seeds @seeds --fleets 6 12 18 --delays 2 4 6 --arms RCSR DG --steps 120 --workers 13
python scripts/summarize_upgrade_experiment.py ../heldout-73000 --verify-source --upstream-root $env:RCSR_REPO_ROOT
```

