# P01 P3–P5 Kaggle 云端执行验收

## 发布包比对

| 项目 | 已完成 P01 r2 | P3–P5 未观测执行 |
| --- | --- | --- |
| Kaggle 私有输入版本 | 1 | 2 |
| 发布 Notebook 内嵌 envelope SHA-256 | `129f4c2c51555b160213bfbb94d187a776e3d5ed0d7ac959f56b4a3dd3a04b8b` | `157a6fbcdf8d9ffd73e72ca9d781aaa5d6b64881b0eb411ca897c69f0c4a10ae` |
| 发布清单独立回读 | SHA-256 与 Notebook 一致 | SHA-256 与 Notebook 一致 |
| 科学对象授权到期（北京时间） | 12 月 9 日 09:40:47 | 12 月 11 日 03:00:52 |
| 发布设置 | 私有、GPU、允许网络、3600 秒应用上限 | 私有、GPU、允许网络、3600 秒应用上限 |
| 实际 GPU 证据 | R2 确认双 T4 及 P1/P2 首次前向 | Kaggle 保存日志和空 R2 执行前缀。实际 Interactive 挂载版本、启动参数和故障位置无法确定 |

两版共享的 9 项输入逐一哈希一致，包括运行包、运行包清单、当前 MRI、历史 T1c 和两个权重。诊断提示及科学冻结文档随条件变化。五份内嵌控制模块均有修订，旧版成功的推理 worker 和运行包仍沿用。公开状态的 Quick Save 完成仅证明版本发布。 

[已完成 P01 r2](https://www.kaggle.com/code/mathewzhou/novo-metseg-p01-prompt-20261209-r2) · [P3–P5 旧 Notebook](https://www.kaggle.com/code/mathewzhou/novo-metseg-p01-refinement-20261210-r2)

## 真实 CPU Batch

独立的第一格使用 Python 标准库和作用域限定到具体回执对象的短期授权。相同发布包预留独立 attempt 槽位，条件 PUT 确认所有权。每个阶段立即由 Notebook 读回比对，随后由外部客户端再次读回。CPU 批作业的科学授权为 6 小时，诊断授权为 8 小时。两组授权独立签发。

北京时间 12 月 10 日 23:51:34 左右写入 `CELL_STARTED`，比旧式执行锁提前 3.27 秒。之后依次写入 `MOUNT_VERIFIED`、`ENVELOPE_VERIFIED`、`RUNTIME_READY`、`CPU_ACCEPTED`。首尾用时 43.96 秒。官方 Batch 日志中各阶段各出现一次，Kaggle 终态为 `COMPLETE`。

真实 Kaggle 进程验证了私有挂载文件和发布 envelope 内容，完成控制模块导入，下载并逐项校验 14 份冻结资产，正确解包 runtime，并重新计算 P3/P4/P5 的完全一致前向指纹。provider 回读的两格源码、私有挂载和 CPU 配置均与上传包一致。该验收实际看到 0 张 GPU，未执行模型前向。GPU 路径预留 `CUDA_READY` 与 `FIRST_FORWARD` 回执。

独立回读的 `CPU_CLOUD_ACCEPTANCE.json` SHA-256 为 `102784c18ce35b3b1c2f78a67a37a2d0ded13e5d6ec3fa33f3fc1c86031cbddd`。历史发布对照记录 `COMPARE_PUBLIC.json` SHA-256 为 `6f2783a54370677768d77f23fdd58032af14152904c636d09d8fa54656621a0f`。两份记录及逐阶段回执保存于私有 R2 的 `prompt-refinement-v1/private/recovery/real-kaggle-cpu/p35-kaggle-cpu-20261211-a1/`。云端验收包的执行源码指纹绑定了启动探针、bootstrap、内嵌控制模块和发布工具。

[Kaggle CPU 验收](https://www.kaggle.com/code/mathewzhou/novo-metseg-p35-cpu-accept-20261211-a1)

## 正式计算状态

P3/P4/P5 的患者前向仍为 0/3。GPU 预留为 0，本轮新增 GPU 会话为 0。旧授权的支出无法逐会话核定，按项目规则收束。取得新累计预算后，以通过真实 CPU 验收的两格发布包启动唯一 Batch，保留诊断授权和科学授权的不同到期时间，并核对 `CELL_STARTED`、`CUDA_READY`、`FIRST_FORWARD` 后再判断计算健康。P0/P1/P2 及已验收的 A0/A1/A2 历史缓存直接复用。

[已验收历史对照](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/31f8f4510bd4003965679b5a6d28463b68a15e8d/experiments/metseg_longitudinal_a1/P01_EXECUTE_CPU_REPORT.md)
