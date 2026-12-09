# P01 P3–P5 执行恢复

## 运行证据

2026 年 12 月 9 日发布 Kaggle 版本 1，固定目录 `/tmp/metseg-prompt` 已存在时可复现 `FileExistsError`。版本 2 的 Quick Save 改为逐次创建临时目录。按官方 SDK 的 session ID 接口读取 380276451，返回 HTTP 200 和 807 字节 Notebook 转换日志，内容与版本 2 的保存日志一致。该接口未提供 Interactive 单元格 traceback。固定目录冲突是已复现的缺陷，无法用该运行 ID 的日志验证每次交互报错是否源自同一个缺陷。

原执行 R2 前缀没有 session claim、GPU ready、worker 阶段、结果对象、完成回执或终态。版本 2 的 Kaggle `COMPLETE` 来自 Quick Save。授权对象有明确时限，版本 2 的最晚安全启动时间为 12 月 9 日 20:28（北京时间）。

## 修复

科学前向指纹、执行 ID 和临时 attempt ID 独立记录。短期授权及执行锁在 GPU 检查前验证。启动阶段保留脱敏的错误类别和调用位置。授权失效时保留平台日志或 Notebook 文件证据。下载完成并核对 SHA-256 后才准入运行包。同一 wave 的 worker 独立结算，受共享截止时间与收束预留约束。

结果提交先保存绑定执行、前向和结果 SHA-256 的不可覆盖意向，再持久化结果并回读，最后提交正式回执。现有结果缺回执时，需要精确意向、原生网格、支持索引、有限 logits 及结果哈希一致才补齐。无充分来源的孤立对象留存原处。

## 验收

16 项 CPU 测试通过。实际 Notebook 打包入口使用真实冻结控制源码和 14 份验收输入，在本地传输夹具中重建完全相同的条件指纹并走到终态。测试故意给出不足预算，三个单元保持 pending。GPU 分配及对象传输由 CPU 夹具模拟。故障注入覆盖重复启动、合法新执行、授权失效、下载截断、控制导入失败、计划失败、并行部分成功、孤立结果恢复和预算不足。

真实 worker 使用冻结 runtime 和 epoch 04/06 权重在三个合成提示条件上完成 FP32 CPU 前向，三个 NPZ 均通过原生 affine、形状、支持索引和有限 logits 检查。工作器回执 `private/recovery/REFINEMENT_WORKER_CPU_ACCEPTANCE.json` 的 SHA-256 为 `3c2aa0b01fbcc9589994966fa51dcd83643f28667aedd41d276b7bf2e7be5eb1`。这些输出属于非患者 CPU 合成验收。

官方 session ID 日志已经独立回读。私有 R2 对象 `private/recovery/run-380276451-provider.redacted.log` 的 SHA-256 为 `2ed3b195e98de952b07d20dd2194c19b9d8045d851d2a0c80bfaf1569920d72b`。

## 资源与科学状态

原授权为一次免费双 T4 会话，上限 60 分钟和 2 名义设备小时。发布前 Kaggle 账户用量为 6.45 小时，12 月 10 日核验为 7.55 小时，当前 GPU 预留为 0。账户差额无法归因至单一 Interactive 执行，也不能换算成本研究剩余名义设备小时。前一轮已经手动启动，缺少可验证的剩余会话预算，因此本次恢复没有启动额外 GPU 作业。取得平台可核验的原运行消耗或新的明确总预算后才可提交恢复。

P3/P4/P5 三臂均缺实际概率和结果回执。原 P0/P1/P2 冻结归档继续可用。真实历史 A0/A1/A2 的六份归档已独立回读，两对相邻随访来自同一患者。匹配 FP 预算下检出无改善，第二对的 A1/A2 出现较多 FP 和共同病灶轮廓下降。详见 [缓存及评分报告](P01_EXECUTE_CPU_REPORT.md)。

[历史 Kaggle Notebook](https://www.kaggle.com/code/mathewzhou/novo-metseg-p01-refinement-20261209-r1) · [固定科学源码](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/d8b714755cfe450c6bfd7d457c50cb8a19a622f9)
