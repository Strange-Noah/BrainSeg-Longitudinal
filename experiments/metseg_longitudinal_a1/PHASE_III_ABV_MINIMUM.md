# Phase III 主线最小矩阵

| 工作线 | 第一个比较 | 可复用资产或当前依赖 |
| --- | --- | --- |
| III-A 真实历史 | A0 零 prior、A1 L0 历史预测、A2 L0 历史 reviewed mask。当前 MRI、历史 T1c、Axial 模型和阈值一致 | P01 以外预筛得到同一独立 Validation 患者的两个相邻对。六个原 A0/A1/A2 归档对象均定位到私有 R2，并与既有验收 SHA 引用一致。按当前科学指纹核定可复用性。独立 Train 预筛对尚缺可核定基线及历史预测缓存 |
| III-A 纵向身份 | A3/A4 仅在双读者及裁决定稿后开展 | A0/A1/A2 可先作访视级 L/C/S 观察，身份不清的病灶保持 ambiguous |
| III-B | 先做 Probability-only 和 Probability+Shape，再加 History | 复用 137 候选用于接口核验。新增数据以 Train 独立患者扩库，先冻结候选生成与特征，再用独立验证患者报告 FP 预算下的动态 FROC 和弱病灶恢复。Temporal、Anatomy/Hessian、Multi-view 按冻结矩阵逐组加入 |
| III-V-II | A0 缓存对照，分别屏蔽 PRIOR_T1c 和联合屏蔽 TUBE+BLOB，保持当前 MRI、权重、TTA 与阈值不变 | 先跑成对的最小干预。逐输入检查复用身份。后续只有机制证据支持时再拆开 TUBE/BLOB 或执行邻域消融 |
| 配准 | L0 暂定 | 只有空间敏感性或真实历史实验显示可修复且具有下游增益时重启配准筛选 |

上述缓存回收均不启动 GPU。两个观察对来自同一独立患者，不能作为两个独立受试者。III-B 的交叉验证按患者分组，P01 不用于冻结阈值或独立泛化评估。冻结权重的 V-II 输入干预只解释输入依赖。未启动 V-III 训练或 Swin 推理。

[已有读者包与控制](READINESS.md) · [III-B/V 特征及训练边界](PHASE_III_BV.md)
