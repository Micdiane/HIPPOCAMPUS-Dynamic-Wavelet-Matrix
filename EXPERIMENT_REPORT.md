# Hippocampus DWM Memory 检索实验报告

## 1. 背景与目标

本实验基于论文 *Hippocampus: An Efficient and Scalable Memory Module for
Agentic AI* 的核心思路，实现一个可用于 Agent 上下文管理的长期记忆模块。
目标不是做完整 benchmark，而是验证该模块能否在真实 Agent 工作日志上完成：

- 无损 token-id 长期存储与重建。
- 基于 Signature DWM 的候选召回。
- Random Indexing 语义签名生成。
- Hamming-ball 检索。
- metadata `[start, end]` 区间索引。
- 候选召回后的 span validation。
- 与传统 grep / lexical 检索方式进行准召对比。

实现位于：

```text
/Users/bytedance/codes/HIPPOCAMPUS-Dynamic-Wavelet-Matrix
```

## 2. 当前实现概览

当前实现由 Python 编排层和 Rust 核心索引层组成。

Python 负责：

- 使用 `tiktoken` 将文本编码为 token-id stream。
- 优先使用 `encode_ordinary_batch()`，其次使用 `encode_batch()`。
- 管理 `MemoryEntry` metadata。
- 提供 `add_memory()`、`add_memories()`、`retrieve()`、`retrieve_context()`。
- JSON save/load。

Rust 负责：

- Content Dynamic Wavelet Matrix，用于无损 token-id 存储和 reconstruct。
- Signature Dynamic Wavelet Matrix，用于 signature stream 检索。
- 动态 bitvector 分层维护。
- bit-packed block + Fenwick tree rank/select 加速。
- `select(0)` 使用 zeros Fenwick tree，避免线性扫 block。
- Random Indexing signature 生成。
- `append_many()` bulk DWM 构建。
- Hamming-ball 检索。
- candidate span validation。
- 候选 ranking。

这意味着当前版本已经不是 Python fallback，而是强制依赖 Rust DWM。

## 3. 数据与评测口径

实验数据来自本地真实日志：

```text
/Users/bytedance/codes/walle/demo/iter_workspace_log.jsonl
```

该文件没有被提交到独立 Git 仓库。独立仓库中的真实日志测试通过环境变量指定：

```bash
HIPPOCAMPUS_ITER_LOG_PATH=/path/to/iter_workspace_log.jsonl
```

测试分三类：

1. 功能测试：
   - 构建 memory。
   - 检索上下文。
   - reconstruct 原文。
   - save/load 后继续检索。
   - Rust DWM `append_many()` 后验证 access/rank/select。
   - Rust Random Indexing batch deterministic 验证。

2. 小规模 smoke 检索：
   - 手写 5 条代表性 query。
   - 使用 expected substring 判断 top-k 是否命中。

3. 100 case 自动评测：
   - 从前 500 条真实日志中自动构造 100 个 query。
   - query 主要由 `tool_name`、`tool_args`、商品词、数字、字段词组成。
   - gold 是生成该 query 的原始 `log_id`。
   - 统计 `Recall@1 / Recall@5 / Recall@10 / MRR@10`。

需要注意：100 case 是 silver set，不是人工标注 gold set。它更偏向“能否找回同一条日志”，而不是“能否找回语义等价上下文”。

## 4. 性能结果

真实日志导入性能经历了几轮优化。

| 阶段 | 500 行导入耗时 | 说明 |
| --- | ---: | --- |
| 初始逐条动态 append | 约 116.8s | 每条 memory 逐 token 动态插入 DWM |
| Rust bulk DWM append | 约 9.1s | `append_many()` 后一次重建 DWM 层 |
| Rust RI + bulk DWM | 约 4.1s | Random Indexing 下沉 Rust，batch 生成 signature |

当前实测：

| 数据规模 | entries | tokens/signatures | ingest time | query time |
| --- | ---: | ---: | ---: | ---: |
| 200 行 | 200 | 33,055 | 0.672s | 9ms - 30ms |
| 500 行 | 500 | 227,977 | 4.093s | 66ms - 85ms |

结论：当前主要瓶颈已经不再是 DWM 动态构建，而是更大规模下的检索策略、ranking 和后续可能的持久化加载路径。

## 5. 5 条 smoke query 结果

在 200/500 行真实日志上，使用 5 条代表性 query：

| Query | 200 行结果 | 500 行结果 |
| --- | --- | --- |
| 黑虎虾 价格 108.8 | P@5=1.0, top1 hit | P@5=1.0, top1 hit |
| mobile_get_product_id 商品详情 | P@5=1.0, top1 hit | P@5=1.0, top1 hit |
| mobile_record_and_analyze_video 违规宣传 | P@5=1.0, top1 hit | P@5=0.8, top1 hit |
| 二手笔记本 商品ID product_id | P@5=0.6, top1 hit | P@5=0.8, top1 hit |
| 华为Matebook GT 14 商品详情 | P@5=0.8, top1 hit | P@5=1.0, top1 hit |

这说明在人工挑选的强意图 query 上，Hippocampus 当前召回比较稳定。

## 6. 100 Case 自动评测结果

使用前 500 条日志构建索引，从中自动生成 100 个 query，要求找回原始 `log_id`。

| 方法 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| Hippocampus DWM | 0.310 | 0.590 | 0.780 | 0.437 |
| grep exact phrase | 0.000 | 0.000 | 0.000 | 0.000 |
| grep AND terms | 0.430 | 0.760 | 0.920 | 0.573 |
| grep OR coverage | 0.430 | 0.760 | 0.920 | 0.573 |
| lexical tf-idf | 0.390 | 0.740 | 0.860 | 0.531 |

按工具拆分，Hippocampus 表现差异明显：

| Tool | 样本数 | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: | ---: |
| mobile_tap | 44 | 0.568 | 0.886 | 0.955 |
| mobile_get_product_id | 15 | 0.267 | 0.533 | 0.600 |
| mobile_back | 11 | 0.273 | 0.273 | 0.636 |
| mobile_quickstart_search | 9 | 0.111 | 0.333 | 0.444 |
| query_product_details | 5 | 0.000 | 0.200 | 0.400 |
| write_file / edit_file | 6 | 0.000 | 0.000 | 0.000 |
| mobile_record_and_analyze_video | 2 | 0.500 | 1.000 | 1.000 |

结论很直接：在这批自动构造 query 上，当前 Hippocampus DWM 不如 grep AND / OR 和 lexical tf-idf。

## 7. 为什么 grep 在 100 case 中更强

这批 100 case 的 query 大多由以下字段拼接而来：

- `tool_name`
- `tool_args.query`
- 商品词
- 数字
- id 字段
- `product_id`
- `current_report` 中的关键词

这类 query 本质上是 lexical lookup。比如：

```text
mobile_get_product_id 商品详情
二手笔记本 商品ID product_id
黑虎虾 价格 108.8
```

grep AND / OR 对这类任务天然占优，因为它只需要判断 token 是否出现在文本里。

Hippocampus 当前 ranking 的主要信号是 signature match，lexical overlap 只是辅助项：

```text
score = signature_match_score + 0.2 * lexical_score - distance_penalty
```

当日志中存在大量相邻、重复、模板化内容时，signature 相似度会把很多“语义接近但不是同一条”的日志放进 top-k。对 Agent memory 来说这未必完全错误，但对“必须找回原始 log_id”的评测口径会吃亏。

## 8. Memory 检索与 grep 检索的优劣

### 8.1 Hippocampus Memory 检索优势

Hippocampus 更适合以下场景：

1. 语义近似检索  
   用户 query 不一定包含原文关键词，但表达的是相近含义。

2. 长期上下文管理  
   memory 不是普通文本文件，而是 Agent 对话、工具调用、状态变化、工作记忆的连续 stream。

3. Token-level reconstruction  
   Content DWM 保存 token-id stream，可以无损还原原始上下文。

4. 压缩 signature stream 检索  
   Signature DWM 可以在紧凑整数流上做 Hamming-ball search。

5. 支持未来动态更新  
   当前 Rust DWM 已支持动态 bitvector 分层维护，后续可以继续做在线 memory 插入。

6. 支持候选验证  
   检索不是只看全局匹配，而是能在 memory span `[start, end]` 内验证候选。

7. 可与 metadata 结合  
   Memory entry 有 `speaker/tool/timestamp/extra`，适合做 Agent-specific ranking。

### 8.2 Hippocampus Memory 检索劣势

当前版本的弱点也很明确：

1. 对精确关键词任务不如 grep  
   如果 query 直接包含工具名、商品名、id、价格，grep/BM25 更直接。

2. ranking 还不够强  
   当前 lexical 权重偏弱，metadata 没有充分参与排序。

3. 对高度重复日志容易串扰  
   相邻任务日志、重复工具调用、模板化 `current_report` 会互相竞争 top1。

4. 自动评测中 top1 不够高  
   100 case 中 `R@1=0.310`，说明当前更像候选召回器，而不是最终精排器。

5. 参数仍需调优  
   `hamming_radius`、`min_match_ratio`、signature bits、RI window size 都会影响召回与误召。

### 8.3 grep / lexical 检索优势

grep 更适合：

1. 精确字段检索  
   例如 tool_name、product_id、商品 id、价格、文件路径。

2. 可解释性强  
   命中就是因为包含某些词，debug 简单。

3. 不需要构建复杂索引  
   小数据量下直接扫文本很方便。

4. 对自动构造 query 很强  
   本实验中 query 由原文 token 拼接，grep AND / OR 占明显优势。

5. 工程接入成本低  
   直接 `rg`、倒排索引、BM25 都可以快速上线。

### 8.4 grep / lexical 检索劣势

grep 的问题在于：

1. 不理解语义  
   query 换一种说法，或者没有共享关键词，grep 很容易漏召。

2. 不适合压缩长期上下文  
   grep 只是文本匹配，不管理 token budget，不知道上下文边界和 memory span。

3. 对 Agent memory 的结构利用有限  
   除非额外建 metadata index，否则 grep 不理解 tool、timestamp、speaker、task state。

4. exact phrase 很脆弱  
   本实验中 grep exact phrase 为 0，因为 query 是字段拼接，不会连续出现在原文中。

5. 难以直接做 token-level reconstruct  
   grep 返回的是文本片段，不能自然对齐 LLM token stream。

## 9. 工程结论

当前 Hippocampus DWM 更适合作为“长期记忆候选召回模块”，还不适合作为唯一检索器替代 grep/BM25。

在 Walle 的实际上下文管理里，更合理的方案是混合检索：

```text
候选召回 = Hippocampus Signature DWM recall
        + lexical/BM25 recall
        + metadata filter

最终排序 = signature score
        + lexical score
        + metadata score
        + recency / task-state score
```

推荐 ranking 方向：

```text
score =
  0.35 * signature_score
+ 0.40 * lexical_score
+ 0.15 * metadata_score
+ 0.10 * recency_or_task_score
```

其中 metadata_score 可以包含：

- tool_name 精确匹配。
- `tool_args` 字段匹配。
- product_id / id / price 等结构化字段匹配。
- timestamp 邻近。
- memory_id 顺序邻近。
- 当前 task / subtask 一致性。

## 10. 下一步建议

1. 增加 hybrid retriever  
   并联 Hippocampus DWM 与 lexical/BM25 候选池。

2. 加强 ranking  
   将 lexical score 从辅助项提升为一等信号。

3. 引入 metadata-aware scoring  
   对 tool、timestamp、product_id、task state 做结构化打分。

4. 建立人工 gold set  
   从真实任务中标注 100-300 个 query，评估语义上下文是否可用。

5. 分开评测两类任务  
   - exact lookup：工具名、商品 id、价格、文件路径。
   - semantic memory：意图、事件、状态、失败原因、历史决策。

6. 加 reranker  
   对 top-50 候选做轻量 cross-encoder 或 LLM rerank，提升 top1。

7. 扩大数据规模测试  
   目前只测到 500 条日志。后续需要测 1k、5k、10k 条日志下的 ingest、latency、memory footprint。

## 11. 总结

本次实验验证了 Hippocampus 风格 Memory 模块的核心工程可行性：

- Rust DWM 能完成 token stream 和 signature stream 的动态/批量维护。
- Random Indexing、Hamming-ball search、span validation 已经跑通。
- 真实日志上 top-k 召回具备可用基础。
- 导入性能从 500 行约 116.8s 优化到约 4.1s。

但从 100 case 对比看，当前版本还不能直接替代 grep/BM25。对于明确关键词检索，grep AND / OR 与 lexical tf-idf 更强；Hippocampus 的价值在于长期记忆、语义近似召回、token-level reconstruct 和 Agent 上下文管理。

因此推荐定位为：

```text
Hippocampus DWM = Agent memory semantic recall backbone
grep/BM25       = exact lexical recall backbone
hybrid ranker   = 实际上线检索层
```

这也是后续接入 Walle 上下文管理时最稳妥的方向。
