#!/usr/bin/env python3
"""500人规模专项测算 - 详细数据库成本拆解"""
import json

# ===== 基础参数 =====
user_count = 500
daily_conversations = 50
work_days = 22
months_accumulated = 6
dau_ratio = 0.6

# Token参数(来自v2模型)
daily_billed_input = 216760
daily_output = 59750
daily_raw_input = 241000
daily_search_extra = 34875
daily_cache_saved = 24240
daily_vectorize_tokens = 11000
avg_input_tokens = 1545  # 加权平均

monthly_billed_input_per_user = daily_billed_input * work_days  # 4,768,720
monthly_output_per_user = daily_output * work_days  # 1,314,500
monthly_cache_saved_per_user = daily_cache_saved * work_days  # 533,280

total_billed_input = monthly_billed_input_per_user * user_count
total_output = monthly_output_per_user * user_count
total_cache_saved = monthly_cache_saved_per_user * user_count

print("=" * 80)
print(f"{'企业协作 AI Agent — 500人规模专项成本测算':^70}")
print("=" * 80)

# ===== LLM成本 =====
models = [
    {"name": "GLM-5.1", "input": 2.0, "cache": 1.0, "output": 8.0},
    {"name": "DeepSeek-V4-flash", "input": 0.8, "cache": 0.08, "output": 2.0},
    {"name": "Seed2.0-lite", "input": 0.3, "cache": 0.075, "output": 0.6},
]

print(f"\n{'─' * 80}")
print(f"▎ 一、LLM调用成本（{user_count}人/月）")
print(f"{'─' * 80}")
print(f"\n  全公司月度: 计费输入 {total_billed_input/1e6:.1f}M tokens, 输出 {total_output/1e6:.1f}M tokens")
print(f"  缓存节省: {total_cache_saved/1e6:.1f}M tokens\n")

print(f"  {'模型':<22} {'无缓存':<14} {'含缓存':<14} {'节省':<12} {'人均/月'}")
print(f"  {'─' * 65}")

llm_costs = {}
for m in models:
    no_cache = (total_billed_input + total_cache_saved) / 1e6 * m["input"] + total_output / 1e6 * m["output"]
    with_cache = total_billed_input / 1e6 * m["input"] + total_cache_saved / 1e6 * m["cache"] + total_output / 1e6 * m["output"]
    saved = no_cache - with_cache
    per_user = with_cache / user_count
    llm_costs[m["name"]] = with_cache
    print(f"  {m['name']:<22} ¥{no_cache:>9,.0f}   ¥{with_cache:>9,.0f}   ¥{saved:>7,.0f}   ¥{per_user:.2f}")

# ===== 向量数据库 =====
print(f"\n{'─' * 80}")
print(f"▎ 二、向量数据库成本 — 火山引擎 VikingDB（详细拆解）")
print(f"{'─' * 80}")

# 参数
tokens_per_vector = 512
storage_price_per_million = 80.0  # 元/百万向量/月
retrieval_price_per_qps = 150.0   # 元/QPS/月
embedding_price_per_million = 0.5  # 元/百万tokens

# 向量存储
monthly_new_vectors_per_user = (daily_vectorize_tokens * work_days) / tokens_per_vector
total_monthly_new_vectors = monthly_new_vectors_per_user * user_count
total_vectors_accumulated = total_monthly_new_vectors * months_accumulated
vector_storage_cost = (total_vectors_accumulated / 1e6) * storage_price_per_million

print(f"\n  ┌─ 向量存储 ─────────────────────────────────────────────┐")
print(f"  │  每人每月新增向量: {monthly_new_vectors_per_user:,.0f} 条                        │")
print(f"  │  全公司每月新增: {total_monthly_new_vectors:,.0f} 条                     │")
print(f"  │  累计存量(6个月): {total_vectors_accumulated:,.0f} 条                    │")
print(f"  │  存储单价: ¥{storage_price_per_million}/百万向量/月                        │")
print(f"  │  存储月费: ¥{vector_storage_cost:,.2f}                                │")
print(f"  └─────────────────────────────────────────────────────────┘")

# 检索QPS
retrieval_per_conversation = 1.5
daily_retrievals = daily_conversations * retrieval_per_conversation * user_count
peak_qps = (daily_retrievals / (8 * 3600)) * 3  # 峰值系数3
purchased_qps = max(10, int((peak_qps // 10 + 1) * 10))
retrieval_cost = purchased_qps * retrieval_price_per_qps

print(f"\n  ┌─ 检索QPS ──────────────────────────────────────────────┐")
print(f"  │  每次对话触发检索: {retrieval_per_conversation} 次                           │")
print(f"  │  日均总检索请求: {daily_retrievals:,.0f} 次                         │")
print(f"  │  工作时间(8h): {daily_retrievals/(8*3600):.1f} avg QPS                       │")
print(f"  │  峰值QPS(x3): {peak_qps:.1f}                                     │")
print(f"  │  购买规格(向上取整10): {purchased_qps} QPS                          │")
print(f"  │  QPS单价: ¥{retrieval_price_per_qps}/QPS/月                           │")
print(f"  │  检索月费: ¥{retrieval_cost:,.2f}                              │")
print(f"  └─────────────────────────────────────────────────────────┘")

# Embedding
monthly_embedding_tokens = daily_vectorize_tokens * work_days * user_count  # 入库
monthly_query_embedding_tokens = int(avg_input_tokens * 0.3) * daily_conversations * work_days * user_count  # 检索query
total_embedding_tokens = monthly_embedding_tokens + monthly_query_embedding_tokens
embedding_cost = (total_embedding_tokens / 1e6) * embedding_price_per_million

print(f"\n  ┌─ Embedding调用 ──────────────────────────────────────────┐")
print(f"  │  入库向量化: {monthly_embedding_tokens/1e6:.1f}M tokens/月                    │")
print(f"  │  检索query向量化: {monthly_query_embedding_tokens/1e6:.1f}M tokens/月              │")
print(f"  │  合计: {total_embedding_tokens/1e6:.1f}M tokens/月                         │")
print(f"  │  Embedding单价: ¥{embedding_price_per_million}/百万tokens                    │")
print(f"  │  Embedding月费: ¥{embedding_cost:,.2f}                             │")
print(f"  └─────────────────────────────────────────────────────────┘")

total_vdb_cost = vector_storage_cost + retrieval_cost + embedding_cost

print(f"\n  向量DB合计: ¥{total_vdb_cost:,.2f}/月  |  人均: ¥{total_vdb_cost/user_count:.2f}/月")

# ===== 关系数据库 =====
print(f"\n{'─' * 80}")
print(f"▎ 三、关系数据库成本 — 火山引擎 veDB MySQL（详细拆解）")
print(f"{'─' * 80}")

compute_price_per_node = 1200.0  # 元/节点/月 (4C16G)
storage_price_per_gb = 3.5  # 元/GB/月

# 计算节点
rw_nodes = max(1, user_count // 5000 + 1)  # 500人 → 1个读写
ro_nodes = max(1, rw_nodes)  # 至少1个只读
total_nodes = rw_nodes + ro_nodes
compute_cost = total_nodes * compute_price_per_node

print(f"\n  ┌─ 计算节点 ─────────────────────────────────────────────┐")
print(f"  │  读写节点: {rw_nodes} 个 (每5000用户+1,最少1个)                │")
print(f"  │  只读节点: {ro_nodes} 个 (与读写节点数一致)                     │")
print(f"  │  总节点数: {total_nodes} 个 (4C16G规格)                         │")
print(f"  │  节点单价: ¥{compute_price_per_node:,.0f}/月                                │")
print(f"  │  计算月费: ¥{compute_cost:,.2f}                              │")
print(f"  └─────────────────────────────────────────────────────────┘")

# 存储
base_storage_gb = 100
per_user_storage_gb = 0.05 * months_accumulated  # 每人6个月累计
user_storage_gb = per_user_storage_gb * user_count
total_storage_gb = base_storage_gb + user_storage_gb
storage_cost = total_storage_gb * storage_price_per_gb

print(f"\n  ┌─ 数据存储 ─────────────────────────────────────────────┐")
print(f"  │  基础表结构存储: {base_storage_gb} GB (用户表/权限表/系统表等)        │")
print(f"  │  每用户增量: {per_user_storage_gb:.2f} GB (50MB/月 x {months_accumulated}月累计)           │")
print(f"  │  用户数据存储: {user_storage_gb:.1f} GB ({user_count}人 x {per_user_storage_gb}GB)         │")
print(f"  │  总存储: {total_storage_gb:.1f} GB                                   │")
print(f"  │  存储单价: ¥{storage_price_per_gb}/GB/月 (通用SSD)                    │")
print(f"  │  存储月费: ¥{storage_cost:,.2f}                                │")
print(f"  └─────────────────────────────────────────────────────────┘")

total_rdb_cost = compute_cost + storage_cost
print(f"\n  关系DB合计: ¥{total_rdb_cost:,.2f}/月  |  人均: ¥{total_rdb_cost/user_count:.2f}/月")

# ===== 缓存数据库 =====
print(f"\n{'─' * 80}")
print(f"▎ 四、缓存数据库成本 — 火山引擎 Redis（详细拆解）")
print(f"{'─' * 80}")

memory_price_per_gb = 280.0  # 元/GB/月
per_user_cache_mb = 2.1  # MB (会话上下文2MB + 权限0.1MB)
system_cache_gb = 10

active_users = int(user_count * dau_ratio)
user_cache_gb = (active_users * per_user_cache_mb) / 1024
total_cache_gb = system_cache_gb + user_cache_gb
purchased_cache_gb = int(total_cache_gb) + 1
total_cache_cost = purchased_cache_gb * memory_price_per_gb

print(f"\n  ┌─ 缓存规划 ─────────────────────────────────────────────┐")
print(f"  │  DAU(60%): {active_users} 人                                    │")
print(f"  │  每活跃用户缓存: {per_user_cache_mb} MB (会话2MB + 权限0.1MB)        │")
print(f"  │  用户缓存总量: {user_cache_gb:.2f} GB                              │")
print(f"  │  系统级缓存: {system_cache_gb} GB (热点/全局配置/权限表)            │")
print(f"  │  总需求: {total_cache_gb:.2f} GB                                   │")
print(f"  │  购买规格: {purchased_cache_gb} GB (向上取整)                         │")
print(f"  │  单价: ¥{memory_price_per_gb}/GB/月 (主从版)                       │")
print(f"  │  缓存月费: ¥{total_cache_cost:,.2f}                              │")
print(f"  └─────────────────────────────────────────────────────────┘")

print(f"\n  缓存DB合计: ¥{total_cache_cost:,.2f}/月  |  人均: ¥{total_cache_cost/user_count:.2f}/月")

# ===== 汇总 =====
print(f"\n{'═' * 80}")
print(f"▎ 五、月度总成本汇总（{user_count}人）")
print(f"{'═' * 80}")

infra_total = total_vdb_cost + total_rdb_cost + total_cache_cost

print(f"\n  基础设施合计: ¥{infra_total:,.2f}/月  |  人均: ¥{infra_total/user_count:.2f}/月")
print(f"    • 向量DB: ¥{total_vdb_cost:,.2f}")
print(f"    • 关系DB: ¥{total_rdb_cost:,.2f}")
print(f"    • 缓存DB: ¥{total_cache_cost:,.2f}")

print(f"\n  {'模型方案':<22} {'LLM':<12} {'向量DB':<12} {'关系DB':<12} {'缓存DB':<12} {'总计':<12} {'人均/月'}")
print(f"  {'─' * 85}")

results = []
for m in models:
    llm_c = llm_costs[m["name"]]
    total = llm_c + infra_total
    per_user = total / user_count
    results.append({"model": m["name"], "total": total, "per_user": per_user, "llm": llm_c})
    print(f"  {m['name']:<22} ¥{llm_c:>8,.0f}  ¥{total_vdb_cost:>8,.0f}  ¥{total_rdb_cost:>8,.0f}  ¥{total_cache_cost:>8,.0f}  ¥{total:>8,.0f}  ¥{per_user:.2f}")

# ===== 成本结构 =====
print(f"\n{'─' * 80}")
print(f"▎ 六、成本结构占比")
print(f"{'─' * 80}\n")

for r in results:
    llm_pct = r["llm"] / r["total"] * 100
    vdb_pct = total_vdb_cost / r["total"] * 100
    rdb_pct = total_rdb_cost / r["total"] * 100
    cache_pct = total_cache_cost / r["total"] * 100
    print(f"  {r['model']}:")
    print(f"    LLM: {llm_pct:.1f}% | 向量DB: {vdb_pct:.1f}% | 关系DB: {rdb_pct:.1f}% | 缓存DB: {cache_pct:.1f}%\n")

# ===== 混合路由 =====
print(f"{'─' * 80}")
print(f"▎ 七、混合路由方案（推荐）")
print(f"{'─' * 80}")

# 35% Seed + 40% DeepSeek + 25% GLM
seed_input = 0.3
seed_output = 0.6
ds_input = 0.8
ds_output = 2.0
glm_input = 2.0
glm_output = 8.0

mixed_input_price = 0.35 * seed_input + 0.40 * ds_input + 0.25 * glm_input  # 加权输入价
mixed_output_price = 0.35 * seed_output + 0.40 * ds_output + 0.25 * glm_output  # 加权输出价
mixed_llm = total_billed_input / 1e6 * mixed_input_price + total_output / 1e6 * mixed_output_price
mixed_total = mixed_llm + infra_total
mixed_per_user = mixed_total / user_count

print(f"\n  路由策略:")
print(f"    • 简单问答/追问(35%) → Seed2.0-lite")
print(f"    • 上下文分析/联网检索(40%) → DeepSeek-V4-flash")
print(f"    • 复杂推理/报告(25%) → GLM-5.1")
print(f"\n  加权输入价: ¥{mixed_input_price:.3f}/百万tokens")
print(f"  加权输出价: ¥{mixed_output_price:.3f}/百万tokens")
print(f"  混合LLM成本: ¥{mixed_llm:,.0f}/月")
print(f"  月度总计: ¥{mixed_total:,.0f}/月")
print(f"  人均: ¥{mixed_per_user:.2f}/月")

# ===== 数据库成本细项汇总表 =====
print(f"\n{'═' * 80}")
print(f"▎ 八、数据库成本明细总表（500人规模）")
print(f"{'═' * 80}\n")

print(f"  {'类别':<18} {'项目':<25} {'规格/参数':<22} {'月费用':<12} {'占基础设施比'}")
print(f"  {'─' * 90}")
print(f"  {'向量DB':<18} {'存储':<25} {total_vectors_accumulated:,.0f}条向量{'':>2} ¥{vector_storage_cost:>8,.2f}   {vector_storage_cost/infra_total*100:.1f}%")
print(f"  {'':<18} {'检索QPS':<25} {purchased_qps} QPS{'':>12} ¥{retrieval_cost:>8,.2f}   {retrieval_cost/infra_total*100:.1f}%")
print(f"  {'':<18} {'Embedding':<25} {total_embedding_tokens/1e6:.0f}M tokens{'':>6} ¥{embedding_cost:>8,.2f}   {embedding_cost/infra_total*100:.1f}%")
print(f"  {'─' * 90}")
print(f"  {'关系DB':<18} {'计算节点':<25} {total_nodes}x4C16G{'':>11} ¥{compute_cost:>8,.2f}   {compute_cost/infra_total*100:.1f}%")
print(f"  {'':<18} {'数据存储':<25} {total_storage_gb:.0f} GB{'':>12} ¥{storage_cost:>8,.2f}   {storage_cost/infra_total*100:.1f}%")
print(f"  {'─' * 90}")
print(f"  {'缓存DB':<18} {'Redis内存':<25} {purchased_cache_gb} GB 主从{'':>9} ¥{total_cache_cost:>8,.2f}   {total_cache_cost/infra_total*100:.1f}%")
print(f"  {'─' * 90}")
print(f"  {'合计':<18} {'':<25} {'':>18} ¥{infra_total:>8,.2f}   100.0%")
print(f"  {'人均':<18} {'':<25} {'':>18} ¥{infra_total/user_count:>8,.2f}")

print(f"\n{'═' * 80}")
