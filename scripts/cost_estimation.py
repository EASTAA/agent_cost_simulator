#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
企业协作AI Agent - 研发成本测算脚本 v2.0
新增：联网检索Token消耗 + 缓存命中Token节省

参考价格来源：火山引擎官网刊例价（2025-2026）
模型对比：GLM-5.1 / DeepSeek-V4-flash / Seed2.0-lite
"""

import json
from dataclasses import dataclass, field
from typing import Dict, List

# ============================================================
# 第一部分：用户行为模拟 & Token估算（含联网检索+缓存）
# ============================================================

@dataclass
class UserBehaviorProfile:
    """单个员工每工作日的使用行为模型"""

    daily_conversations: int = 50
    work_days_per_month: int = 22
    monthly_storage_increment_mb: float = 20.0

    # 对话类型分布（更新：新增联网检索类）
    conversation_types: Dict = field(default_factory=lambda: {
        "简单问答": {"ratio": 0.30, "input_tokens": 300, "output_tokens": 500, "needs_search": False, "cache_benefit": "high"},
        "上下文分析": {"ratio": 0.25, "input_tokens": 1500, "output_tokens": 1000, "needs_search": False, "cache_benefit": "high"},
        "文档/会议总结": {"ratio": 0.15, "input_tokens": 4000, "output_tokens": 2000, "needs_search": False, "cache_benefit": "medium"},
        "复杂推理/报告": {"ratio": 0.10, "input_tokens": 3000, "output_tokens": 3000, "needs_search": False, "cache_benefit": "low"},
        "联网检索+分析": {"ratio": 0.15, "input_tokens": 1000, "output_tokens": 1200, "needs_search": True, "cache_benefit": "low"},
        "追问/澄清(短轮次)": {"ratio": 0.05, "input_tokens": 150, "output_tokens": 300, "needs_search": False, "cache_benefit": "very_high"},
    })

    # 上下文入库（向量化）
    daily_vectorize_tokens: int = 11000

    # === 新增：联网检索参数 ===
    search_query_tokens: int = 100          # 构造搜索query消耗
    search_result_per_page: int = 1500      # 每个搜索结果页摘要tokens
    search_avg_pages: float = 2.5           # 平均检索页数
    search_summary_tokens: int = 800        # 检索结果整合tokens

    # === 新增：缓存命中参数 ===
    # Prefix Caching / KV Cache 机制:
    # - 系统提示词(~800 tokens)在同一会话内100%可缓存
    # - 对话历史前缀部分在连续轮次中可复用
    # - 缓存命中部分按折扣价计费(不同模型折扣不同)
    system_prompt_tokens: int = 800         # 系统提示词(固定,可100%缓存)
    cache_hit_rates: Dict = field(default_factory=lambda: {
        "high": 0.70,       # 简单问答/追问,前缀高度重复
        "very_high": 0.85,  # 追问场景,几乎完全命中
        "medium": 0.45,     # 文档处理,部分命中
        "low": 0.25,        # 复杂/联网场景,命中较少
    })

    def get_search_tokens_per_query(self):
        """单次联网检索的额外token消耗"""
        return (self.search_query_tokens +
                int(self.search_result_per_page * self.search_avg_pages) +
                self.search_summary_tokens)

    def calc_daily_search_conversations(self):
        """每日触发联网检索的对话数"""
        search_ratio = sum(v["ratio"] for v in self.conversation_types.values() if v["needs_search"])
        return int(self.daily_conversations * search_ratio)

    def calc_daily_tokens_detailed(self):
        """计算每日token消耗(含联网检索和缓存)"""
        total_raw_input = 0       # 原始输入(未扣除缓存)
        total_output = 0
        total_search_extra = 0    # 联网检索额外消耗
        total_cache_saved = 0     # 缓存命中节省

        for ctype, info in self.conversation_types.items():
            n_convs = self.daily_conversations * info["ratio"]

            # 原始输入 = 系统提示词 + 对话历史(平均) + RAG + 用户输入
            # Agent每次请求都要发送完整上下文
            avg_history_tokens = 600   # 平均对话历史注入
            avg_rag_tokens = 1200      # RAG平均注入
            raw_input = (self.system_prompt_tokens + avg_history_tokens +
                        avg_rag_tokens + info["input_tokens"])

            # 联网检索额外tokens
            search_extra = self.get_search_tokens_per_query() if info["needs_search"] else 0
            raw_input += search_extra

            # 缓存命中节省
            cache_rate = self.cache_hit_rates[info["cache_benefit"]]
            # 可缓存部分 = 系统提示词 + 对话历史的前缀部分
            cacheable_tokens = self.system_prompt_tokens + int(avg_history_tokens * 0.6)
            # 缓存命中节省 = 可缓存tokens × 命中率 × 折扣比例(按75%节省估算)
            cache_saving = int(cacheable_tokens * cache_rate * 0.75)

            total_raw_input += raw_input * n_convs
            total_output += info["output_tokens"] * n_convs
            total_search_extra += search_extra * n_convs
            total_cache_saved += cache_saving * n_convs

        return {
            "raw_input": int(total_raw_input),
            "output": int(total_output),
            "search_extra": int(total_search_extra),
            "cache_saved": int(total_cache_saved),
            "billed_input": int(total_raw_input - total_cache_saved),
        }


# ============================================================
# 第二部分：价格模型（含缓存折扣）
# ============================================================

@dataclass
class LLMPricing:
    """大模型API定价 (元/百万tokens)"""
    name: str
    input_price_per_million: float
    output_price_per_million: float
    cache_input_price_per_million: float  # 缓存命中部分的输入价格
    note: str = ""


@dataclass
class VectorDBPricing:
    name: str = "火山引擎 VikingDB"
    storage_price_per_million_vectors_month: float = 80.0
    retrieval_price_per_qps_month: float = 150.0
    embedding_price_per_million_tokens: float = 0.5
    note: str = "参考火山引擎VikingDB标准版刊例价"


@dataclass
class RelationalDBPricing:
    name: str = "火山引擎 veDB MySQL"
    compute_price_per_node_month: float = 1200.0
    storage_price_per_gb_month: float = 3.5
    note: str = "参考火山引擎veDB MySQL按量计费刊例价"


@dataclass
class CacheDBPricing:
    name: str = "火山引擎 缓存数据库Redis"
    memory_price_per_gb_month: float = 280.0
    note: str = "参考火山引擎缓存数据库Redis标准版主从架构刊例价"


# 三个对比模型的定价（含缓存折扣价）
LLM_MODELS = [
    LLMPricing(
        name="GLM-5.1",
        input_price_per_million=2.0,
        output_price_per_million=8.0,
        cache_input_price_per_million=1.0,  # 缓存命中50%折扣
        note="智谱AI GLM-5.1 标准版, 缓存命中5折"
    ),
    LLMPricing(
        name="DeepSeek-V4-flash",
        input_price_per_million=0.8,
        output_price_per_million=2.0,
        cache_input_price_per_million=0.08,  # 缓存命中极低(约1折)
        note="DeepSeek V4-flash, 缓存命中约1折(官方Prefix Cache策略)"
    ),
    LLMPricing(
        name="Seed2.0-lite",
        input_price_per_million=0.3,
        output_price_per_million=0.6,
        cache_input_price_per_million=0.075,  # 缓存命中约2.5折
        note="字节Seed2.0-lite, 缓存命中约2.5折"
    ),
]


# ============================================================
# 第三部分：成本计算引擎
# ============================================================

def estimate_cost(user_count: int, profile: UserBehaviorProfile):
    print("=" * 90)
    print(f"{'企业协作AI Agent - 研发成本测算报告 v2.0':^80}")
    print(f"{'(含联网检索消耗 + 缓存命中节省)':^80}")
    print("=" * 90)

    daily = profile.calc_daily_tokens_detailed()
    search_per_query = profile.get_search_tokens_per_query()
    daily_searches = profile.calc_daily_search_conversations()

    # ─── 行为参数 ───
    print(f"\n{'─' * 90}")
    print(f"▎ 一、用户行为模拟参数")
    print(f"{'─' * 90}")
    print(f"  企业规模: {user_count:,} 人")
    print(f"  每人每日对话次数: {profile.daily_conversations} 次")
    print(f"  月工作日: {profile.work_days_per_month} 天")

    print(f"\n  对话类型分布:")
    for ctype, info in profile.conversation_types.items():
        search_flag = " 🔍联网" if info["needs_search"] else ""
        cache_flag = f" 💾缓存:{info['cache_benefit']}"
        print(f"    • {ctype} ({info['ratio']*100:.0f}%): "
              f"输入~{info['input_tokens']} + 输出~{info['output_tokens']}{search_flag}{cache_flag}")

    print(f"\n  ┌─ 每人每日Token消耗明细 ──────────────────────────────────────────┐")
    print(f"  │  原始输入 (系统+历史+RAG+联网+用户):  {daily['raw_input']:>12,} tokens       │")
    print(f"  │  联网检索额外消耗:                     {daily['search_extra']:>12,} tokens (含) │")
    print(f"  │  缓存命中节省:                        -{daily['cache_saved']:>12,} tokens       │")
    print(f"  │  ──────────────────────────────────────────────────────────────── │")
    print(f"  │  实际计费输入:                         {daily['billed_input']:>12,} tokens       │")
    print(f"  │  输出:                                 {daily['output']:>12,} tokens       │")
    print(f"  │  合计(输入+输出):                      {daily['billed_input']+daily['output']:>12,} tokens       │")
    print(f"  └──────────────────────────────────────────────────────────────────┘")

    print(f"\n  联网检索详情:")
    print(f"    • 每日触发联网检索: {daily_searches} 次 ({daily_searches/profile.daily_conversations*100:.0f}% 的对话)")
    print(f"    • 单次检索消耗: Query改写{profile.search_query_tokens} + "
          f"结果摘要{int(profile.search_result_per_page*profile.search_avg_pages)} + "
          f"整合{profile.search_summary_tokens} = {search_per_query} tokens")
    print(f"    • 每日联网额外消耗: {daily['search_extra']:,} tokens")

    print(f"\n  缓存命中详情 (Prefix Cache / KV Cache):")
    print(f"    • 可缓存内容: 系统提示词({profile.system_prompt_tokens}tokens,100%命中) + 对话历史前缀")
    print(f"    • 命中率范围: 追问85% > 简单问答70% > 文档45% > 复杂/联网25%")
    print(f"    • 每日缓存节省: {daily['cache_saved']:,} tokens ({daily['cache_saved']/daily['raw_input']*100:.1f}%)")

    # ─── 月度汇总 ───
    monthly_billed_input = daily["billed_input"] * profile.work_days_per_month
    monthly_output = daily["output"] * profile.work_days_per_month
    monthly_search_extra = daily["search_extra"] * profile.work_days_per_month
    monthly_cache_saved = daily["cache_saved"] * profile.work_days_per_month
    monthly_raw_input = daily["raw_input"] * profile.work_days_per_month

    print(f"\n  每人每月Token汇总:")
    print(f"    • 原始输入: {monthly_raw_input:,} tokens")
    print(f"    • 联网检索额外: {monthly_search_extra:,} tokens (已含在原始输入中)")
    print(f"    • 缓存命中节省: -{monthly_cache_saved:,} tokens")
    print(f"    • 实际计费输入: {monthly_billed_input:,} tokens")
    print(f"    • 输出: {monthly_output:,} tokens")

    # ─── LLM成本 ───
    print(f"\n{'─' * 90}")
    print(f"▎ 二、大模型(LLM)调用成本对比（含缓存折扣定价）")
    print(f"{'─' * 90}")

    total_monthly_billed_input = monthly_billed_input * user_count
    total_monthly_cache_saved = monthly_cache_saved * user_count
    total_monthly_output = monthly_output * user_count
    total_monthly_raw_input = monthly_raw_input * user_count

    llm_costs = {}
    llm_costs_no_cache = {}

    print(f"\n  全公司月度: 计费输入 {total_monthly_billed_input/1e6:.1f}M tokens, "
          f"输出 {total_monthly_output/1e6:.1f}M tokens, "
          f"缓存节省 {total_monthly_cache_saved/1e6:.1f}M tokens")
    print()
    print(f"  {'模型':<20} {'无缓存成本':<16} {'含缓存成本':<16} {'节省金额':<14} {'节省比例':<10} {'人均/月'}")
    print(f"  {'─' * 85}")

    for model in LLM_MODELS:
        # 无缓存成本
        no_cache_cost = ((total_monthly_raw_input / 1e6) * model.input_price_per_million +
                        (total_monthly_output / 1e6) * model.output_price_per_million)
        llm_costs_no_cache[model.name] = no_cache_cost

        # 含缓存成本: 非缓存部分全价 + 缓存命中部分折扣价
        # billed_input = raw_input - cache_saved (已扣除节省的token数)
        # 但实际计费: 非缓存部分×全价 + 缓存命中部分×折扣价
        # 缓存命中tokens = cache_saved / 0.75 (前面节省=缓存tokens×0.75)
        cached_tokens = total_monthly_cache_saved / 0.75
        non_cached_input = total_monthly_raw_input - cached_tokens
        with_cache_cost = ((non_cached_input / 1e6) * model.input_price_per_million +
                          (cached_tokens / 1e6) * model.cache_input_price_per_million +
                          (total_monthly_output / 1e6) * model.output_price_per_million)
        llm_costs[model.name] = with_cache_cost

        saved = no_cache_cost - with_cache_cost
        saved_pct = saved / no_cache_cost * 100 if no_cache_cost > 0 else 0
        per_user = with_cache_cost / user_count

        print(f"  {model.name:<20} ¥{no_cache_cost:>10,.2f}   ¥{with_cache_cost:>10,.2f}   "
              f"¥{saved:>9,.2f}   {saved_pct:>6.1f}%    ¥{per_user:.2f}")

    print(f"\n  定价参考:")
    for model in LLM_MODELS:
        print(f"    • {model.name}: 输入¥{model.input_price_per_million}/M, "
              f"缓存命中¥{model.cache_input_price_per_million}/M, "
              f"输出¥{model.output_price_per_million}/M ({model.note})")

    # ─── 联网检索成本单独分析 ───
    print(f"\n{'─' * 90}")
    print(f"▎ 三、联网检索额外成本分析")
    print(f"{'─' * 90}")

    total_search_tokens = monthly_search_extra * user_count
    print(f"\n  全公司月度联网检索tokens: {total_search_tokens:,}")
    print(f"  占总输入比例: {total_search_tokens/total_monthly_raw_input*100:.1f}%")
    print()
    print(f"  {'模型':<20} {'联网检索成本':<16} {'占LLM总成本比'}")
    print(f"  {'─' * 55}")
    for model in LLM_MODELS:
        search_cost = (total_search_tokens / 1e6) * model.input_price_per_million
        pct = search_cost / llm_costs[model.name] * 100
        print(f"  {model.name:<20} ¥{search_cost:>10,.2f}   {pct:>8.1f}%")

    # ─── 向量数据库 ───
    print(f"\n{'─' * 90}")
    print(f"▎ 四、向量数据库成本 ({VectorDBPricing().name})")
    print(f"{'─' * 90}")

    vdb = VectorDBPricing()
    tokens_per_vector = 512
    monthly_new_vectors_per_user = (profile.daily_vectorize_tokens * profile.work_days_per_month) / tokens_per_vector
    total_monthly_new_vectors = monthly_new_vectors_per_user * user_count
    months_accumulated = 6
    total_vectors_accumulated = total_monthly_new_vectors * months_accumulated

    vector_storage_cost = (total_vectors_accumulated / 1e6) * vdb.storage_price_per_million_vectors_month

    retrieval_per_conversation = 1.5
    daily_retrievals = profile.daily_conversations * retrieval_per_conversation * user_count
    peak_qps = (daily_retrievals / (8 * 3600)) * 3
    purchased_qps = max(10, int((peak_qps // 10 + 1) * 10))
    retrieval_cost = purchased_qps * vdb.retrieval_price_per_qps_month

    avg_input_tokens = daily["raw_input"] / profile.daily_conversations
    monthly_embedding_tokens = profile.daily_vectorize_tokens * profile.work_days_per_month * user_count
    monthly_query_embedding_tokens = int(avg_input_tokens * 0.3) * profile.daily_conversations * profile.work_days_per_month * user_count
    total_embedding_tokens = monthly_embedding_tokens + monthly_query_embedding_tokens
    embedding_cost = (total_embedding_tokens / 1e6) * vdb.embedding_price_per_million_tokens

    total_vdb_cost = vector_storage_cost + retrieval_cost + embedding_cost

    print(f"\n  {'项目':<28} {'月费用(元)'}")
    print(f"  {'─' * 50}")
    print(f"  {'向量存储(累计'+str(months_accumulated)+'月)':<25} ¥{vector_storage_cost:>12,.2f}")
    print(f"  {'检索QPS('+str(purchased_qps)+'QPS)':<26} ¥{retrieval_cost:>12,.2f}")
    print(f"  {'Embedding调用':<25} ¥{embedding_cost:>12,.2f}")
    print(f"  {'─' * 50}")
    print(f"  {'合计':<28} ¥{total_vdb_cost:>12,.2f}")
    print(f"  {'人均':<28} ¥{total_vdb_cost/user_count:>12,.2f}")

    # ─── 关系数据库 ───
    print(f"\n{'─' * 90}")
    print(f"▎ 五、关系数据库成本 ({RelationalDBPricing().name})")
    print(f"{'─' * 90}")

    rdb = RelationalDBPricing()
    rw_nodes = max(1, user_count // 5000 + 1)
    ro_nodes = max(1, rw_nodes)
    total_nodes = rw_nodes + ro_nodes
    compute_cost = total_nodes * rdb.compute_price_per_node_month

    base_storage_gb = 100
    per_user_storage_gb = 0.05 * months_accumulated
    total_storage_gb = base_storage_gb + per_user_storage_gb * user_count
    storage_cost = total_storage_gb * rdb.storage_price_per_gb_month

    total_rdb_cost = compute_cost + storage_cost

    print(f"\n  {'项目':<28} {'月费用(元)'}")
    print(f"  {'─' * 50}")
    print(f"  {'计算节点('+str(total_nodes)+'×4C16G)':<24} ¥{compute_cost:>12,.2f}")
    print(f"  {'数据存储('+f'{total_storage_gb:.0f}GB)':<26} ¥{storage_cost:>12,.2f}")
    print(f"  {'─' * 50}")
    print(f"  {'合计':<28} ¥{total_rdb_cost:>12,.2f}")
    print(f"  {'人均':<28} ¥{total_rdb_cost/user_count:>12,.2f}")

    # ─── 缓存数据库 ───
    print(f"\n{'─' * 90}")
    print(f"▎ 六、缓存数据库成本 ({CacheDBPricing().name})")
    print(f"{'─' * 90}")

    cache = CacheDBPricing()
    per_user_cache_mb = 2.1
    system_cache_gb = 10
    dau_ratio = 0.6
    active_users = int(user_count * dau_ratio)
    user_cache_gb = (active_users * per_user_cache_mb) / 1024
    total_cache_gb = system_cache_gb + user_cache_gb
    purchased_cache_gb = int(total_cache_gb) + 1
    total_cache_cost = purchased_cache_gb * cache.memory_price_per_gb_month

    print(f"\n  购买规格: {purchased_cache_gb} GB (DAU {active_users:,}人 × {per_user_cache_mb}MB + 系统{system_cache_gb}GB)")
    print(f"  月费用: ¥{total_cache_cost:,.2f}")
    print(f"  人均: ¥{total_cache_cost/user_count:.2f}")

    # ─── 汇总 ───
    print(f"\n{'═' * 90}")
    print(f"▎ 七、月度总成本汇总")
    print(f"{'═' * 90}")

    infra_cost = total_vdb_cost + total_rdb_cost + total_cache_cost

    print(f"\n  基础设施(与模型无关): 向量DB ¥{total_vdb_cost:,.0f} + 关系DB ¥{total_rdb_cost:,.0f} + 缓存DB ¥{total_cache_cost:,.0f} = ¥{infra_cost:,.0f}/月")
    print()
    print(f"  {'模型方案':<20} {'LLM(含缓存)':<14} {'LLM(无缓存)':<14} {'基础设施':<12} {'月度总计':<14} {'人均/月':<10} {'人均(无缓存)'}")
    print(f"  {'─' * 100}")

    results = []
    for model in LLM_MODELS:
        llm_c = llm_costs[model.name]
        llm_nc = llm_costs_no_cache[model.name]
        total = llm_c + infra_cost
        total_nc = llm_nc + infra_cost
        per_user = total / user_count
        per_user_nc = total_nc / user_count
        results.append({
            "model": model.name, "llm": llm_c, "llm_no_cache": llm_nc,
            "infra": infra_cost, "total": total, "per_user": per_user,
            "per_user_no_cache": per_user_nc
        })
        print(f"  {model.name:<20} ¥{llm_c:>9,.0f}   ¥{llm_nc:>9,.0f}   ¥{infra_cost:>9,.0f}   "
              f"¥{total:>9,.0f}   ¥{per_user:>7.2f}   ¥{per_user_nc:.2f}")

    # ─── 成本结构 ───
    print(f"\n{'─' * 90}")
    print(f"▎ 八、成本结构分析")
    print(f"{'─' * 90}")

    for r in results:
        llm_pct = r["llm"] / r["total"] * 100
        vdb_pct = total_vdb_cost / r["total"] * 100
        rdb_pct = total_rdb_cost / r["total"] * 100
        cache_pct = total_cache_cost / r["total"] * 100
        print(f"\n  {r['model']}:")
        print(f"    LLM: {llm_pct:.1f}% | 向量DB: {vdb_pct:.1f}% | 关系DB: {rdb_pct:.1f}% | 缓存DB: {cache_pct:.1f}%")
        cache_saving_pct = (1 - r["llm"]/r["llm_no_cache"])*100
        print(f"    缓存带来的LLM成本节省: {cache_saving_pct:.1f}%")

    # ─── 规模敏感性 ───
    print(f"\n{'─' * 90}")
    print(f"▎ 九、规模敏感性分析（人均月成本）")
    print(f"{'─' * 90}")

    scales = [100, 500, 1000, 5000, 10000, 50000]
    print(f"\n  {'规模':<10}", end="")
    for model in LLM_MODELS:
        print(f"  {model.name:<18}", end="")
    print()
    print(f"  {'─' * 70}")

    for scale in scales:
        print(f"  {scale:<10,}", end="")
        for model in LLM_MODELS:
            s_cached_tokens = monthly_cache_saved * scale / 0.75
            s_non_cached = monthly_raw_input * scale - s_cached_tokens
            s_llm = ((s_non_cached / 1e6) * model.input_price_per_million +
                    (s_cached_tokens / 1e6) * model.cache_input_price_per_million +
                    (monthly_output * scale / 1e6) * model.output_price_per_million)

            s_vectors = total_monthly_new_vectors / user_count * scale * months_accumulated
            s_vdb_storage = (s_vectors / 1e6) * vdb.storage_price_per_million_vectors_month
            s_daily_ret = profile.daily_conversations * retrieval_per_conversation * scale
            s_peak_qps = (s_daily_ret / (8*3600)) * 3
            s_purch_qps = max(10, int((s_peak_qps // 10 + 1) * 10))
            s_ret_cost = s_purch_qps * vdb.retrieval_price_per_qps_month
            s_emb_tokens = (profile.daily_vectorize_tokens * profile.work_days_per_month * scale +
                           int(avg_input_tokens*0.3) * profile.daily_conversations * profile.work_days_per_month * scale)
            s_emb_cost = (s_emb_tokens / 1e6) * vdb.embedding_price_per_million_tokens
            s_vdb = s_vdb_storage + s_ret_cost + s_emb_cost

            s_rw = max(1, scale // 5000 + 1)
            s_ro = max(1, s_rw)
            s_compute = (s_rw + s_ro) * rdb.compute_price_per_node_month
            s_storage_gb = 100 + 0.05 * months_accumulated * scale
            s_rdb = s_compute + s_storage_gb * rdb.storage_price_per_gb_month

            s_active = int(scale * dau_ratio)
            s_cache_gb = system_cache_gb + (s_active * per_user_cache_mb) / 1024
            s_cache = (int(s_cache_gb) + 1) * cache.memory_price_per_gb_month

            s_total = s_llm + s_vdb + s_rdb + s_cache
            s_per_user = s_total / scale
            print(f"  ¥{s_per_user:<16.2f}", end="")
        print()

    # ─── 关键结论 ───
    print(f"\n{'═' * 90}")
    print(f"▎ 十、关键结论")
    print(f"{'═' * 90}")

    cache_saving_ds = (1 - llm_costs['DeepSeek-V4-flash']/llm_costs_no_cache['DeepSeek-V4-flash'])*100
    cache_saving_glm = (1 - llm_costs['GLM-5.1']/llm_costs_no_cache['GLM-5.1'])*100

    print(f"""
  1. Token消耗估算（每人每日）:
     • 原始输入(含Agent上下文): {daily['raw_input']:,} tokens
     • 联网检索额外消耗: {daily['search_extra']:,} tokens ({daily_searches}次/天, 占{daily['search_extra']/daily['raw_input']*100:.0f}%)
     • 缓存命中节省: -{daily['cache_saved']:,} tokens (节省{daily['cache_saved']/daily['raw_input']*100:.0f}%)
     • 实际计费输入: {daily['billed_input']:,} tokens
     • 输出: {daily['output']:,} tokens
     • 每日总计费: {daily['billed_input']+daily['output']:,} tokens（约{(daily['billed_input']+daily['output'])/1000:.0f}K）

  2. 联网检索影响:
     • 15%的对话触发联网检索,每次额外消耗~{search_per_query}tokens
     • 占总输入的{daily['search_extra']/daily['raw_input']*100:.0f}%,是不可忽视的成本项
     • 建议: 设置检索缓存(相同query 1小时内复用),可再降30-50%检索成本

  3. 缓存命中效果:
     • DeepSeek-V4-flash: 缓存折扣最大(1折), LLM成本节省 {cache_saving_ds:.0f}%
     • GLM-5.1: 缓存折扣适中(5折), LLM成本节省 {cache_saving_glm:.0f}%
     • 多轮对话场景缓存收益最高(追问/简单问答命中率70-85%)

  4. 综合推荐方案 (以1000人为例):
     • 经济方案: Seed2.0-lite, 人均 ¥{results[2]['per_user']:.2f}/月
     • 性价比方案: DeepSeek-V4-flash, 人均 ¥{results[1]['per_user']:.2f}/月 (推荐)
     • 质量方案: GLM-5.1, 人均 ¥{results[0]['per_user']:.2f}/月

  5. 混合路由方案(推荐):
     • 简单问答/追问(35%) → Seed2.0-lite
     • 上下文分析/联网检索(40%) → DeepSeek-V4-flash
     • 复杂推理/报告(25%) → GLM-5.1
     • 预估综合人均: ¥{results[2]['per_user']*0.35 + results[1]['per_user']*0.40 + results[0]['per_user']*0.25:.2f}/月
""")

    return results


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    profile = UserBehaviorProfile()

    print("\n" + "▶" * 45)
    print(f"  模拟场景: 1,000 人企业")
    print("▶" * 45 + "\n")
    results_1k = estimate_cost(user_count=1000, profile=profile)

    print("\n\n")
    print("▶" * 45)
    print(f"  模拟场景: 10,000 人企业")
    print("▶" * 45 + "\n")
    results_10k = estimate_cost(user_count=10000, profile=profile)
