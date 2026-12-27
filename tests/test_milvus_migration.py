import asyncio
import math
from typing import Any, Dict, List, Optional

from pymilvus import DataType, FunctionType, MilvusClient

from core.embedding import EmbeddingService, cosine_similarity
from mcp.knowledge_base import KnowledgeBase, VALID_LAYERS, escape_milvus_str
from memory.conversation_memory import MemoryManager, MsgRole


class FakeMilvusClient:
    """
    轻量模拟 MilvusClient，复用真实 pymilvus 的 create_schema / prepare_index_params，
    以验证 Schema、Partition Key、BM25 Function、HNSW/SPARSE 索引及 hybrid_search 调用链路。
    """

    def __init__(self, fail_hybrid: bool = False):
        self.fail_hybrid = fail_hybrid
        self.collections: Dict[str, Dict[str, Any]] = {}
        self.rows: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.loaded: List[str] = []
        self.hybrid_calls: List[Dict[str, Any]] = []
        self.search_calls: List[Dict[str, Any]] = []

    def list_collections(self) -> List[str]:
        return list(self.collections.keys())

    def has_collection(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_schema(self, **kwargs):
        return MilvusClient.create_schema(**kwargs)

    def prepare_index_params(self):
        return MilvusClient.prepare_index_params()

    def create_collection(
        self,
        collection_name: str,
        schema: Any,
        index_params: Any,
        num_partitions: Optional[int] = None,
    ) -> None:
        self.collections[collection_name] = {
            "schema": schema,
            "index_params": index_params,
            "num_partitions": num_partitions,
        }
        self.rows[collection_name] = {}

    def describe_collection(self, collection_name: str) -> Dict[str, Any]:
        schema = self.collections[collection_name]["schema"]
        return {"fields": [{"name": f.name} for f in schema.fields]}

    def load_collection(self, collection_name: str) -> None:
        self.loaded.append(collection_name)

    def flush(self, collection_name: str) -> None:
        return None

    def upsert(self, collection_name: str, data: List[Dict[str, Any]]) -> Dict[str, int]:
        store = self.rows.setdefault(collection_name, {})
        for row in data:
            assert "sparse_vector" not in row, "sparse_vector 应由 Milvus BM25 Function 自动生成，不应手工传入"
            store[row["id"]] = dict(row)
        return {"upsert_count": len(data)}

    def query(
        self,
        collection_name: str,
        filter: str = "",
        output_fields: Optional[List[str]] = None,
        limit: Optional[int] = None,
    ):
        rows = list(self.rows.get(collection_name, {}).values())
        filtered = [r for r in rows if self._matches_filter(r, filter)]
        if output_fields == ["count(*)"]:
            return [{"count(*)": len(filtered)}]
        return filtered[:limit] if limit is not None else filtered

    def hybrid_search(
        self,
        collection_name: str,
        reqs: List[Any],
        ranker: Any,
        limit: int = 5,
        output_fields: Optional[List[str]] = None,
    ):
        if self.fail_hybrid:
            raise RuntimeError("hybrid not supported")
        self.hybrid_calls.append({
            "collection_name": collection_name,
            "reqs": reqs,
            "ranker": ranker,
            "limit": limit,
            "output_fields": output_fields,
        })
        dense_req = reqs[0]
        query_vec = dense_req.data[0]
        expr = dense_req.expr or ""
        return self._rank_rows(collection_name, query_vec, "dense_vector", expr, limit)

    def search(
        self,
        collection_name: str,
        data: List[List[float]],
        anns_field: str = "dense_vector",
        filter: str = "",
        limit: int = 5,
        search_params: Optional[Dict[str, Any]] = None,
        output_fields: Optional[List[str]] = None,
    ):
        self.search_calls.append({
            "collection_name": collection_name,
            "anns_field": anns_field,
            "filter": filter,
            "limit": limit,
            "search_params": search_params,
        })
        return self._rank_rows(collection_name, data[0], anns_field, filter, limit)

    def _rank_rows(self, collection_name: str, query_vec: List[float], vec_field: str, expr: str, limit: int):
        rows = [r for r in self.rows.get(collection_name, {}).values() if self._matches_filter(r, expr)]
        scored = []
        for row in rows:
            sim = cosine_similarity(query_vec, row[vec_field])
            scored.append({"id": row["id"], "distance": sim, "entity": dict(row)})
        scored.sort(key=lambda x: x["distance"], reverse=True)
        return [scored[:limit]]

    @staticmethod
    def _matches_filter(row: Dict[str, Any], expr: str) -> bool:
        expr = (expr or "").strip()
        if not expr:
            return True
        for clause in expr.split(" and "):
            clause = clause.strip()
            if " == " in clause:
                field, raw_val = clause.split(" == ", 1)
                val = raw_val.strip().strip('"').replace('\\"', '"').replace("\\\\", "\\")
                row_val = row.get(field.strip(), "")
                if isinstance(row_val, bool):
                    if str(row_val).lower() != val.lower():
                        return False
                elif str(row_val) != val:
                    return False
            elif " != " in clause:
                field, raw_val = clause.split(" != ", 1)
                val = raw_val.strip().strip('"').replace('\\"', '"').replace("\\\\", "\\")
                row_val = row.get(field.strip(), "")
                if isinstance(row_val, bool):
                    if str(row_val).lower() == val.lower():
                        return False
                elif str(row_val) == val:
                    return False
        return True


class FakeRedis:
    def __init__(self):
        self.lists: Dict[str, List[str]] = {}
        self.kv: Dict[str, str] = {}

    async def lpush(self, key: str, value: str) -> int:
        self.lists.setdefault(key, []).insert(0, value)
        return len(self.lists[key])

    async def lrange(self, key: str, start: int, end: int) -> List[str]:
        items = self.lists.get(key, [])
        return items[start : end + 1]

    async def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    async def expire(self, key: str, ttl: int) -> bool:
        return True

    async def delete(self, key: str) -> int:
        self.lists.pop(key, None)
        self.kv.pop(key, None)
        return 1

    async def get(self, key: str) -> Optional[str]:
        return self.kv.get(key)

    async def set(self, key: str, value: str) -> bool:
        self.kv[key] = value
        return True

    async def setex(self, key: str, ttl: int, value: str) -> bool:
        self.kv[key] = value
        return True

    async def aclose(self) -> None:
        return None


def test_embedding_service_offline_fallback_norm_and_cache():
    svc = EmbeddingService(api_key="", model="BAAI/bge-m3", dim=1024)
    assert svc.remote_enabled is False

    v1 = svc.embed_text("什么是导数的几何意义？")
    v2 = svc.embed_text("什么是导数的几何意义？")
    assert len(v1) == 1024
    assert v1 == v2
    assert svc.cache_hits == 1
    norm = math.sqrt(sum(x * x for x in v1))
    assert abs(norm - 1.0) < 1e-6

    v3 = svc.embed_text("导数反映函数在某一点切线的斜率")
    v4 = svc.embed_text("TCP三次握手序列号同步")
    assert cosine_similarity(v1, v3) > cosine_similarity(v1, v4)


def test_milvus_knowledge_base_schema_indexes_and_hybrid_search():
    fake_milvus = FakeMilvusClient()
    embedding = EmbeddingService(api_key="", dim=256)
    kb = KnowledgeBase(
        milvus_uri="http://milvus:19530",
        embedding_service=embedding,
        milvus_client=fake_milvus,
        load_defaults=True,
    )

    assert kb._use_milvus is True
    assert kb._hybrid_enabled is True
    assert kb.collection_name in fake_milvus.collections
    assert kb.collection_name in fake_milvus.loaded

    # 验证强 Schema 字段、Partition Key 与 BM25 Function
    schema = fake_milvus.collections[kb.collection_name]["schema"]
    field_map = {f.name: f for f in schema.fields}
    assert set(field_map) >= {
        "id", "title", "content", "layer", "subject", "chunk_index", "total_chunks", "dense_vector", "sparse_vector"
    }
    assert field_map["id"].is_primary is True
    assert field_map["layer"].is_partition_key is True
    assert field_map["dense_vector"].dtype == DataType.FLOAT_VECTOR
    assert field_map["dense_vector"].params["dim"] == 256
    assert field_map["sparse_vector"].dtype == DataType.SPARSE_FLOAT_VECTOR
    assert any(fn.type == FunctionType.BM25 for fn in schema.functions)

    # 验证默认 15 篇教育文档已全部按四层入库
    assert kb.doc_count >= 15
    stats = kb.layer_stats()
    assert set(stats.keys()) == set(VALID_LAYERS)
    assert all(count >= 2 for count in stats.values())

    # 验证原生 hybrid_search + 分层过滤与跨层补充
    hits = kb.search("考研408数据结构分值占比", top_k=3, layer="exam_guide", subject="计算机")
    assert len(hits) == 3
    assert any("408" in h["title"] for h in hits)
    assert fake_milvus.hybrid_calls
    first_call = fake_milvus.hybrid_calls[0]
    assert len(first_call["reqs"]) == 2
    assert first_call["reqs"][0].anns_field == "dense_vector"
    assert first_call["reqs"][1].anns_field == "sparse_vector"
    assert 'layer == "exam_guide"' in (first_call["reqs"][0].expr or "")
    assert "milvus_dense" in hits[0]["recall_paths"]
    assert "milvus_bm25" in hits[0]["recall_paths"]

    # 验证后端元信息输出
    info = kb.backend_info()
    assert info["backend"] == "milvus"
    assert info["partition_key"] == "layer"
    assert info["hybrid_search"] is True


def test_milvus_filter_escaping_and_memory_fallback():
    assert escape_milvus_str('textbook" or 1==1') == 'textbook\\" or 1==1'

    # 指向不可达端口，验证优雅降级为内存混合检索
    kb = KnowledgeBase(
        milvus_uri="http://127.0.0.1:19999",
        embedding_service=EmbeddingService(api_key="", dim=128),
        load_defaults=True,
    )
    assert kb._use_milvus is False
    assert kb.doc_count >= 15
    hits = kb.search("TCP三次握手和四次挥手", top_k=2, layer="textbook")
    assert hits and any("TCP" in h["title"] for h in hits)


def test_memory_manager_milvus_episodic_and_redis_profile_locking():
    fake_milvus = FakeMilvusClient()
    fake_redis = FakeRedis()
    embedding = EmbeddingService(api_key="", dim=128)

    class FakeTextBlock:
        def __init__(self, text: str):
            self.type = "text"
            self.text = text

    class FakeAnthropic:
        def __init__(self):
            self.active = 0
            self.max_concurrent = 0

            class Messages:
                async def create(inner, **kwargs):
                    self.active += 1
                    self.max_concurrent = max(self.max_concurrent, self.active)
                    await asyncio.sleep(0.02)
                    self.active -= 1
                    return type(
                        "Resp",
                        (),
                        {
                            "content": [
                                FakeTextBlock(
                                    '{"grade_level": "大三", "target_exam": "考研408", "subjects": ["数据结构"], "weak_points": ["动态规划"]}'
                                )
                            ]
                        },
                    )()

            self.messages = Messages()

    async def _run():
        mem = MemoryManager(
            redis_client=fake_redis,
            milvus_client=fake_milvus,
            embedding_service=embedding,
            api_key="dummy",
        )
        mem._client = FakeAnthropic()

        # 验证 Milvus 情景记忆 Schema（user_id Partition Key + HNSW）
        schema = fake_milvus.collections[mem.episodic_collection]["schema"]
        field_map = {f.name: f for f in schema.fields}
        assert field_map["user_id"].is_partition_key is True
        assert field_map["embedding"].params["dim"] == 128

        # 写入工作记忆与情景记忆
        await mem.add_message("stu_408", "conv_1", MsgRole.USER, "我在准备考研408，动态规划背包问题总是写错遍历顺序")
        await mem._store_episodic(
            "stu_408",
            "conv_1",
            "讨论 0-1 背包一维数组逆序遍历问题",
            "学生准备考研408，薄弱点为动态规划0-1背包逆序遍历顺序",
        )

        # 并发调用 update_profile，验证用户级锁避免竞争覆盖
        await asyncio.gather(
            mem.update_profile("stu_408", "conv_1"),
            mem.update_profile("stu_408", "conv_1"),
        )
        assert mem._client.max_concurrent == 1

        ctx = await mem.get_context("stu_408", "conv_1", query="动态规划背包遍历顺序")
        assert ctx.user_profile["target_exam"] == "考研408"
        assert any("背包" in h for h in ctx.relevant_history)
        assert mem.backend_info()["episodic_memory"] == "milvus"

    asyncio.run(_run())
