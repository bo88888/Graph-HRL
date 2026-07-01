import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer

from config import GRAPHRAG_CONFIG, STATIC_CONFIG, DYNAMIC_CONFIG, DEVICE, EVAL_CONFIG, GCN_CONFIG
from data_generator import SatelliteDataGenerator
from hypergraph_gcn import GCNTrainer


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_seed_everything(EVAL_CONFIG.get("seed", 42))


class GraphRAGRetriever:
    """Dual-index GraphRAG retriever with optional no-dual-index ablation."""

    def __init__(
        self,
        use_hypergraph: bool = True,
        use_dual_index: bool = True,
        model_tag: str = "full",
    ):
        self.use_hypergraph = use_hypergraph
        self.use_dual_index = use_dual_index
        self.model_tag = model_tag
        self.hidden_dim = GCN_CONFIG.get("hidden_dim", 128)
        self.top_k = GRAPHRAG_CONFIG.get("top_k", 5)

        self.data_gen = SatelliteDataGenerator()
        self.static_data, self.dynamic_data = self.data_gen.load_data()
        self.ggcn_trainer = GCNTrainer(use_hypergraph=use_hypergraph, model_tag=model_tag)
        self.embeddings, _, _ = self.ggcn_trainer.load_embeddings()

        self.all_ids = list(self.ggcn_trainer.gcn.all2idx.keys())
        self.id2idx = self.ggcn_trainer.gcn.all2idx
        self.idx2id = self.ggcn_trainer.gcn.idx2all
        self.sat2idx = self.ggcn_trainer.gcn.sat2idx
        self.link2idx = self.ggcn_trainer.gcn.link2idx

        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
        self.text_encoder = BertModel.from_pretrained("bert-base-chinese").to(DEVICE)
        self.text_encoder.eval()
        self.dim_reducer = nn.Linear(768, self.hidden_dim).to(DEVICE)

        self.node_index = {self.all_ids[i]: self.embeddings[i] for i in range(len(self.all_ids))}
        self.static_index = self._build_static_index()
        self.dynamic_cache: Dict[int, List[Dict[str, np.ndarray]]] = {}

    def encode_text(self, text: str) -> np.ndarray:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=GRAPHRAG_CONFIG.get("max_length", 512),
        ).to(DEVICE)
        with torch.no_grad():
            outputs = self.text_encoder(**inputs)
            text_emb = outputs.last_hidden_state[:, 0, :].squeeze(0)
            text_emb = self.dim_reducer(text_emb)
        return text_emb.detach().cpu().numpy().astype(np.float32)

    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-8))

    def _numeric_to_dense(self, values: List[float]) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        dense = np.zeros(self.hidden_dim, dtype=np.float32)
        dense[: len(arr)] = arr[: self.hidden_dim]
        if len(arr) > 0:
            dense = dense / (np.linalg.norm(dense) + 1e-8)
        return dense

    def _build_static_index(self) -> List[Dict[str, np.ndarray]]:
        static_items: List[Dict[str, np.ndarray]] = []
        protocol_values = STATIC_CONFIG.get("protocols", ["TCP/IP", "UDP", "CCSDS"])
        coverage_values = STATIC_CONFIG.get("coverage_areas", [])

        for sat_id in self.data_gen.sat_ids:
            sat_rows = self.static_data[self.static_data["卫星ID"] == sat_id]
            if sat_rows.empty:
                continue
            row = sat_rows.iloc[0]
            text = (
                f"卫星 {sat_id} 轨道高度 {row['轨道高度(km)']} km, 轨道倾角 {row['轨道倾角(°)']} 度, "
                f"轨道周期 {row['轨道周期(min)']} min, 覆盖区域 {row['地面站覆盖区域']}"
            )
            text_emb = self.encode_text(text)
            node_emb = self.node_index.get(sat_id, np.zeros(self.hidden_dim, dtype=np.float32))
            emb = 0.5 * node_emb + 0.5 * text_emb
            static_items.append({"id": sat_id, "text": text, "embedding": emb})

        for link_id in self.data_gen.link_ids:
            link_rows = self.static_data[self.static_data["链路ID"] == link_id]
            if link_rows.empty:
                continue
            row = link_rows.iloc[0]
            text = f"链路 {link_id} 最大带宽 {row['最大带宽(MHz)']} MHz, 固有时延 {row['固有时延(ms)']} ms"
            text_emb = self.encode_text(text)
            node_emb = self.node_index.get(link_id, np.zeros(self.hidden_dim, dtype=np.float32))
            emb = 0.5 * node_emb + 0.5 * text_emb
            static_items.append({"id": link_id, "text": text, "embedding": emb})

        for protocol in protocol_values:
            text = f"协议规则 {protocol} 在卫星网络中的约束与调度规则"
            emb = self.encode_text(text)
            static_items.append({"id": protocol, "text": text, "embedding": emb})

        for fault in DYNAMIC_CONFIG.get("fault_types", []):
            text = f"故障类型 {fault} 的诊断与恢复手册"
            emb = self.encode_text(text)
            static_items.append({"id": fault, "text": text, "embedding": emb})

        for area in coverage_values:
            text = f"地面覆盖区域 {area} 的接入与网关约束"
            emb = self.encode_text(text)
            static_items.append({"id": area, "text": text, "embedding": emb})
        return static_items

    def _build_dynamic_index(self, slot: int) -> List[Dict[str, np.ndarray]]:
        if slot in self.dynamic_cache:
            return self.dynamic_cache[slot]

        slot_data = self.dynamic_data[self.dynamic_data["时隙"] == slot]
        dynamic_items: List[Dict[str, np.ndarray]] = []
        priority_map = {"高": 1.0, "中": 0.5, "低": 0.0}
        for idx, row in slot_data.iterrows():
            sat_id = row["卫星ID"]
            link_id = row["链路ID"]
            fault = row["故障类型"] if pd.notna(row["故障类型"]) else "无故障"
            priority = row["业务优先级"]
            text = (
                f"时隙 {slot} 卫星 {sat_id} 链路 {link_id} 负载 {row['负载系数']} "
                f"时延 {row['实时时延(ms)']} 干扰 {row['干扰系数']} 故障 {fault} 优先级 {priority}"
            )
            text_emb = self.encode_text(text)
            node_emb = self.node_index.get(sat_id, np.zeros(self.hidden_dim, dtype=np.float32))
            dense_feat = self._numeric_to_dense([
                float(row.get("负载系数", 0.0)),
                float(row.get("实时时延(ms)", 0.0)) / 1000.0,
                float(row.get("干扰系数", 0.0)),
                1.0 if pd.notna(row.get("故障类型")) else 0.0,
                priority_map.get(priority, 0.0),
            ])
            emb = 0.5 * node_emb + 0.25 * text_emb + 0.25 * dense_feat
            dynamic_items.append({
                "id": f"slot{slot}_row{idx}",
                "sat_id": sat_id,
                "link_id": link_id,
                "text": text,
                "embedding": emb,
                "row_index": idx,
            })
        self.dynamic_cache[slot] = dynamic_items
        return dynamic_items

    def retrieve_static(self, query: str, top_k: Optional[int] = None) -> List[Tuple[str, float, np.ndarray]]:
        top_k = top_k or self.top_k
        query_emb = self.encode_text(query)
        scores = []
        for item in self.static_index:
            sim = self.cosine_similarity(query_emb, item["embedding"])
            scores.append((item["id"], sim, item["embedding"]))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def retrieve_dynamic(self, query: str, slot: int, top_k: Optional[int] = None) -> List[Tuple[str, float, np.ndarray]]:
        top_k = top_k or self.top_k
        query_emb = self.encode_text(query)
        scores = []
        for item in self._build_dynamic_index(slot):
            sim = self.cosine_similarity(query_emb, item["embedding"])
            scores.append((item["id"], sim, item["embedding"]))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Tuple[str, float]]:
        top_k = top_k or self.top_k
        query_emb = self.node_index.get(query, self.encode_text(query))
        scores = []
        for node_id, node_emb in self.node_index.items():
            sim = self.cosine_similarity(query_emb, node_emb)
            scores.append((node_id, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def _weighted_pool(self, items: List[Tuple[str, float, np.ndarray]]) -> np.ndarray:
        if not items:
            return np.zeros(self.hidden_dim, dtype=np.float32)
        sims = np.array([x[1] for x in items], dtype=np.float32)
        sims = np.exp(sims - sims.max())
        weights = sims / (sims.sum() + 1e-8)
        emb = np.zeros(self.hidden_dim, dtype=np.float32)
        for w, (_, _, vec) in zip(weights, items):
            emb += w * vec
        return emb

    def get_topology_summary(self) -> np.ndarray:
        return self.ggcn_trainer.get_topology_summary().astype(np.float32)

    def get_node_embedding(self, node_id: str) -> np.ndarray:
        return self.node_index.get(node_id, np.zeros(self.hidden_dim, dtype=np.float32)).astype(np.float32)

    def get_fused_context(
        self,
        query: str,
        slot: int,
        disable_dual_index: bool = False,
        top_k: Optional[int] = None,
    ) -> np.ndarray:
        top_k = top_k or self.top_k
        topo = self.get_topology_summary()
        if self.use_dual_index and not disable_dual_index:
            static_ctx = self._weighted_pool(self.retrieve_static(query, top_k))
            dynamic_ctx = self._weighted_pool(self.retrieve_dynamic(query, slot, top_k))
            fused = np.concatenate([static_ctx, dynamic_ctx, topo], axis=0)
        else:
            combined_items = []
            combined_items.extend(self.retrieve_static(query, top_k))
            combined_items.extend(self.retrieve_dynamic(query, slot, top_k))
            combined_items.sort(key=lambda x: x[1], reverse=True)
            single_ctx = self._weighted_pool(combined_items[:top_k])
            fused = np.concatenate([single_ctx, topo], axis=0)

        dense = np.zeros(self.hidden_dim, dtype=np.float32)
        length = min(self.hidden_dim, fused.shape[0])
        dense[:length] = fused[:length]
        dense = dense / (np.linalg.norm(dense) + 1e-8)
        return dense.astype(np.float32)

    def get_state_context(self, sat_id: str, slot: int, disable_dual_index: bool = False) -> np.ndarray:
        slot_rows = self.dynamic_data[(self.dynamic_data["时隙"] == slot) & (self.dynamic_data["卫星ID"] == sat_id)]
        if slot_rows.empty:
            query = f"卫星 {sat_id} 在时隙 {slot} 的状态监测与调度"
        else:
            row = slot_rows.iloc[0]
            fault = row["故障类型"] if pd.notna(row["故障类型"]) else "无故障"
            query = (
                f"卫星 {sat_id} 在时隙 {slot} 的运维决策，负载 {row['负载系数']}，"
                f"链路时延 {row['实时时延(ms)']}，故障 {fault}，优先级 {row['业务优先级']}"
            )
        return self.get_fused_context(query, slot, disable_dual_index=disable_dual_index)


if __name__ == "__main__":
    retriever = GraphRAGRetriever(use_hypergraph=True, use_dual_index=True)
    ctx = retriever.get_state_context("Sat_001", 10)
    print(ctx.shape)
