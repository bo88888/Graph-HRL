import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from config import STATIC_CONFIG, DYNAMIC_CONFIG, GCN_CONFIG, DEVICE, EVAL_CONFIG
from data_generator import SatelliteDataGenerator
from gateway_management import GatewayManager


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_seed_everything(EVAL_CONFIG.get("seed", 42))


class HyperGraphGCN(nn.Module):
    """HG-GCN with an optional hypergraph message-passing switch for ablation."""

    def __init__(
        self,
        num_nodes: int,
        hidden_dim: int = GCN_CONFIG.get("hidden_dim", 128),
        num_layers: int = GCN_CONFIG.get("num_layers", 3),
        dropout: float = GCN_CONFIG.get("dropout", 0.1),
        use_hypergraph: bool = True,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_hypergraph = use_hypergraph

        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.layer_norm = nn.LayerNorm(hidden_dim)

        self.static_encoder = nn.Linear(hidden_dim, hidden_dim)
        self.dynamic_encoder = nn.Linear(hidden_dim, hidden_dim)
        self.fusion_linear = nn.Linear(2 * hidden_dim, hidden_dim)

        self.z_gates = nn.ModuleList([nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.r_gates = nn.ModuleList([nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.conv_weights1 = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.conv_weights2 = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.candidate_weights = nn.ModuleList([nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(num_layers)])

        self.gateway_manager = GatewayManager()
        self._init_node_mapping()

    def _init_node_mapping(self) -> None:
        sat_ids = [f"Sat_{i:03d}" for i in range(1, STATIC_CONFIG["sat_num"] + 1)]
        link_ids = [f"Link_{i:03d}" for i in range(1, STATIC_CONFIG["link_num"] + 1)]
        protocols = STATIC_CONFIG.get("protocols", ["TCP/IP", "UDP", "CCSDS"])
        faults = DYNAMIC_CONFIG.get("fault_types", ["节点单故障", "链路单故障", "级联故障"])
        plans = STATIC_CONFIG.get("plans", STATIC_CONFIG.get("fault_plans", ["节点冗余激活", "链路切换", "级联故障隔离"]))

        self.sat2idx = {sat_id: i for i, sat_id in enumerate(sat_ids)}
        self.link2idx = {link_id: i + len(self.sat2idx) for i, link_id in enumerate(link_ids)}
        self.proto2idx = {p: i + len(self.sat2idx) + len(self.link2idx) for i, p in enumerate(protocols)}
        self.fault2idx = {
            f: i + len(self.sat2idx) + len(self.link2idx) + len(self.proto2idx)
            for i, f in enumerate(faults)
        }
        self.plan2idx = {
            p: i + len(self.sat2idx) + len(self.link2idx) + len(self.proto2idx) + len(self.fault2idx)
            for i, p in enumerate(plans)
        }
        self.all2idx = {**self.sat2idx, **self.link2idx, **self.proto2idx, **self.fault2idx, **self.plan2idx}
        self.idx2all = {v: k for k, v in self.all2idx.items()}
        self.num_nodes = len(self.all2idx)

    def build_hyper_adj(self, static_data: pd.DataFrame, dynamic_data: pd.DataFrame, slot: int) -> torch.Tensor:
        slot_data = dynamic_data[dynamic_data["时隙"] == slot]
        current_gateways = self.gateway_manager.get_current_gateways(slot)
        fault_data = slot_data[slot_data["故障类型"].notna()]

        fault_he_num = fault_data.shape[0]
        service_he_num = slot_data.shape[0]
        schedule_he_num = fault_data.shape[0]
        total_he = max(1, fault_he_num + service_he_num + schedule_he_num)
        H = np.zeros((self.num_nodes, total_he), dtype=np.float32)
        he_idx = 0

        for _, row in fault_data.iterrows():
            try:
                H[[
                    self.all2idx[row["故障类型"]],
                    self.all2idx[row["卫星ID"]],
                    self.all2idx[row["链路ID"]],
                    self.all2idx[row["适配协议"]],
                ], he_idx] = 1.0
                he_idx += 1
            except KeyError:
                continue

        for _, row in slot_data.iterrows():
            try:
                gateway_sat = np.random.choice(current_gateways)
                H[[
                    self.all2idx[row["卫星ID"]],
                    self.all2idx[gateway_sat],
                    self.all2idx[row["链路ID"]],
                    self.all2idx[row["适配协议"]],
                ], he_idx] = 1.0
                he_idx += 1
            except KeyError:
                continue

        available_sat = list(self.sat2idx.keys())
        available_link = list(self.link2idx.keys())
        plans = list(self.plan2idx.keys())
        for _, row in fault_data.iterrows():
            try:
                red_sat = np.random.choice([s for s in available_sat if s != row["卫星ID"]])
                red_link = np.random.choice([l for l in available_link if l != row["链路ID"]])
                fault_plan = row.get("故障预案") if isinstance(row, pd.Series) else None
                if pd.isna(fault_plan) or fault_plan not in self.plan2idx:
                    fault_plan = np.random.choice(plans)
                H[[
                    self.all2idx[row["故障类型"]],
                    self.all2idx[red_sat],
                    self.all2idx[red_link],
                    self.all2idx[fault_plan],
                ], he_idx] = 1.0
                he_idx += 1
            except (KeyError, ValueError):
                continue

        dv = np.sum(H, axis=1)
        de = np.sum(H, axis=0)
        dv[dv == 0] = 1e-8
        de[de == 0] = 1e-8
        Dv_sqrt_inv = np.diag(1.0 / np.sqrt(dv))
        De_inv = np.diag(1.0 / de)
        A = Dv_sqrt_inv @ H @ De_inv @ H.T @ Dv_sqrt_inv
        return torch.tensor(A, dtype=torch.float32, device=DEVICE)

    def static_dynamic_fusion(self, static_emb: torch.Tensor, dynamic_emb: torch.Tensor) -> torch.Tensor:
        static_enc = self.relu(self.static_encoder(static_emb))
        dynamic_enc = self.relu(self.dynamic_encoder(dynamic_emb))
        fusion = self.fusion_linear(torch.cat([static_enc, dynamic_enc], dim=-1))
        return self.layer_norm(fusion)

    def hypergraph_gate_conv(self, x: torch.Tensor, A: torch.Tensor, layer: int) -> torch.Tensor:
        x_nei = torch.matmul(A, x)
        x_concat = torch.cat([x, x_nei], dim=-1)
        z = self.sigmoid(self.z_gates[layer](x_concat))
        r = self.sigmoid(self.r_gates[layer](x_concat))
        x_candidate = self.relu(self.candidate_weights[layer](torch.cat([r * x, x_nei], dim=-1)))
        x_conv = self.relu(self.conv_weights1[layer](x_nei))
        x_conv = self.conv_weights2[layer](x_conv)
        x_new = (1 - z) * x + z * (x_conv + x_candidate)
        return self.dropout(self.layer_norm(x_new))

    def forward(self, A: torch.Tensor, static_emb: torch.Tensor, dynamic_emb: torch.Tensor) -> torch.Tensor:
        x = self.static_dynamic_fusion(static_emb, dynamic_emb)
        if not self.use_hypergraph:
            return x
        for layer in range(self.num_layers):
            x = self.hypergraph_gate_conv(x, A, layer)
        return x


class GCNTrainer:
    def __init__(self, use_hypergraph: Optional[bool] = None, model_tag: Optional[str] = None):
        self.use_hypergraph = GCN_CONFIG.get("use_hypergraph", True) if use_hypergraph is None else use_hypergraph
        self.model_tag = model_tag or ("full" if self.use_hypergraph else "w_o_hypergraph")

        self.data_gen = SatelliteDataGenerator()
        self.static_data, self.dynamic_data = self.data_gen.load_data()
        self.gcn = HyperGraphGCN(num_nodes=0, use_hypergraph=self.use_hypergraph)
        self.num_nodes = self.gcn.num_nodes
        self.model = HyperGraphGCN(num_nodes=self.num_nodes, use_hypergraph=self.use_hypergraph).to(DEVICE)
        self.optimizer = optim.Adam(self.model.parameters(), lr=GCN_CONFIG.get("lr", 1e-3))
        self.criterion = nn.MSELoss()

        os.makedirs("../data", exist_ok=True)
        suffix = "hg" if self.use_hypergraph else "nohg"
        self.embedding_save_path = f"../data/gcn_embeddings_{suffix}.npy"
        self.static_emb_save_path = f"../data/gcn_static_emb_{suffix}.npy"
        self.dynamic_emb_save_path = f"../data/gcn_dynamic_emb_{suffix}.npy"
        self.loss_curve_path = f"../data/gcn_loss_{suffix}.csv"

    def _generate_static_dynamic_emb(self) -> Tuple[torch.Tensor, torch.Tensor]:
        _seed_everything(EVAL_CONFIG.get("seed", 42))
        static_emb = torch.randn(self.num_nodes, GCN_CONFIG.get("hidden_dim", 128), device=DEVICE)
        dynamic_emb = torch.randn(self.num_nodes, GCN_CONFIG.get("hidden_dim", 128), device=DEVICE)
        np.save(self.static_emb_save_path, static_emb.detach().cpu().numpy())
        np.save(self.dynamic_emb_save_path, dynamic_emb.detach().cpu().numpy())
        return static_emb, dynamic_emb

    def train(self) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        self.model.train()
        static_emb, dynamic_emb = self._generate_static_dynamic_emb()
        loss_history: List[Tuple[int, float]] = []

        for epoch in tqdm(range(GCN_CONFIG.get("epochs", 500)), desc=f"Training HyperGraph GCN ({self.model_tag})"):
            total_loss = 0.0
            count = 0
            for slot in range(1, DYNAMIC_CONFIG.get("slot_num", 1000) + 1, 10):
                A = self.model.build_hyper_adj(self.static_data, self.dynamic_data, slot)
                embeddings = self.model(A, static_emb, dynamic_emb)
                A_pred = torch.sigmoid(torch.matmul(embeddings, embeddings.T))
                A_target = A / (torch.max(A) + 1e-8)
                loss = self.criterion(A_pred, A_target)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                count += 1

            avg_loss = total_loss / max(1, count)
            loss_history.append((epoch + 1, avg_loss))
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{GCN_CONFIG.get('epochs', 500)}, Avg Loss: {avg_loss:.4f}")

        self.model.eval()
        final_A = self.model.build_hyper_adj(self.static_data, self.dynamic_data, slot=min(500, DYNAMIC_CONFIG.get("slot_num", 1000)))
        final_embeddings = self.model(final_A, static_emb, dynamic_emb).detach().cpu().numpy()
        np.save(self.embedding_save_path, final_embeddings)
        pd.DataFrame(loss_history, columns=["epoch", "loss"]).to_csv(self.loss_curve_path, index=False)
        print(f"Embeddings saved to {self.embedding_save_path}")
        return final_embeddings, static_emb, dynamic_emb

    def load_embeddings(self) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        if not (os.path.exists(self.embedding_save_path) and os.path.exists(self.static_emb_save_path) and os.path.exists(self.dynamic_emb_save_path)):
            return self.train()
        embeddings = np.load(self.embedding_save_path)
        static_emb = torch.tensor(np.load(self.static_emb_save_path), dtype=torch.float32, device=DEVICE)
        dynamic_emb = torch.tensor(np.load(self.dynamic_emb_save_path), dtype=torch.float32, device=DEVICE)
        return embeddings, static_emb, dynamic_emb

    def get_topology_summary(self) -> np.ndarray:
        embeddings, _, _ = self.load_embeddings()
        return embeddings.mean(axis=0)


if __name__ == "__main__":
    trainer = GCNTrainer(use_hypergraph=True)
    embeddings, _, _ = trainer.load_embeddings()
    print(f"Embedding shape: {embeddings.shape}")
