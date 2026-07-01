import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import ttest_rel
from tqdm import tqdm

from config import STATIC_CONFIG, DYNAMIC_CONFIG, EVAL_CONFIG, BASELINE_CONFIG, DEVICE, GCN_CONFIG, GRAPHRAG_CONFIG, A2C_CONFIG
from data_generator import SatelliteDataGenerator
from hierarchical_A2C import HierarchicalA2CTrainer
from graphrag_retriever_tf import GraphRAGRetriever


DEFAULT_SEEDS = EVAL_CONFIG.get("seeds", [EVAL_CONFIG.get("seed", 42) + i for i in range(5)])
DEFAULT_SLOT_RANGE = EVAL_CONFIG.get("eval_slot_range", range(200, DYNAMIC_CONFIG.get("slot_num", 1000) + 1))


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class DecisionOutcome:
    success: float
    resource_util: float
    switch_delay: float
    fault_acc: float


class BaselineAlgorithms:
    def __init__(self):
        self.data_gen = SatelliteDataGenerator()
        self.static_data, self.dynamic_data = self.data_gen.load_data()
        self.G = self.build_network_graph()
        self.kg_graph = self.build_kg_graph()
        os.makedirs(EVAL_CONFIG.get("plot_save_path", "./evaluation_plots/"), exist_ok=True)

    def get_sat_load(self, slot: int, sat_id: str) -> float:
        df = self.dynamic_data[(self.dynamic_data["时隙"] == slot) & (self.dynamic_data["卫星ID"] == sat_id)]
        if df.empty:
            return 1.0
        return float(df["负载系数"].mean())

    def get_link_delay(self, slot: int, link_id: str) -> float:
        df = self.dynamic_data[(self.dynamic_data["时隙"] == slot) & (self.dynamic_data["链路ID"] == link_id)]
        if df.empty:
            return 1000.0
        return float(df["实时时延(ms)"].mean())

    def build_network_graph(self) -> nx.Graph:
        G = nx.Graph()
        for sat_id in self.data_gen.sat_ids:
            G.add_node(sat_id, type="satellite")
        for link_id in self.data_gen.link_ids:
            G.add_node(link_id, type="link")
        for _, row in self.static_data.iterrows():
            G.add_edge(row["卫星ID"], row["链路ID"], bandwidth=row["最大带宽(MHz)"], delay=row["固有时延(ms)"])
        return G

    def build_kg_graph(self) -> nx.DiGraph:
        kg = nx.DiGraph()
        for sat_id in self.data_gen.sat_ids:
            kg.add_node(sat_id, type="satellite")
        for link_id in self.data_gen.link_ids:
            kg.add_node(link_id, type="link")
        for fault in DYNAMIC_CONFIG.get("fault_types", []):
            kg.add_node(fault, type="fault")
        for pri in DYNAMIC_CONFIG.get("priority_map", {}).keys():
            kg.add_node(pri, type="priority")
        for _, row in self.dynamic_data.iterrows():
            if pd.notna(row["故障类型"]):
                kg.add_edge(row["卫星ID"], row["故障类型"], relation="has_fault")
                kg.add_edge(row["故障类型"], row["链路ID"], relation="affect_link")
            kg.add_edge(row["卫星ID"], row["业务优先级"], relation="handle_task")
            kg.add_edge(row["卫星ID"], row["链路ID"], relation="use_link")
        return kg

    def dijkstra(self, start_sat: str, end_sat: str, slot: int) -> Tuple[List[str], float]:
        edge_weights = {}
        for u, v in self.G.edges():
            link_id = u if "Link_" in u else v
            edge_weights[(u, v)] = self.get_link_delay(slot, link_id)
        try:
            path = nx.dijkstra_path(self.G, start_sat, end_sat, weight=lambda u, v, d: edge_weights.get((u, v), 1000.0))
            total_delay = sum(edge_weights.get((path[i], path[i + 1]), 1000.0) for i in range(len(path) - 1))
            return path, total_delay
        except nx.NetworkXNoPath:
            return [], 1000.0

    def floyd_warshall(self, slot: int) -> Dict[str, Dict[str, float]]:
        G = self.G.copy()
        for u, v in G.edges():
            link_id = u if "Link_" in u else v
            G[u][v]["weight"] = self.get_link_delay(slot, link_id)
        return dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))

    def simulated_annealing(self, slot: int) -> Tuple[str, float]:
        temp = BASELINE_CONFIG.get("sa_temperature", 100.0)
        cooling = BASELINE_CONFIG.get("sa_cooling_rate", 0.95)
        current_sat = np.random.choice(self.data_gen.sat_ids)
        current_score = 1.0 - self.get_sat_load(slot, current_sat)
        best_sat, best_score = current_sat, current_score
        while temp > 1e-3:
            new_sat = np.random.choice(self.data_gen.sat_ids)
            new_score = 1.0 - self.get_sat_load(slot, new_sat)
            if new_score > current_score or np.random.rand() < np.exp((new_score - current_score) / temp):
                current_sat, current_score = new_sat, new_score
                if new_score > best_score:
                    best_sat, best_score = new_sat, new_score
            temp *= cooling
        return best_sat, float(best_score)

    def kg_sdnrl(self, slot: int, sat_id: str) -> Tuple[str, str, float]:
        slot_row = self.dynamic_data[(self.dynamic_data["时隙"] == slot) & (self.dynamic_data["卫星ID"] == sat_id)]
        if slot_row.empty:
            return sat_id, self.data_gen.link_ids[0], 1000.0
        row = slot_row.iloc[0]
        target_fault = row["故障类型"]
        target_pri = row["业务优先级"]
        candidate_sats = []
        for node in self.kg_graph.nodes:
            if not str(node).startswith("Sat_"):
                continue
            has_fault = (node, target_fault) in self.kg_graph.edges if pd.notna(target_fault) else False
            has_pri = (node, target_pri) in self.kg_graph.edges
            if not has_fault and has_pri:
                candidate_sats.append(node)
        if not candidate_sats:
            candidate_sats = self.data_gen.sat_ids
        best_sat = min(candidate_sats, key=lambda s: self.get_sat_load(slot, s))
        candidate_links = [succ for succ in self.kg_graph.successors(best_sat) if str(succ).startswith("Link_")]
        if not candidate_links:
            candidate_links = self.data_gen.link_ids
        best_link = min(candidate_links, key=lambda l: self.get_link_delay(slot, l))
        return best_sat, best_link, self.get_link_delay(slot, best_link)


class FlatContextPolicy(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, num_fault_actions: int = 3, num_sched_actions: int = 4):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.fault_head = nn.Linear(hidden_dim, num_fault_actions)
        self.sched_head = nn.Linear(hidden_dim, num_sched_actions)

    def forward(self, x: torch.Tensor) -> Tuple[torch.distributions.Categorical, torch.distributions.Categorical]:
        h = self.shared(x)
        return torch.distributions.Categorical(logits=self.fault_head(h)), torch.distributions.Categorical(logits=self.sched_head(h))


class Evaluator:
    def __init__(self, seed: int, use_hypergraph: bool = True, use_dual_index: bool = True):
        seed_everything(seed)
        self.seed = seed
        self.baseline = BaselineAlgorithms()
        self.trainer_full = HierarchicalA2CTrainer(use_hypergraph=use_hypergraph, use_dual_index=use_dual_index, model_tag="full")
        self.high_policy, self.middle_policy, self.low_policy = self.trainer_full.load_model()
        self.retriever_full = self.trainer_full.retriever
        self.trainer_nohg = HierarchicalA2CTrainer(use_hypergraph=False, use_dual_index=True, model_tag="w_o_hypergraph")
        self.high_nohg, self.middle_nohg, self.low_nohg = self.trainer_nohg.load_model()
        self.retriever_nohg = self.trainer_nohg.retriever
        self.trainer_nodi = HierarchicalA2CTrainer(use_hypergraph=True, use_dual_index=False, model_tag="w_o_dual_index")
        self.high_nodi, self.middle_nodi, self.low_nodi = self.trainer_nodi.load_model()
        self.retriever_nodi = self.trainer_nodi.retriever
        self.flat_context = self._load_or_train_flat_context()

        self.eval_results: Dict[str, Dict[str, float]] = {}
        self.eval_series: Dict[str, Dict[str, List[float]]] = {}

    def _flat_model_path(self) -> str:
        base = A2C_CONFIG.get("save_path", "../trained_models/")
        os.makedirs(base, exist_ok=True)
        return os.path.join(base, "flat_context_policy.pth")

    def _load_or_train_flat_context(self) -> FlatContextPolicy:
        model = FlatContextPolicy(input_dim=GCN_CONFIG.get("hidden_dim", 128) * 2).to(DEVICE)
        path = self._flat_model_path()
        if os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location=DEVICE))
            model.eval()
            return model
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
        loss_fn = nn.CrossEntropyLoss()
        epochs = BASELINE_CONFIG.get("flat_rl_epochs", 100)
        for _ in tqdm(range(epochs), desc="Training flat context policy"):
            sampled = self.baseline.dynamic_data.sample(min(512, len(self.baseline.dynamic_data)), random_state=self.seed)
            total_loss = 0.0
            for _, row in sampled.iterrows():
                sat_id = row["卫星ID"]
                slot = int(row["时隙"])
                sat_emb = torch.tensor(self.retriever_full.get_node_embedding(sat_id), dtype=torch.float32, device=DEVICE)
                ctx = torch.tensor(self.retriever_full.get_state_context(sat_id, slot), dtype=torch.float32, device=DEVICE)
                state = torch.cat([sat_emb, ctx], dim=-1).unsqueeze(0)
                fault_dist, sched_dist = model(state)
                true_fault = 0 if pd.isna(row["故障类型"]) else DYNAMIC_CONFIG.get("fault_types", []).index(row["故障类型"])
                heuristic_sched = 1 if float(row["实时时延(ms)"]) > float(row["时延需求(ms)"]) else 0
                loss = loss_fn(fault_dist.logits, torch.tensor([true_fault], device=DEVICE)) + \
                    loss_fn(sched_dist.logits, torch.tensor([heuristic_sched], device=DEVICE))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
        torch.save(model.state_dict(), path)
        model.eval()
        return model

    def _row_metrics(self, chosen_sat: str, chosen_link: str, pred_fault_idx: int, true_fault: Optional[str], slot: int, delay_req: float) -> DecisionOutcome:
        load = self.baseline.get_sat_load(slot, chosen_sat)
        delay = self.baseline.get_link_delay(slot, chosen_link)
        success = 1.0 if delay < delay_req else 0.0
        resource_util = max(0.0, 1.0 - load)
        switch_delay = delay
        true_fault_idx = 0 if pd.isna(true_fault) else DYNAMIC_CONFIG.get("fault_types", []).index(true_fault)
        fault_acc = 1.0 if pred_fault_idx == true_fault_idx else 0.0
        return DecisionOutcome(success, resource_util, switch_delay, fault_acc)

    def _choose_low_action_target(self, slot: int, current_sat: str, action: int) -> Tuple[str, str]:
        slot_data = self.baseline.dynamic_data[self.baseline.dynamic_data["时隙"] == slot]
        if slot_data.empty:
            return current_sat, self.baseline.data_gen.link_ids[0]
        candidate_sats = slot_data["卫星ID"].unique().tolist()
        if action == 0:
            chosen_sat = min(candidate_sats, key=lambda s: self.baseline.get_sat_load(slot, s))
        elif action == 1:
            chosen_sat = current_sat
        elif action == 2:
            chosen_sat = min(candidate_sats, key=lambda s: self.baseline.get_sat_load(slot, s) + 0.2)
        else:
            chosen_sat = min(candidate_sats, key=lambda s: self.baseline.get_sat_load(slot, s))
        candidate_links = slot_data[slot_data["卫星ID"] == chosen_sat]["链路ID"].tolist()
        if not candidate_links:
            candidate_links = self.baseline.data_gen.link_ids
        chosen_link = min(candidate_links, key=lambda l: self.baseline.get_link_delay(slot, l))
        return chosen_sat, chosen_link

    def _eval_hrl_variant(self, row: pd.Series, variant: str) -> DecisionOutcome:
        sat_id = row["卫星ID"]
        slot = int(row["时隙"])
        true_fault = row["故障类型"]
        delay_req = float(row["时延需求(ms)"])
        if variant == "full":
            retriever = self.retriever_full
            high_policy, middle_policy, low_policy = self.high_policy, self.middle_policy, self.low_policy
        elif variant == "w/o_hypergraph":
            retriever = self.retriever_nohg
            high_policy, middle_policy, low_policy = self.high_nohg, self.middle_nohg, self.low_nohg
        else:
            retriever = self.retriever_nodi
            high_policy, middle_policy, low_policy = self.high_nodi, self.middle_nodi, self.low_nodi

        sat_emb = torch.tensor(retriever.get_node_embedding(sat_id), dtype=torch.float32, device=DEVICE)
        ctx = torch.tensor(retriever.get_state_context(sat_id, slot, disable_dual_index=(variant == "w/o_dual_index")), dtype=torch.float32, device=DEVICE)
        high_state = torch.cat([sat_emb, ctx], dim=-1).unsqueeze(0)
        high_action = torch.argmax(high_policy(high_state).logits, dim=-1).item()
        if high_action == 0:
            pred_fault_idx = 0
            chosen_sat, chosen_link = sat_id, row["链路ID"]
        else:
            middle_local = torch.zeros(3, dtype=torch.float32, device=DEVICE)
            if pd.notna(true_fault):
                idx = DYNAMIC_CONFIG.get("fault_types", []).index(true_fault)
                if idx < 3:
                    middle_local[idx] = 1.0
            middle_state = torch.cat([sat_emb, ctx, middle_local], dim=-1).unsqueeze(0)
            pred_fault_idx = torch.argmax(middle_policy(middle_state).logits, dim=-1).item()
            low_local = torch.zeros(STATIC_CONFIG["sat_num"], dtype=torch.float32, device=DEVICE)
            sat_idx = max(0, min(STATIC_CONFIG["sat_num"] - 1, int(sat_id.split("_")[1]) - 1))
            low_local[sat_idx] = 1.0
            low_state = torch.cat([sat_emb, ctx, low_local], dim=-1).unsqueeze(0)
            low_action = torch.argmax(low_policy(low_state).logits, dim=-1).item()
            chosen_sat, chosen_link = self._choose_low_action_target(slot, sat_id, low_action)
        return self._row_metrics(chosen_sat, chosen_link, pred_fault_idx, true_fault, slot, delay_req)

    def _eval_no_hierarchical(self, row: pd.Series) -> DecisionOutcome:
        sat_id = row["卫星ID"]
        slot = int(row["时隙"])
        true_fault = row["故障类型"]
        delay_req = float(row["时延需求(ms)"])
        sat_emb = torch.tensor(self.retriever_full.get_node_embedding(sat_id), dtype=torch.float32, device=DEVICE)
        ctx = torch.tensor(self.retriever_full.get_state_context(sat_id, slot), dtype=torch.float32, device=DEVICE)
        state = torch.cat([sat_emb, ctx], dim=-1).unsqueeze(0)
        fault_dist, sched_dist = self.flat_context(state)
        pred_fault_idx = torch.argmax(fault_dist.logits, dim=-1).item()
        sched_action = torch.argmax(sched_dist.logits, dim=-1).item()
        chosen_sat, chosen_link = self._choose_low_action_target(slot, sat_id, sched_action)
        return self._row_metrics(chosen_sat, chosen_link, pred_fault_idx, true_fault, slot, delay_req)

    def _eval_classical(self, row: pd.Series, algorithm_name: str) -> DecisionOutcome:
        sat_id = row["卫星ID"]
        slot = int(row["时隙"])
        true_fault = row["故障类型"]
        delay_req = float(row["时延需求(ms)"])
        if algorithm_name == "Dijkstra":
            end_sat = np.random.choice(self.baseline.data_gen.sat_ids)
            path, delay = self.baseline.dijkstra(sat_id, end_sat, slot)
            chosen_link = next((p for p in path if isinstance(p, str) and p.startswith("Link_")), row["链路ID"])
            return self._row_metrics(sat_id, chosen_link, 0, true_fault, slot, delay_req)
        if algorithm_name == "Floyd-Warshall":
            fw = self.baseline.floyd_warshall(slot)
            avg_delay = np.mean(list(fw.get(sat_id, {sat_id: 1000.0}).values())) if sat_id in fw else 1000.0
            chosen_link = row["链路ID"]
            outcome = self._row_metrics(sat_id, chosen_link, 0, true_fault, slot, delay_req)
            outcome.switch_delay = float(avg_delay)
            outcome.success = 1.0 if avg_delay < delay_req else 0.0
            return outcome
        if algorithm_name == "Simulated Annealing":
            best_sat, _ = self.baseline.simulated_annealing(slot)
            candidate_links = self.baseline.static_data[self.baseline.static_data["卫星ID"] == best_sat]["链路ID"].tolist()
            best_link = min(candidate_links, key=lambda l: self.baseline.get_link_delay(slot, l)) if candidate_links else row["链路ID"]
            return self._row_metrics(best_sat, best_link, 0, true_fault, slot, delay_req)
        if algorithm_name == "KG-SDNRL":
            best_sat, best_link, _ = self.baseline.kg_sdnrl(slot, sat_id)
            pred_fault_idx = 0 if pd.isna(true_fault) else 1
            return self._row_metrics(best_sat, best_link, pred_fault_idx, true_fault, slot, delay_req)
        raise ValueError(f"Unsupported algorithm: {algorithm_name}")

    def compute_metrics(self, algorithm_name: str, slot_range=DEFAULT_SLOT_RANGE) -> None:
        task_success, resource_util, link_delay, fault_acc = [], [], [], []
        per_slot_series = {"任务完成率": [], "资源利用率": [], "链路切换时延": [], "故障定位准确率": []}
        for slot in tqdm(slot_range, desc=f"Evaluating {algorithm_name} (seed={self.seed})"):
            slot_data = self.baseline.dynamic_data[self.baseline.dynamic_data["时隙"] == slot]
            if slot_data.empty:
                continue
            slot_outcomes = []
            for _, row in slot_data.iterrows():
                if algorithm_name in ["HRL+GraphRAG", "full"]:
                    outcome = self._eval_hrl_variant(row, "full")
                elif algorithm_name == "w/o_hypergraph":
                    outcome = self._eval_hrl_variant(row, "w/o_hypergraph")
                elif algorithm_name == "w/o_dual_index":
                    outcome = self._eval_hrl_variant(row, "w/o_dual_index")
                elif algorithm_name == "w/o_hierarchical":
                    outcome = self._eval_no_hierarchical(row)
                else:
                    outcome = self._eval_classical(row, algorithm_name)
                slot_outcomes.append(outcome)
            slot_success = float(np.mean([o.success for o in slot_outcomes]))
            slot_resource = float(np.mean([o.resource_util for o in slot_outcomes]))
            slot_delay = float(np.mean([o.switch_delay for o in slot_outcomes]))
            slot_fault = float(np.mean([o.fault_acc for o in slot_outcomes]))

            task_success.append(slot_success)
            resource_util.append(slot_resource)
            link_delay.append(slot_delay)
            fault_acc.append(slot_fault)

            per_slot_series["任务完成率"].append(slot_success)
            per_slot_series["资源利用率"].append(slot_resource)
            per_slot_series["链路切换时延"].append(slot_delay)
            per_slot_series["故障定位准确率"].append(slot_fault)

        self.eval_results[algorithm_name] = {
            "故障定位准确率": float(np.mean(fault_acc)) if fault_acc else 0.0,
            "资源利用率": float(np.mean(resource_util)) if resource_util else 0.0,
            "链路切换时延": float(np.mean(link_delay)) if link_delay else 0.0,
            "任务完成率": float(np.mean(task_success)) if task_success else 0.0,
        }
        self.eval_series[algorithm_name] = per_slot_series

    def export_raw_series(self, algorithm_name: str) -> pd.DataFrame:
        df = pd.DataFrame(self.eval_series[algorithm_name])
        df["slot"] = list(DEFAULT_SLOT_RANGE)[: len(df)]
        df["algorithm"] = algorithm_name
        df["seed"] = self.seed
        return df


def export_experiment_metadata() -> None:
    meta = {
        "sat_num": STATIC_CONFIG["sat_num"],
        "link_num": STATIC_CONFIG["link_num"],
        "gateway_sat_num": STATIC_CONFIG.get("gateway_sat_num", 6),
        "orbit_height_km": STATIC_CONFIG.get("orbit_height"),
        "orbit_inclination_deg": STATIC_CONFIG.get("orbit_inclination"),
        "orbit_cycle_min": STATIC_CONFIG.get("orbit_cycle"),
        "slot_num": DYNAMIC_CONFIG.get("slot_num", 1000),
        "time_slot_s": DYNAMIC_CONFIG.get("time_slot", 1),
        "poisson_lambda": DYNAMIC_CONFIG.get("poisson_lambda"),
        "fault_prob": DYNAMIC_CONFIG.get("fault_prob"),
        "link_fault_prob": DYNAMIC_CONFIG.get("link_fault_prob"),
        "gcn_hidden_dim": GCN_CONFIG.get("hidden_dim", 128),
        "gcn_num_layers": GCN_CONFIG.get("num_layers", 3),
        "gcn_epochs": GCN_CONFIG.get("epochs", 500),
        "graphrag_top_k": GRAPHRAG_CONFIG.get("top_k", 5),
        "a2c_hidden_dim": A2C_CONFIG.get("hidden_dim", 256),
        "a2c_lr": A2C_CONFIG.get("lr", 3e-4),
        "a2c_gamma": A2C_CONFIG.get("gamma", 0.99),
        "a2c_gae_lambda": A2C_CONFIG.get("gae_lambda", 0.95),
        "eval_seeds": DEFAULT_SEEDS,
        "eval_slot_range": [DEFAULT_SLOT_RANGE.start, DEFAULT_SLOT_RANGE.stop - 1],
    }
    out_dir = EVAL_CONFIG.get("plot_save_path", "./evaluation_plots/")
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame([meta]).to_csv(os.path.join(out_dir, "experiment_metadata.csv"), index=False, encoding="utf-8")


def summarize_results(raw_df: pd.DataFrame) -> pd.DataFrame:
    summary = raw_df.groupby(["algorithm", "metric"])["value"].agg(["mean", "std"]).reset_index()
    summary["mean_std"] = summary.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)
    out_dir = EVAL_CONFIG.get("plot_save_path", "./evaluation_plots/")
    summary.to_csv(os.path.join(out_dir, "evaluation_mean_std.csv"), index=False, encoding="utf-8")
    return summary


def significance_test(raw_df: pd.DataFrame, anchor: str = "HRL+GraphRAG") -> pd.DataFrame:
    metrics = raw_df["metric"].unique().tolist()
    algorithms = [a for a in raw_df["algorithm"].unique() if a != anchor]
    rows = []
    for metric in metrics:
        anchor_vals = raw_df[(raw_df["algorithm"] == anchor) & (raw_df["metric"] == metric)].sort_values("seed")["value"].values
        for alg in algorithms:
            comp_vals = raw_df[(raw_df["algorithm"] == alg) & (raw_df["metric"] == metric)].sort_values("seed")["value"].values
            if len(anchor_vals) == len(comp_vals) and len(anchor_vals) > 1:
                _, p_value = ttest_rel(anchor_vals, comp_vals)
                rows.append({"metric": metric, "vs": alg, "p_value": float(p_value)})
    out_df = pd.DataFrame(rows)
    out_dir = EVAL_CONFIG.get("plot_save_path", "./evaluation_plots/")
    out_df.to_csv(os.path.join(out_dir, "significance_test.csv"), index=False, encoding="utf-8")
    return out_df


def plot_mean_std_series(series_df: pd.DataFrame, algorithms: List[str], metric: str, filename: str, logy: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    metric_df = series_df[series_df["metric"] == metric]
    for alg in algorithms:
        df = metric_df[metric_df["algorithm"] == alg].sort_values("slot")
        if df.empty:
            continue
        ax.plot(df["slot"], df["mean"], label=alg, linewidth=2.2)
        ax.fill_between(df["slot"], df["mean"] - df["std"], df["mean"] + df["std"], alpha=0.15)
    ax.set_xlabel("Time Slot")
    ax.set_ylabel(metric)
    if logy:
        ax.set_yscale("log")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(frameon=True)
    plt.tight_layout()
    out_dir = EVAL_CONFIG.get("plot_save_path", "./evaluation_plots/")
    plt.savefig(os.path.join(out_dir, filename), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = EVAL_CONFIG.get("plot_save_path", "./evaluation_plots/")
    os.makedirs(out_dir, exist_ok=True)
    export_experiment_metadata()

    baseline_algorithms = ["HRL+GraphRAG", "Dijkstra", "Floyd-Warshall", "Simulated Annealing", "KG-SDNRL"]
    ablation_algorithms = ["HRL+GraphRAG", "w/o_hypergraph", "w/o_dual_index", "w/o_hierarchical"]
    all_algorithms = ["HRL+GraphRAG", "Dijkstra", "Floyd-Warshall", "Simulated Annealing", "KG-SDNRL", "w/o_hypergraph", "w/o_dual_index", "w/o_hierarchical"]

    raw_rows = []
    series_rows = []
    for seed in DEFAULT_SEEDS:
        evaluator = Evaluator(seed=seed)
        for alg in all_algorithms:
            evaluator.compute_metrics(alg, slot_range=DEFAULT_SLOT_RANGE)
            for metric, value in evaluator.eval_results[alg].items():
                raw_rows.append({"seed": seed, "algorithm": alg, "metric": metric, "value": value})
            slot_df = evaluator.export_raw_series(alg)
            for metric in ["任务完成率", "资源利用率", "链路切换时延", "故障定位准确率"]:
                tmp = slot_df[["slot", metric, "algorithm", "seed"]].rename(columns={metric: "value"})
                tmp["metric"] = metric
                series_rows.append(tmp)

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(os.path.join(out_dir, "raw_multi_seed_results.csv"), index=False, encoding="utf-8")
    summary = summarize_results(raw_df)
    significance_test(raw_df, anchor="HRL+GraphRAG")

    series_df = pd.concat(series_rows, ignore_index=True)
    series_summary = series_df.groupby(["algorithm", "metric", "slot"])["value"].agg(["mean", "std"]).reset_index()
    series_summary.to_csv(os.path.join(out_dir, "series_mean_std.csv"), index=False, encoding="utf-8")

    plot_mean_std_series(series_summary, baseline_algorithms, "任务完成率", "task_success_mean_std.png")
    plot_mean_std_series(series_summary, baseline_algorithms, "资源利用率", "resource_util_mean_std.png")
    plot_mean_std_series(series_summary, baseline_algorithms, "链路切换时延", "switch_delay_mean_std.png", logy=True)
    plot_mean_std_series(series_summary, baseline_algorithms, "故障定位准确率", "fault_acc_mean_std.png")
    plot_mean_std_series(series_summary, ablation_algorithms, "任务完成率", "ablation_task_success.png")
    plot_mean_std_series(series_summary, ablation_algorithms, "资源利用率", "ablation_resource_util.png")
    plot_mean_std_series(series_summary, ablation_algorithms, "链路切换时延", "ablation_switch_delay.png", logy=True)
    plot_mean_std_series(series_summary, ablation_algorithms, "故障定位准确率", "ablation_fault_acc.png")

    baseline_table = summary[summary["algorithm"].isin(baseline_algorithms)].pivot(index="algorithm", columns="metric", values="mean_std")
    ablation_table = summary[summary["algorithm"].isin(ablation_algorithms)].pivot(index="algorithm", columns="metric", values="mean_std")
    baseline_table.to_csv(os.path.join(out_dir, "baseline_summary_table.csv"), encoding="utf-8")
    ablation_table.to_csv(os.path.join(out_dir, "ablation_summary_table.csv"), encoding="utf-8")

    print("Saved:")
    print(os.path.join(out_dir, "experiment_metadata.csv"))
    print(os.path.join(out_dir, "raw_multi_seed_results.csv"))
    print(os.path.join(out_dir, "evaluation_mean_std.csv"))
    print(os.path.join(out_dir, "significance_test.csv"))
    print(os.path.join(out_dir, "baseline_summary_table.csv"))
    print(os.path.join(out_dir, "ablation_summary_table.csv"))


if __name__ == "__main__":
    main()
