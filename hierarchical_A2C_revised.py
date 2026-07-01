import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from tqdm import tqdm

from config import STATIC_CONFIG, DYNAMIC_CONFIG, A2C_CONFIG, DEVICE, EVAL_CONFIG, GCN_CONFIG
from data_generator import SatelliteDataGenerator
from graphrag_retriever_tf import GraphRAGRetriever
from gateway_management import GatewayManager


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_seed_everything(EVAL_CONFIG.get("seed", 42))


class HighLevelPolicy(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = A2C_CONFIG.get("hidden_dim", 256), num_actions: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> Categorical:
        return Categorical(logits=self.net(x))


class MiddleLevelPolicy(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = A2C_CONFIG.get("hidden_dim", 256), num_actions: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> Categorical:
        return Categorical(logits=self.net(x))


class LowLevelPolicy(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = A2C_CONFIG.get("hidden_dim", 256), num_actions: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> Categorical:
        return Categorical(logits=self.net(x))


class GraphRAGReward:
    def __init__(self, retriever: GraphRAGRetriever, static_data: pd.DataFrame, dynamic_data: pd.DataFrame):
        self.retriever = retriever
        self.static_data = static_data
        self.dynamic_data = dynamic_data
        self.fault2idx = {f: i for i, f in enumerate(DYNAMIC_CONFIG.get("fault_types", []))}
        self.gateway_manager = GatewayManager()

    def calculate_jain_index(self, slot: int) -> float:
        slot_data = self.dynamic_data[self.dynamic_data["时隙"] == slot]
        loads = slot_data["负载系数"].values.astype(np.float32)
        if len(loads) == 0:
            return 1.0
        return float((np.sum(loads) ** 2) / (len(loads) * np.sum(loads ** 2) + 1e-8))

    def high_level_reward(self, action: int, slot: int, sat_id: str) -> float:
        slot_data = self.dynamic_data[(self.dynamic_data["时隙"] == slot) & (self.dynamic_data["卫星ID"] == sat_id)]
        if slot_data.empty:
            return 0.0
        true_fault = slot_data["故障类型"].iloc[0]
        is_abnormal = 0 if pd.isna(true_fault) else 1
        acc_reward = 1.0 if (action == 1 and is_abnormal) or (action == 0 and not is_abnormal) else -0.5
        avg_sim = np.mean([s for _, s in self.retriever.retrieve(sat_id, top_k=5)])
        return float(acc_reward * (1.0 + avg_sim))

    def middle_level_reward(self, pred_fault_idx: int, true_fault: Optional[str], slot: int) -> float:
        if pd.isna(true_fault):
            base_reward = 1.0 if pred_fault_idx == 0 else -0.5
        else:
            true_fault_idx = self.fault2idx.get(true_fault, 0)
            base_reward = 1.0 if pred_fault_idx == true_fault_idx else -0.5
        query = f"{true_fault} 的处置预案" if pd.notna(true_fault) else "无故障预案"
        top_k = self.retriever.retrieve_static(query, top_k=5)
        avg_sim = np.mean([s for _, s, _ in top_k]) if top_k else 0.0
        return float(base_reward * (1.0 + avg_sim))

    def low_level_reward(self, action: int, slot: int, res_sat_id: str) -> float:
        slot_data = self.dynamic_data[(self.dynamic_data["时隙"] == slot) & (self.dynamic_data["卫星ID"] == res_sat_id)]
        if slot_data.empty:
            return -1.0
        row = slot_data.iloc[0]
        load = float(row["负载系数"])
        delay = float(row["实时时延(ms)"])
        delay_req = float(row["时延需求(ms)"])
        succ_reward = 1.0 if delay < delay_req else -0.5
        load_reward = 1.0 - load
        action_cost = [0.1, 0.2, 0.2, 0.4][action]
        jain_reward = self.calculate_jain_index(slot)
        return float(0.4 * succ_reward + 0.3 * load_reward + 0.3 * jain_reward - action_cost)


class A2C:
    def __init__(self, actor: nn.Module, critic: nn.Module, optimizer: optim.Optimizer, gamma: float, gae_lambda: float):
        self.actor = actor
        self.critic = critic
        self.optimizer = optimizer
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.mse_loss = nn.MSELoss()

    def compute_gae(self, rewards: List[float], dones: List[int], values: List[float]) -> Tuple[np.ndarray, np.ndarray]:
        advantages: List[float] = []
        adv = 0.0
        next_value = values[-1]
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            adv = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * adv
            advantages.insert(0, adv)
            next_value = values[t]
        returns = np.array(advantages) + np.array(values[:-1])
        advantages = (np.array(advantages) - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        return advantages, returns

    def update(self, states: torch.Tensor, actions: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor, returns: torch.Tensor) -> float:
        dist = self.actor(states)
        new_log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()
        ratio = torch.exp(new_log_probs - old_log_probs)
        policy_loss = -torch.mean(ratio * advantages)
        values = self.critic(states).squeeze(-1)
        value_loss = self.mse_loss(values, returns)
        total_loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
        self.optimizer.step()
        return float(total_loss.item())


class HierarchicalA2CTrainer:
    def __init__(self, use_hypergraph: bool = True, use_dual_index: bool = True, model_tag: str = "full"):
        self.use_hypergraph = use_hypergraph
        self.use_dual_index = use_dual_index
        self.model_tag = model_tag

        self.data_gen = SatelliteDataGenerator()
        self.static_data, self.dynamic_data = self.data_gen.load_data()
        self.retriever = GraphRAGRetriever(use_hypergraph=use_hypergraph, use_dual_index=use_dual_index, model_tag=model_tag)
        self.reward_fn = GraphRAGReward(self.retriever, self.static_data, self.dynamic_data)
        self.gateway_manager = GatewayManager()

        self.hidden_dim = GCN_CONFIG.get("hidden_dim", 128)
        high_in = self.hidden_dim * 2
        middle_in = self.hidden_dim * 2 + 3
        low_in = self.hidden_dim * 2 + STATIC_CONFIG["sat_num"]

        self.high_actor = HighLevelPolicy(input_dim=high_in).to(DEVICE)
        self.high_critic = nn.Sequential(nn.Linear(high_in, A2C_CONFIG.get("hidden_dim", 256)), nn.ReLU(), nn.Linear(A2C_CONFIG.get("hidden_dim", 256), 1)).to(DEVICE)
        self.middle_actor = MiddleLevelPolicy(input_dim=middle_in).to(DEVICE)
        self.middle_critic = nn.Sequential(nn.Linear(middle_in, A2C_CONFIG.get("hidden_dim", 256)), nn.ReLU(), nn.Linear(A2C_CONFIG.get("hidden_dim", 256), 1)).to(DEVICE)
        self.low_actor = LowLevelPolicy(input_dim=low_in).to(DEVICE)
        self.low_critic = nn.Sequential(nn.Linear(low_in, A2C_CONFIG.get("hidden_dim", 256)), nn.ReLU(), nn.Linear(A2C_CONFIG.get("hidden_dim", 256), 1)).to(DEVICE)

        lr = A2C_CONFIG.get("lr", 3e-4)
        self.high_a2c = A2C(self.high_actor, self.high_critic, optim.Adam(list(self.high_actor.parameters()) + list(self.high_critic.parameters()), lr=lr), A2C_CONFIG.get("gamma", 0.99), A2C_CONFIG.get("gae_lambda", 0.95))
        self.middle_a2c = A2C(self.middle_actor, self.middle_critic, optim.Adam(list(self.middle_actor.parameters()) + list(self.middle_critic.parameters()), lr=lr), A2C_CONFIG.get("gamma", 0.99), A2C_CONFIG.get("gae_lambda", 0.95))
        self.low_a2c = A2C(self.low_actor, self.low_critic, optim.Adam(list(self.low_actor.parameters()) + list(self.low_critic.parameters()), lr=lr), A2C_CONFIG.get("gamma", 0.99), A2C_CONFIG.get("gae_lambda", 0.95))

        os.makedirs(A2C_CONFIG.get("save_path", "../trained_models/"), exist_ok=True)

    def _sat_emb(self, sat_id: str) -> torch.Tensor:
        return torch.tensor(self.retriever.get_node_embedding(sat_id), dtype=torch.float32, device=DEVICE)

    def _ctx(self, sat_id: str, slot: int) -> torch.Tensor:
        ctx = self.retriever.get_state_context(sat_id, slot, disable_dual_index=not self.use_dual_index)
        return torch.tensor(ctx, dtype=torch.float32, device=DEVICE)

    def build_high_state(self, sat_id: str, slot: int) -> torch.Tensor:
        return torch.cat([self._sat_emb(sat_id), self._ctx(sat_id, slot)], dim=-1)

    def build_middle_state(self, sat_id: str, slot: int, true_fault: Optional[str]) -> torch.Tensor:
        local = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        if pd.notna(true_fault):
            fault_map = {f: i for i, f in enumerate(DYNAMIC_CONFIG.get("fault_types", []))}
            idx = fault_map.get(true_fault, 0)
            if idx < 3:
                local[idx] = 1.0
        return torch.cat([self._sat_emb(sat_id), self._ctx(sat_id, slot), local], dim=-1)

    def build_low_state(self, sat_id: str, slot: int, res_sat_id: str) -> torch.Tensor:
        local = torch.zeros(STATIC_CONFIG["sat_num"], dtype=torch.float32, device=DEVICE)
        res_idx = max(0, min(STATIC_CONFIG["sat_num"] - 1, int(res_sat_id.split("_")[1]) - 1))
        local[res_idx] = 1.0
        return torch.cat([self._sat_emb(sat_id), self._ctx(sat_id, slot), local], dim=-1)

    def train(self) -> None:
        history_high, history_middle, history_low = [], [], []
        slot_step = A2C_CONFIG.get("trajectory_step", 50)
        epochs = A2C_CONFIG.get("epochs", 10000)
        for epoch in tqdm(range(epochs), desc=f"Training Hierarchical A2C ({self.model_tag})"):
            high_data = {"states": [], "actions": [], "log_probs": [], "rewards": [], "dones": [], "values": []}
            middle_data = {"states": [], "actions": [], "log_probs": [], "rewards": [], "dones": [], "values": []}
            low_data = {"states": [], "actions": [], "log_probs": [], "rewards": [], "dones": [], "values": []}

            for slot in range(1, DYNAMIC_CONFIG.get("slot_num", 1000) + 1, slot_step):
                slot_data = self.dynamic_data[self.dynamic_data["时隙"] == slot]
                if slot_data.empty:
                    continue
                sat_id = np.random.choice(slot_data["卫星ID"].unique())
                row = slot_data[slot_data["卫星ID"] == sat_id].iloc[0]
                true_fault = row["故障类型"]
                done = 1 if slot % slot_step == 0 else 0

                high_state = self.build_high_state(sat_id, slot)
                high_dist = self.high_actor(high_state.unsqueeze(0))
                high_action = high_dist.sample()
                high_value = self.high_critic(high_state.unsqueeze(0)).item()
                high_reward = self.reward_fn.high_level_reward(high_action.item(), slot, sat_id)
                high_data["states"].append(high_state)
                high_data["actions"].append(high_action)
                high_data["log_probs"].append(high_dist.log_prob(high_action))
                high_data["rewards"].append(high_reward)
                high_data["dones"].append(done)
                high_data["values"].append(high_value)

                if high_action.item() in [1, 2]:
                    middle_state = self.build_middle_state(sat_id, slot, true_fault)
                    middle_dist = self.middle_actor(middle_state.unsqueeze(0))
                    middle_action = middle_dist.sample()
                    middle_value = self.middle_critic(middle_state.unsqueeze(0)).item()
                    middle_reward = self.reward_fn.middle_level_reward(middle_action.item(), true_fault, slot)
                    middle_data["states"].append(middle_state)
                    middle_data["actions"].append(middle_action)
                    middle_data["log_probs"].append(middle_dist.log_prob(middle_action))
                    middle_data["rewards"].append(middle_reward)
                    middle_data["dones"].append(done)
                    middle_data["values"].append(middle_value)

                    res_sat_id = np.random.choice(slot_data["卫星ID"].unique())
                    low_state = self.build_low_state(sat_id, slot, res_sat_id)
                    low_dist = self.low_actor(low_state.unsqueeze(0))
                    low_action = low_dist.sample()
                    low_value = self.low_critic(low_state.unsqueeze(0)).item()
                    low_reward = self.reward_fn.low_level_reward(low_action.item(), slot, res_sat_id)
                    low_data["states"].append(low_state)
                    low_data["actions"].append(low_action)
                    low_data["log_probs"].append(low_dist.log_prob(low_action))
                    low_data["rewards"].append(low_reward)
                    low_data["dones"].append(done)
                    low_data["values"].append(low_value)

            if high_data["states"]:
                states = torch.stack(high_data["states"])
                actions = torch.stack(high_data["actions"])
                old_log_probs = torch.stack(high_data["log_probs"]).detach()
                adv, ret = self.high_a2c.compute_gae(high_data["rewards"], high_data["dones"], high_data["values"] + [0.0])
                self.high_a2c.update(states, actions, old_log_probs, torch.tensor(adv, dtype=torch.float32, device=DEVICE), torch.tensor(ret, dtype=torch.float32, device=DEVICE))

            if middle_data["states"]:
                states = torch.stack(middle_data["states"])
                actions = torch.stack(middle_data["actions"])
                old_log_probs = torch.stack(middle_data["log_probs"]).detach()
                adv, ret = self.middle_a2c.compute_gae(middle_data["rewards"], middle_data["dones"], middle_data["values"] + [0.0])
                self.middle_a2c.update(states, actions, old_log_probs, torch.tensor(adv, dtype=torch.float32, device=DEVICE), torch.tensor(ret, dtype=torch.float32, device=DEVICE))

            if low_data["states"]:
                states = torch.stack(low_data["states"])
                actions = torch.stack(low_data["actions"])
                old_log_probs = torch.stack(low_data["log_probs"]).detach()
                adv, ret = self.low_a2c.compute_gae(low_data["rewards"], low_data["dones"], low_data["values"] + [0.0])
                self.low_a2c.update(states, actions, old_log_probs, torch.tensor(adv, dtype=torch.float32, device=DEVICE), torch.tensor(ret, dtype=torch.float32, device=DEVICE))

            history_high.append(np.mean(high_data["rewards"]) if high_data["rewards"] else np.nan)
            history_middle.append(np.mean(middle_data["rewards"]) if middle_data["rewards"] else np.nan)
            history_low.append(np.mean(low_data["rewards"]) if low_data["rewards"] else np.nan)

        self._save_models()
        self._save_training_curves(history_high, history_middle, history_low)

    def _model_path(self, level: str) -> str:
        base = A2C_CONFIG.get("save_path", "../trained_models/")
        return os.path.join(base, f"{level}_{self.model_tag}.pth")

    def _save_models(self) -> None:
        torch.save(self.high_actor.state_dict(), self._model_path("high_actor"))
        torch.save(self.middle_actor.state_dict(), self._model_path("middle_actor"))
        torch.save(self.low_actor.state_dict(), self._model_path("low_actor"))

    def _save_training_curves(self, h_hist: List[float], m_hist: List[float], l_hist: List[float]) -> None:
        plot_dir = EVAL_CONFIG.get("plot_save_path", "./evaluation_plots/")
        os.makedirs(plot_dir, exist_ok=True)
        pd.DataFrame({"Epoch": range(1, len(h_hist) + 1), "High_Reward": h_hist, "Middle_Reward": m_hist, "Low_Reward": l_hist}).to_csv(
            os.path.join(plot_dir, f"hrl_reward_history_{self.model_tag}.csv"), index=False
        )
        fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
        ax.plot(pd.Series(h_hist).ffill().rolling(window=20, min_periods=1).mean(), label="High-level")
        ax.plot(pd.Series(m_hist).ffill().rolling(window=20, min_periods=1).mean(), label="Middle-level")
        ax.plot(pd.Series(l_hist).ffill().rolling(window=20, min_periods=1).mean(), label="Low-level")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Average Reward")
        ax.legend()
        ax.grid(True, linestyle=":", alpha=0.7)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"hrl_training_convergence_{self.model_tag}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    def load_model(self):
        paths = [self._model_path("high_actor"), self._model_path("middle_actor"), self._model_path("low_actor")]
        if not all(os.path.exists(p) for p in paths):
            print(f"[Info] Missing model weights for {self.model_tag}; training from scratch.")
            self.train()
        self.high_actor.load_state_dict(torch.load(self._model_path("high_actor"), map_location=DEVICE))
        self.middle_actor.load_state_dict(torch.load(self._model_path("middle_actor"), map_location=DEVICE))
        self.low_actor.load_state_dict(torch.load(self._model_path("low_actor"), map_location=DEVICE))
        self.high_actor.eval()
        self.middle_actor.eval()
        self.low_actor.eval()
        return self.high_actor, self.middle_actor, self.low_actor


if __name__ == "__main__":
    trainer = HierarchicalA2CTrainer(use_hypergraph=True, use_dual_index=True, model_tag="full")
    trainer.train()
