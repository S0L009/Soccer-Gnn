import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import HeteroConv, TransformerConv


class MatchOutcomeGNN(nn.Module):

    def __init__(self, hidden_dim=24):
        super().__init__()

        # =====================================================
        # EDGE FEATURE DIMENSIONS
        # =====================================================
        edge_dims = {
            ('player','pass','player'): 5,
            ('player','support','player'): 1,
            ('player','minutes','player'): 1,
            ('player','duel','player'): 1,
            ('player','pressure','player'): 2,
            ('player','zone_conflict','player'): 1,
        }

        # =====================================================
        # GNN LAYER 1
        # =====================================================
        self.conv1 = HeteroConv({
            rel: TransformerConv(
                (-1, -1),
                hidden_dim,
                edge_dim=edge_dims[rel],
                heads=1,
                beta=True
            )
            for rel in edge_dims
        }, aggr='cat')

        self.rel_proj = nn.Linear(hidden_dim * len(edge_dims), hidden_dim)

        # =====================================================
        # GNN LAYER 2
        # =====================================================
        self.conv2 = HeteroConv({
            rel: TransformerConv(
                (hidden_dim, hidden_dim),
                hidden_dim,
                edge_dim=edge_dims[rel],
                heads=1,
                beta=True
            )
            for rel in edge_dims
        }, aggr='mean')

        # =====================================================
        # PLAYER ATTENTION
        # =====================================================
        self.player_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        # =====================================================
        # HOME ADVANTAGE
        # =====================================================
        self.home_bias = nn.Parameter(torch.zeros(hidden_dim))

        # =====================================================
        # ⭐ TEAM STRENGTH HEAD (NEW)
        # =====================================================
        self.team_strength = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    # =====================================================
    # TEAM POOLING
    # =====================================================
    def team_pool(
        self,
        player_emb,
        team_ids,
        match_id,
        match_ids,
        home_team_id,
        away_team_id
    ):

        home_emb = []
        away_emb = []

        for m_id, h_team_id, a_team_id in zip(
            match_id, home_team_id, away_team_id
        ):

            match_mask = match_ids == m_id

            home_mask = (team_ids == h_team_id) & match_mask
            away_mask = (team_ids == a_team_id) & match_mask

            # HOME
            h_players = player_emb[home_mask]
            h_w = torch.softmax(
                self.player_attention(h_players) / 2.0, dim=0
            )
            home_emb.append((h_w * h_players).sum(dim=0))

            # AWAY
            a_players = player_emb[away_mask]
            a_w = torch.softmax(
                self.player_attention(a_players) / 2.0, dim=0
            )
            away_emb.append((a_w * a_players).sum(dim=0))

        return torch.stack(home_emb), torch.stack(away_emb)

    # =====================================================
    # FORWARD
    # =====================================================
    def forward(self, data, epoch):

        # -------------------------
        # Node input
        # -------------------------
        x_dict = {'player': data['player'].x}

        # -------------------------
        # GNN 1
        # -------------------------
        x_dict = self.conv1(
            x_dict,
            data.edge_index_dict,
            data.edge_attr_dict
        )

        x_dict = {
            k: F.relu(self.rel_proj(v))
            for k, v in x_dict.items()
        }

        # -------------------------
        # GNN 2
        # -------------------------
        x_dict = self.conv2(
            x_dict,
            data.edge_index_dict,
            data.edge_attr_dict
        )

        player_emb = F.relu(x_dict['player'])
        player_emb = F.dropout(player_emb, p=0.4, training=self.training)

        # -------------------------
        # Team pooling
        # -------------------------
        team_ids = data['player'].team_id
        home_team_id = data['player'].home_team_id
        away_team_id = data['player'].away_team_id
        match_id = data['player'].match_id
        match_ids = data['player'].match_ids

        home_emb, away_emb = self.team_pool(
            player_emb,
            team_ids,
            match_id,
            match_ids,
            home_team_id,
            away_team_id
        )

        # -------------------------
        # Home bias
        # -------------------------
        home_emb = home_emb + self.home_bias

        # -------------------------
        # ⭐ TEAM STRENGTH SCORES
        # -------------------------
        home_score = self.team_strength(home_emb).squeeze(-1)
        away_score = self.team_strength(away_emb).squeeze(-1)

        # ranking signal
        score_diff = home_score - away_score

        return score_diff