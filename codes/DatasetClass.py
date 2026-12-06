from torch_geometric.data import Dataset, HeteroData, DataLoader
import torch
import pandas as pd
from tqdm import tqdm
import os
from sklearn.model_selection import train_test_split
import pandas as pd


DATASET_PATH = "../StatsBomb-Stuff/data-for-code-c_id-2-s_id-27/"
result_labels = {
            "Home Win" : 1.0,
            "Draw" : 0.5,
            "Away Win" : 0.0,
        }


class MatchDataset(Dataset):

    def __init__(self, df_match: pd.DataFrame, season_id, competition_id):
        self.season_id = season_id            
        self.competition_id = competition_id

        self.result_labels = result_labels


        self.df_match = df_match.reset_index(drop=True)

        self.player_match_primary_role = pd.read_csv(       # Id - (match_id, player_id, role, team_id)  -- [used to select which (player,role) need to be selected for a match_id from player_features ]
            os.path.join(                                   # Data cols - ()
                DATASET_PATH, 
                f"player_match_primary_role.csv"
            ),
            index_col=0
        )

        # Node features
        self.player_features = pd.read_csv(                 # Id - (player_id, role),
            os.path.join(                                   # Data cols - (passes, pass_accuracy, forward_pass_ratio, long_pass_ratio, progressive_pass_ratio, shots, xg_per_shot, shots_on_target_ratio, dribbles, dribble_success_rate, carries, final_third_carries_ratio, def_actions, pressures, interceptions, avg_x, avg_y, final_third_ratio, minutes_played, passes_per90, shots_per90, dribbles_per90, carries_per90, pressures_per90, interceptions_per90, def_actions_per90)
                DATASET_PATH, 
                f"player_features_comp_id_{self.competition_id}_ssn_id_{self.season_id}_ver_2_scaled.csv"
            ),
            index_col=0
        )



        # Edge features

        # === Synergy ===
        self.pass_edges = pd.read_csv(                             # Id - (player_id_x, player_id_y/pass_recipient_id)
            f"{DATASET_PATH}/pass_edges_scaled.csv",               # Data cols - (passes_between, assists_between, progressive_passes, completed_passes, avg_pass_length, progressive_pass_ratio_between, pass_accuracy_between, avg_x_1, avg_y_1, player_id_y, avg_x_2, avg_y_2, spatial_distance)
            index_col=0
        )

        self.pressure_support_edges = pd.read_csv(
            f"{DATASET_PATH}/pressure_support_edges.csv",          # Id - (player_id, support_player)
            index_col=0                                            # Data cols - (pressure_support_count)
        )

        self.minutes_together_edges = pd.read_csv(
            f"{DATASET_PATH}/minutes_together_edges.csv",   # Id - (player_id, player_id_2)
            index_col=0                                            # Data cols - (total_minutes_together, matches_together)
        )


        # === Suppression ===
        self.duel_edges = pd.read_csv(                             # Id - (defender_id, attacker_id)
            f"{DATASET_PATH}/duel_edges.csv",               # Data cols - (duel_count)
            index_col=0
        )

        self.pressure_impact_edges = pd.read_csv(                  # Id - (passer_id, defender_id)
            f"{DATASET_PATH}/pressure_impact_edges.csv",    # Data cols - (pressured_pass_count, completed_under_pressure, pressure_pass_accuracy)
            index_col=0
        )

        self.spatial_interaction_df = pd.read_csv(                       # Id - (match_id, player_id, opponent_id)
            f"{DATASET_PATH}/spatial_interaction_df.csv",                # Data cols - (zone_distance, interaction_strength)
            index_col=0
        )
        # spatial_interaction_df was scaled too, but didnt rename the file


        # self.xg_vs_team = pd.read_csv(
        #     f"{DATASET_PATH}/xg_vs_team.csv",
        #     index_col=0
        # )

    def __len__(self):
        return len(self.df_match)

    def _build_nodes(self, match_id):

        players = self.player_match_primary_role[
            self.player_match_primary_role["match_id"] == match_id
        ]

        # merge node features
        nodes = players.merge(
            self.player_features,
            on=["player_id", "role"],
            how="left"
        )

        nodes = nodes.dropna()

        # mapping player → node index
        node_map = {
            pid: i for i, pid in enumerate(nodes["player_id"].values)
        }

        x = torch.tensor(
            nodes.drop(
                columns=["match_id", "team_id", "player_id", "role"]
            ).values,
            dtype=torch.float
        )

        team_ids = torch.tensor(nodes["team_id"].values)
        match_ids = torch.tensor(nodes["match_id"].values)

        return nodes, node_map, x, team_ids, match_ids

    def _collect_edges(
        self,
        df,
        src_col,
        dst_col,
        node_map,
        feature_cols=None,
        bidirectional=False
    ):

        edges = []
        attrs = []

        for _, r in df.iterrows():

            s = r[src_col]
            t = r[dst_col]

            if s in node_map and t in node_map:

                edges.append([node_map[s], node_map[t]])

                if feature_cols is not None:
                    attrs.append(r[feature_cols].values.tolist())
                else:
                    attrs.append([1.0])  # fallback weight
                    print(f"❌ Fallback weight getting added")

                if bidirectional:
                    edges.append([node_map[t], node_map[s]])
                    attrs.append(attrs[-1])

        return edges, attrs

    def __getitem__(self, idx):

        match = self.df_match.iloc[idx]

        match_id = match["match_id"]
        home_team_id = match["home_team_id"]
        away_team_id = match["away_team_id"]

        # print(f"Match id: {match_id}, Home team id: {home_team_id}, Away team id: {away_team_id}")

        label = match['result']

        # ==========================
        # Nodes
        # ==========================
        nodes, node_map, x, team_ids, match_ids = self._build_nodes(match_id)
        players_in_match = set(nodes["player_id"])

        data = HeteroData()

        # ---------- PLAYER NODES ----------
        data["player"].x = x
        data["player"].team_id = team_ids
        data["player"].match_ids = match_ids
        data["player"].match_id = torch.tensor([match_id])

        # Team_id Data
        data["player"].home_team_id = home_team_id
        data["player"].away_team_id = away_team_id

        # ======================================================
        # Helper to attach edges safely
        # ======================================================
        def add_edges(edge_name, edges, attrs):

            if len(edges) == 0:
                return

            data["player", edge_name, "player"].edge_index = (
                torch.tensor(edges).t().contiguous()
            )

            data["player", edge_name, "player"].edge_attr = (
                torch.tensor(attrs, dtype=torch.float)
            )

        # ======================================================
        # SYNERGY EDGES (UNDIRECTED)
        # ======================================================

        pass_edges = self.pass_edges[
            (self.pass_edges["player_id_x"].isin(players_in_match)) &
            (self.pass_edges["player_id_y"].isin(players_in_match))
        ]

        e, a = self._collect_edges(
            pass_edges,
            "player_id_x",
            "player_id_y",
            node_map,
            feature_cols=[
                "passes_between",
                "progressive_passes",
                # "completed_passes",    ###
                "progressive_pass_ratio_between",
                "pass_accuracy_between",
                "spatial_distance"
            ],
            bidirectional=True
        )
        add_edges("pass", e, a)

        # ----------------------------------

        pressure_support = self.pressure_support_edges[
            (self.pressure_support_edges["player_id"].isin(players_in_match)) &
            (self.pressure_support_edges["support_player"].isin(players_in_match))
        ]

        e, a = self._collect_edges(
            pressure_support,
            "player_id",
            "support_player",
            node_map,
            feature_cols=["pressure_support_count"],
            bidirectional=True
        )
        add_edges("support", e, a)

        # ----------------------------------

        minutes_edges = self.minutes_together_edges[
            (self.minutes_together_edges["player_id"].isin(players_in_match)) &
            (self.minutes_together_edges["player_id_2"].isin(players_in_match))
        ]

        e, a = self._collect_edges(
            minutes_edges,
            "player_id",
            "player_id_2",
            node_map,
            feature_cols=[
                # "total_minutes_together",    ###
                "matches_together"       
            ],
            bidirectional=True
        )
        add_edges("minutes", e, a)

        # ======================================================
        # CROSS TEAM EDGES (DIRECTED)
        # ======================================================

        duel_edges = self.duel_edges[
            (self.duel_edges["defender_id"].isin(players_in_match)) &
            (self.duel_edges["attacker_id"].isin(players_in_match))
        ]

        e, a = self._collect_edges(
            duel_edges,
            "defender_id",
            "attacker_id",
            node_map,
            feature_cols=["duel_count"],
            bidirectional=False
        )
        add_edges("duel", e, a)

        # ----------------------------------

        pressure_impact = self.pressure_impact_edges[
            (self.pressure_impact_edges["passer_id"].isin(players_in_match)) &
            (self.pressure_impact_edges["defender_id"].isin(players_in_match))
        ]

        e, a = self._collect_edges(
            pressure_impact,
            "passer_id",
            "defender_id",
            node_map,
            feature_cols=[
                "pressured_pass_count",
                "pressure_pass_accuracy"
            ],
            bidirectional=False
        )
        add_edges("pressure", e, a)

        # ----------------------------------

        spatial_interactions = self.spatial_interaction_df[
            self.spatial_interaction_df["match_id"] == match_id
        ]

        e, a = self._collect_edges(
            spatial_interactions,
            "player_id",
            "opponent_id",
            node_map,
            feature_cols=[
                # "zone_distance",     ###
                "interaction_strength"
            ],
            bidirectional=False
        )
        add_edges("spatial_interaction", e, a)

        # ======================================================
        # LABEL
        # ======================================================
        data["match"].y = torch.tensor([label], dtype=torch.float32)

        return data


def create_match_datasets(
    season_id=27,
    competition_id=2,
    val_size=0.25,
    random_state=42,
    stratify=True,
):
 
    df_match = pd.read_csv(
        f"{DATASET_PATH}/matches_of_ssn_id_{season_id}_comp_id_{competition_id}.csv",
        index_col=0
    )[[
        "match_id",
        "home_team_id",
        "away_team_id",
        "result"
    ]]

    print(df_match.shape)

    df_match = df_match[
        df_match['result'] != "Draw"
    ]

    df_match['result'] = df_match['result'].map(result_labels)

    print(df_match.shape)

    train_df, val_df = train_test_split(
        df_match,
        test_size=val_size,
        random_state=random_state,
        stratify=df_match["result"] if stratify else None
    )

    # class_counts = train_df["result"].value_counts().sort_index()
    # num_samples = len(train_df)
    # num_classes = len(class_counts)

    # class_weights = num_samples / (num_classes * class_counts)
    # class_weights = torch.tensor(
    #     class_weights.values,
    #     dtype=torch.float32
    # )

    print(f"Train_df shape: {train_df.shape}")
    print(f"Val_df shape: {val_df.shape}")

    train_dataset = MatchDataset(train_df, season_id=season_id, competition_id=competition_id)
    val_dataset = MatchDataset(val_df, season_id=season_id, competition_id=competition_id)

    return train_dataset, val_dataset  #, class_weights


if __name__ == "__main__":

    dataset = MatchDataset()

    print("Dataset length:", len(dataset))

    data = dataset[0]

    print("\n=== SAMPLE GRAPH ===")
    print(data)

    # ✅ access via node type
    print("\nNode feature shape:", data['player'].x.shape)
    print("Team id shape:", data['player'].team_id.shape)
    print("Match ID:", data['player'].match_id)

    print("Label:", data['match'].y)


    print("\n=== SANITY CHECKS ===")

    # ---- node checks ----
    assert data['player'].x.ndim == 2, "Node features must be 2D"

    # ---- edge checks for ALL relations ----
    for edge_type in data.edge_types:
        edge_index = data[edge_type].edge_index
        edge_attr = data[edge_type].edge_attr

        assert edge_index.shape[0] == 2, \
            f"{edge_type} edge_index must be [2, E]"

        assert edge_index.shape[1] == edge_attr.shape[0], \
            f"{edge_type} edge count mismatch"

        assert edge_attr.ndim == 2, \
            f"{edge_type} edge_attr must be 2D"

    # ---- label check ----
    assert data['match'].y.shape[0] == 1, "Label must be single value"

    print("✅ Basic checks passed")


    for i in range(5):
        d = dataset[i]

        total_edges = sum(
            d[etype].edge_index.shape[1]
            for etype in d.edge_types
        )

        print(
            f"Match {i + 1}: "
            f"nodes={d['player'].x.shape[0]}, "
            f"edges={total_edges}, "
            f"label={d['match'].y.item()}"
        )

    print("\n✅ Dataset iteration works")