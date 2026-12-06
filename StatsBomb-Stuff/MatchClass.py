from Utils import parser


class Match:
    def __init__(self, match_id):
        self.match_id = match_id
        self.get_match_data()

    def get_match_data(self):
        df_event, df_related, df_freeze, df_tactics = parser.event(match_id=self.match_id)
        self.df_event = df_event
    

    def prepare_Data_for_Player_Time_Calculation(self):
        df_event = self.df_event[["player_id", "player_name", "team_id", "team_name", "timestamp", "minute", "second", "duration"]].dropna()
        return df_event