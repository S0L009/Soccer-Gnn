from mplsoccer import Sbopen

parser = Sbopen()

df_competition = parser.competition()


def get_Competition_data(competition_id, season_id):
    df_match = parser.match(competition_id, season_id)
    return df_match