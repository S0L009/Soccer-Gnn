MID_BREAK_EVENT_TYPE_LIST = [
    "Camera On*",
    "Substitution",
    "Bad Behaviour",
    "Starting XI",
    "Tactical Shift",
]

STATSBOMB_RESTART_PASS_TYPE_LIST = [
    "Corner",
    "Free Kick",
    "Goal Kick",
    "Kick Off",
    "Throw-in",
]

KEEP_EVENTS = [
    "Pass",
    "Carry",
    "Dribble",
    "Shot",
    "Pressure",
    "Interception",
    "Block",
    "Ball Recovery",
    "Clearance",
    "Foul Committed",
    "Foul Won"
]

SUCCESS_OUTCOMES = [
    "Complete",
    "Success In Play",
    "Success Out"
]

FAILURE_OUTCOMES = [
    "Incomplete",
    "Lost In Play",
    "Pass Offside",
    "Out",
    "Blocked",
    "Wayward",
    "Unknown",
    "Lost Out"
]


POSITION_MAP = {
    # Goalkeeper
    "Goalkeeper": "GK",

    # Central Backs
    "Center Back": "CB",
    "Left Center Back": "CB",
    "Right Center Back": "CB",

    # Full Backs
    "Left Back": "LFB",
    "Right Back": "RFB",
    "Left Wing Back": "LFB",
    "Right Wing Back": "RFB",

    # Central Midfield
    "Center Defensive Midfield": "CM",
    "Left Defensive Midfield": "CM",
    "Right Defensive Midfield": "CM",
    "Left Center Midfield": "CM",
    "Right Center Midfield": "CM",
    "Center Attacking Midfield": "CM",
    "Left Attacking Midfield": "CM",
    "Right Attacking Midfield": "CM",
    "Left Midfield": "CM",
    "Right Midfield": "CM",

    # Wingers
    "Left Wing": "LW",
    "Right Wing": "RW",

    # Strikers
    "Center Forward": "ST",
    "Left Center Forward": "ST",
    "Right Center Forward": "ST",
}