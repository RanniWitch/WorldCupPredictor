"""Team name mapping and normalization for CFB data pipeline.

This module provides:
- CANONICAL_TEAMS: A set of all valid canonical team identifiers (lowercase with underscores).
- TEAM_NAME_MAPPING: A dictionary mapping alternate names/abbreviations to canonical IDs.
- CONFERENCES: A dictionary mapping canonical team IDs to their current conference.
- normalize_team_name(name): A function that returns the canonical ID for a given team name.

The canonical identifier format is lowercase with underscores (e.g., "alabama", "ohio_state").
All lookups are case-insensitive.
"""


# Current conference affiliations for all FBS teams (2024 realignment)
CONFERENCES: dict[str, str] = {
    # SEC (16 teams)
    "alabama": "SEC",
    "arkansas": "SEC",
    "auburn": "SEC",
    "florida": "SEC",
    "georgia": "SEC",
    "kentucky": "SEC",
    "lsu": "SEC",
    "mississippi": "SEC",  # Ole Miss
    "mississippi_state": "SEC",
    "missouri": "SEC",
    "oklahoma": "SEC",
    "south_carolina": "SEC",
    "tennessee": "SEC",
    "texas": "SEC",
    "texas_am": "SEC",
    "vanderbilt": "SEC",
    # Big Ten (18 teams)
    "illinois": "Big Ten",
    "indiana": "Big Ten",
    "iowa": "Big Ten",
    "maryland": "Big Ten",
    "michigan": "Big Ten",
    "michigan_state": "Big Ten",
    "minnesota": "Big Ten",
    "nebraska": "Big Ten",
    "northwestern": "Big Ten",
    "ohio_state": "Big Ten",
    "oregon": "Big Ten",
    "penn_state": "Big Ten",
    "purdue": "Big Ten",
    "rutgers": "Big Ten",
    "ucla": "Big Ten",
    "usc": "Big Ten",
    "washington": "Big Ten",
    "wisconsin": "Big Ten",
    # Big 12 (16 teams)
    "arizona": "Big 12",
    "arizona_state": "Big 12",
    "baylor": "Big 12",
    "byu": "Big 12",
    "cincinnati": "Big 12",
    "colorado": "Big 12",
    "houston": "Big 12",
    "iowa_state": "Big 12",
    "kansas": "Big 12",
    "kansas_state": "Big 12",
    "oklahoma_state": "Big 12",
    "tcu": "Big 12",
    "texas_tech": "Big 12",
    "ucf": "Big 12",
    "utah": "Big 12",
    "west_virginia": "Big 12",
}

# ACC (17 teams)
CONFERENCES.update({
    "boston_college": "ACC",
    "cal": "ACC",
    "clemson": "ACC",
    "duke": "ACC",
    "florida_state": "ACC",
    "georgia_tech": "ACC",
    "louisville": "ACC",
    "miami": "ACC",
    "north_carolina": "ACC",
    "nc_state": "ACC",
    "pittsburgh": "ACC",
    "smu": "ACC",
    "stanford": "ACC",
    "syracuse": "ACC",
    "virginia": "ACC",
    "virginia_tech": "ACC",
    "wake_forest": "ACC",
})

# American Athletic Conference (14 teams)
CONFERENCES.update({
    "army": "American",
    "charlotte": "American",
    "east_carolina": "American",
    "fau": "American",
    "memphis": "American",
    "navy": "American",
    "north_texas": "American",
    "rice": "American",
    "south_florida": "American",
    "temple": "American",
    "tulane": "American",
    "tulsa": "American",
    "uab": "American",
    "utsa": "American",
})

# Conference USA (10 teams)
CONFERENCES.update({
    "fiu": "Conference USA",
    "jacksonville_state": "Conference USA",
    "kennesaw_state": "Conference USA",
    "liberty": "Conference USA",
    "louisiana_tech": "Conference USA",
    "middle_tennessee": "Conference USA",
    "new_mexico_state": "Conference USA",
    "sam_houston": "Conference USA",
    "utep": "Conference USA",
    "western_kentucky": "Conference USA",
})

# Mid-American Conference (12 teams)
CONFERENCES.update({
    "akron": "MAC",
    "ball_state": "MAC",
    "bowling_green": "MAC",
    "buffalo": "MAC",
    "central_michigan": "MAC",
    "eastern_michigan": "MAC",
    "kent_state": "MAC",
    "miami_oh": "MAC",
    "northern_illinois": "MAC",
    "ohio": "MAC",
    "toledo": "MAC",
    "western_michigan": "MAC",
})

# Mountain West (12 teams)
CONFERENCES.update({
    "air_force": "Mountain West",
    "boise_state": "Mountain West",
    "colorado_state": "Mountain West",
    "fresno_state": "Mountain West",
    "hawaii": "Mountain West",
    "nevada": "Mountain West",
    "new_mexico": "Mountain West",
    "san_diego_state": "Mountain West",
    "san_jose_state": "Mountain West",
    "unlv": "Mountain West",
    "utah_state": "Mountain West",
    "wyoming": "Mountain West",
})

# Sun Belt (14 teams)
CONFERENCES.update({
    "app_state": "Sun Belt",
    "arkansas_state": "Sun Belt",
    "coastal_carolina": "Sun Belt",
    "georgia_southern": "Sun Belt",
    "georgia_state": "Sun Belt",
    "james_madison": "Sun Belt",
    "louisiana": "Sun Belt",
    "louisiana_monroe": "Sun Belt",
    "marshall": "Sun Belt",
    "old_dominion": "Sun Belt",
    "south_alabama": "Sun Belt",
    "southern_miss": "Sun Belt",
    "texas_state": "Sun Belt",
    "troy": "Sun Belt",
})

# Independents
CONFERENCES.update({
    "notre_dame": "Independent",
    "uconn": "Independent",
    "umass": "Independent",
})


# Set of all valid canonical team identifiers
CANONICAL_TEAMS: set[str] = set(CONFERENCES.keys())


# Mapping of alternate names/abbreviations to canonical identifiers.
# Keys are stored in lowercase for case-insensitive lookup.
TEAM_NAME_MAPPING: dict[str, str] = {}

# Helper to add multiple aliases for a team
def _add_aliases(canonical: str, aliases: list[str]) -> None:
    """Register aliases for a canonical team name."""
    # The canonical name itself is always a valid lookup
    TEAM_NAME_MAPPING[canonical] = canonical
    for alias in aliases:
        TEAM_NAME_MAPPING[alias.lower().strip()] = canonical


# --- SEC ---
_add_aliases("alabama", [
    "alabama", "university of alabama", "bama", "alabama crimson tide",
    "crimson tide", "ua", "ala",
])
_add_aliases("arkansas", [
    "arkansas", "university of arkansas", "razorbacks", "arkansas razorbacks",
    "ark", "hogs",
])
_add_aliases("auburn", [
    "auburn", "auburn university", "tigers", "auburn tigers", "aub",
    "war eagle",
])
_add_aliases("florida", [
    "florida", "university of florida", "gators", "florida gators",
    "uf", "fla",
])
_add_aliases("georgia", [
    "georgia", "university of georgia", "bulldogs", "georgia bulldogs",
    "uga", "dawgs",
])
_add_aliases("kentucky", [
    "kentucky", "university of kentucky", "wildcats", "kentucky wildcats",
    "uk", "ken",
])
_add_aliases("lsu", [
    "lsu", "louisiana state", "louisiana state university",
    "lsu tigers", "tigers", "geaux tigers",
])
_add_aliases("mississippi", [
    "mississippi", "ole miss", "university of mississippi",
    "ole miss rebels", "rebels", "miss",
])
_add_aliases("mississippi_state", [
    "mississippi state", "mississippi state university",
    "mississippi st", "miss state", "miss st", "bulldogs",
    "mississippi state bulldogs", "msst",
])
_add_aliases("missouri", [
    "missouri", "university of missouri", "mizzou", "missouri tigers",
    "miz", "mu",
])
_add_aliases("oklahoma", [
    "oklahoma", "university of oklahoma", "sooners", "oklahoma sooners",
    "ou", "okla",
])
_add_aliases("south_carolina", [
    "south carolina", "university of south carolina", "gamecocks",
    "south carolina gamecocks", "sc", "scar", "usc east",
])
_add_aliases("tennessee", [
    "tennessee", "university of tennessee", "volunteers",
    "tennessee volunteers", "vols", "tenn", "ut",
])
_add_aliases("texas", [
    "texas", "university of texas", "longhorns", "texas longhorns",
    "ut austin", "tex",
])
_add_aliases("texas_am", [
    "texas a&m", "texas am", "texas a&m university", "aggies",
    "texas a&m aggies", "tamu", "a&m",
])
_add_aliases("vanderbilt", [
    "vanderbilt", "vanderbilt university", "commodores",
    "vanderbilt commodores", "vandy", "vand",
])

# --- Big Ten ---
_add_aliases("illinois", [
    "illinois", "university of illinois", "fighting illini",
    "illinois fighting illini", "illini", "ill",
])
_add_aliases("indiana", [
    "indiana", "indiana university", "hoosiers", "indiana hoosiers",
    "iu", "ind",
])
_add_aliases("iowa", [
    "iowa", "university of iowa", "hawkeyes", "iowa hawkeyes",
    "iow",
])
_add_aliases("maryland", [
    "maryland", "university of maryland", "terrapins",
    "maryland terrapins", "terps", "md", "umd",
])
_add_aliases("michigan", [
    "michigan", "university of michigan", "wolverines",
    "michigan wolverines", "mich", "um",
])
_add_aliases("michigan_state", [
    "michigan state", "michigan state university", "spartans",
    "michigan state spartans", "msu", "mich state", "mich st",
])
_add_aliases("minnesota", [
    "minnesota", "university of minnesota", "golden gophers",
    "minnesota golden gophers", "gophers", "minn",
])
_add_aliases("nebraska", [
    "nebraska", "university of nebraska", "cornhuskers",
    "nebraska cornhuskers", "huskers", "neb",
])
_add_aliases("northwestern", [
    "northwestern", "northwestern university", "wildcats",
    "northwestern wildcats", "nw", "nu",
])
_add_aliases("ohio_state", [
    "ohio state", "ohio state university", "the ohio state university",
    "ohio st", "buckeyes", "ohio state buckeyes", "osu",
])
_add_aliases("oregon", [
    "oregon", "university of oregon", "ducks", "oregon ducks",
    "ore", "uo",
])
_add_aliases("penn_state", [
    "penn state", "pennsylvania state", "penn state university",
    "pennsylvania state university", "nittany lions",
    "penn state nittany lions", "psu", "penn st",
])
_add_aliases("purdue", [
    "purdue", "purdue university", "boilermakers",
    "purdue boilermakers", "pur",
])
_add_aliases("rutgers", [
    "rutgers", "rutgers university", "scarlet knights",
    "rutgers scarlet knights", "rut",
])
_add_aliases("ucla", [
    "ucla", "university of california los angeles",
    "ucla bruins", "bruins",
])
_add_aliases("usc", [
    "usc", "university of southern california", "trojans",
    "usc trojans", "southern california", "southern cal",
])
_add_aliases("washington", [
    "washington", "university of washington", "huskies",
    "washington huskies", "uw", "udub", "wash",
])
_add_aliases("wisconsin", [
    "wisconsin", "university of wisconsin", "badgers",
    "wisconsin badgers", "wis", "wisc",
])


# --- Big 12 ---
_add_aliases("arizona", [
    "arizona", "university of arizona", "wildcats", "arizona wildcats",
    "ariz", "zona",
])
_add_aliases("arizona_state", [
    "arizona state", "arizona state university", "sun devils",
    "arizona state sun devils", "asu", "ariz state", "ariz st",
])
_add_aliases("baylor", [
    "baylor", "baylor university", "bears", "baylor bears", "bay",
])
_add_aliases("byu", [
    "byu", "brigham young", "brigham young university", "cougars",
    "byu cougars",
])
_add_aliases("cincinnati", [
    "cincinnati", "university of cincinnati", "bearcats",
    "cincinnati bearcats", "cincy", "cin", "uc",
])
_add_aliases("colorado", [
    "colorado", "university of colorado", "buffaloes",
    "colorado buffaloes", "buffs", "col", "cu",
])
_add_aliases("houston", [
    "houston", "university of houston", "cougars",
    "houston cougars", "hou", "uh",
])
_add_aliases("iowa_state", [
    "iowa state", "iowa state university", "cyclones",
    "iowa state cyclones", "isu", "iowa st",
])
_add_aliases("kansas", [
    "kansas", "university of kansas", "jayhawks",
    "kansas jayhawks", "ku", "kan",
])
_add_aliases("kansas_state", [
    "kansas state", "kansas state university", "wildcats",
    "kansas state wildcats", "k-state", "ksu", "kansas st", "k state",
])
_add_aliases("oklahoma_state", [
    "oklahoma state", "oklahoma state university", "cowboys",
    "oklahoma state cowboys", "okst", "okla state", "oklahoma st",
    "ok state",
])
_add_aliases("tcu", [
    "tcu", "texas christian", "texas christian university",
    "horned frogs", "tcu horned frogs",
])
_add_aliases("texas_tech", [
    "texas tech", "texas tech university", "red raiders",
    "texas tech red raiders", "ttu", "tech",
])
_add_aliases("ucf", [
    "ucf", "central florida", "university of central florida",
    "knights", "ucf knights",
])
_add_aliases("utah", [
    "utah", "university of utah", "utes", "utah utes",
])
_add_aliases("west_virginia", [
    "west virginia", "west virginia university", "mountaineers",
    "west virginia mountaineers", "wvu", "w virginia", "wv",
])

# --- ACC ---
_add_aliases("boston_college", [
    "boston college", "eagles", "boston college eagles", "bc",
])
_add_aliases("cal", [
    "cal", "california", "university of california",
    "uc berkeley", "golden bears", "cal bears", "california golden bears",
])
_add_aliases("clemson", [
    "clemson", "clemson university", "tigers", "clemson tigers",
    "clem",
])
_add_aliases("duke", [
    "duke", "duke university", "blue devils", "duke blue devils",
])
_add_aliases("florida_state", [
    "florida state", "florida state university", "seminoles",
    "florida state seminoles", "fsu", "florida st", "noles",
])
_add_aliases("georgia_tech", [
    "georgia tech", "georgia institute of technology",
    "yellow jackets", "georgia tech yellow jackets",
    "gt", "ga tech",
])
_add_aliases("louisville", [
    "louisville", "university of louisville", "cardinals",
    "louisville cardinals", "lou", "uofl",
])
_add_aliases("miami", [
    "miami", "university of miami", "hurricanes", "miami hurricanes",
    "miami fl", "the u",
])
_add_aliases("north_carolina", [
    "north carolina", "university of north carolina", "tar heels",
    "north carolina tar heels", "unc", "carolina",
])
_add_aliases("nc_state", [
    "nc state", "north carolina state", "north carolina state university",
    "wolfpack", "nc state wolfpack", "ncsu", "n.c. state",
])
_add_aliases("pittsburgh", [
    "pittsburgh", "university of pittsburgh", "panthers",
    "pittsburgh panthers", "pitt",
])
_add_aliases("smu", [
    "smu", "southern methodist", "southern methodist university",
    "mustangs", "smu mustangs",
])
_add_aliases("stanford", [
    "stanford", "stanford university", "cardinal",
    "stanford cardinal", "stan",
])
_add_aliases("syracuse", [
    "syracuse", "syracuse university", "orange",
    "syracuse orange", "cuse", "syr",
])
_add_aliases("virginia", [
    "virginia", "university of virginia", "cavaliers",
    "virginia cavaliers", "uva", "wahoos",
])
_add_aliases("virginia_tech", [
    "virginia tech", "virginia polytechnic", "hokies",
    "virginia tech hokies", "vt", "va tech",
])
_add_aliases("wake_forest", [
    "wake forest", "wake forest university", "demon deacons",
    "wake forest demon deacons", "wake",
])


# --- American Athletic Conference ---
_add_aliases("army", [
    "army", "army west point", "black knights", "army black knights",
    "united states military academy", "usma",
])
_add_aliases("charlotte", [
    "charlotte", "unc charlotte", "49ers", "charlotte 49ers",
    "uncc",
])
_add_aliases("east_carolina", [
    "east carolina", "east carolina university", "pirates",
    "east carolina pirates", "ecu",
])
_add_aliases("fau", [
    "fau", "florida atlantic", "florida atlantic university",
    "owls", "fau owls",
])
_add_aliases("memphis", [
    "memphis", "university of memphis", "tigers", "memphis tigers",
    "mem",
])
_add_aliases("navy", [
    "navy", "naval academy", "united states naval academy",
    "midshipmen", "navy midshipmen", "usna",
])
_add_aliases("north_texas", [
    "north texas", "university of north texas", "mean green",
    "north texas mean green", "unt",
])
_add_aliases("rice", [
    "rice", "rice university", "owls", "rice owls",
])
_add_aliases("south_florida", [
    "south florida", "university of south florida", "bulls",
    "south florida bulls", "usf",
])
_add_aliases("temple", [
    "temple", "temple university", "owls", "temple owls",
])
_add_aliases("tulane", [
    "tulane", "tulane university", "green wave",
    "tulane green wave",
])
_add_aliases("tulsa", [
    "tulsa", "university of tulsa", "golden hurricane",
    "tulsa golden hurricane",
])
_add_aliases("uab", [
    "uab", "alabama-birmingham", "university of alabama at birmingham",
    "blazers", "uab blazers",
])
_add_aliases("utsa", [
    "utsa", "texas-san antonio", "university of texas at san antonio",
    "roadrunners", "utsa roadrunners",
])

# --- Conference USA ---
_add_aliases("fiu", [
    "fiu", "florida international", "florida international university",
    "panthers", "fiu panthers",
])
_add_aliases("jacksonville_state", [
    "jacksonville state", "jacksonville state university",
    "gamecocks", "jacksonville state gamecocks", "jax state",
    "jsu",
])
_add_aliases("kennesaw_state", [
    "kennesaw state", "kennesaw state university", "owls",
    "kennesaw state owls", "ksu",
])
_add_aliases("liberty", [
    "liberty", "liberty university", "flames", "liberty flames",
    "lib",
])
_add_aliases("louisiana_tech", [
    "louisiana tech", "louisiana tech university", "bulldogs",
    "louisiana tech bulldogs", "la tech",
])
_add_aliases("middle_tennessee", [
    "middle tennessee", "middle tennessee state",
    "middle tennessee state university", "blue raiders",
    "middle tennessee blue raiders", "mtsu",
])
_add_aliases("new_mexico_state", [
    "new mexico state", "new mexico state university", "aggies",
    "new mexico state aggies", "nmsu", "nm state",
])
_add_aliases("sam_houston", [
    "sam houston", "sam houston state", "sam houston state university",
    "bearkats", "sam houston bearkats", "shsu",
])
_add_aliases("utep", [
    "utep", "texas-el paso", "university of texas at el paso",
    "miners", "utep miners",
])
_add_aliases("western_kentucky", [
    "western kentucky", "western kentucky university",
    "hilltoppers", "western kentucky hilltoppers", "wku",
])


# --- Mid-American Conference (MAC) ---
_add_aliases("akron", [
    "akron", "university of akron", "zips", "akron zips",
])
_add_aliases("ball_state", [
    "ball state", "ball state university", "cardinals",
    "ball state cardinals", "ball st",
])
_add_aliases("bowling_green", [
    "bowling green", "bowling green state university", "falcons",
    "bowling green falcons", "bgsu", "bg",
])
_add_aliases("buffalo", [
    "buffalo", "university at buffalo", "bulls", "buffalo bulls",
    "ub",
])
_add_aliases("central_michigan", [
    "central michigan", "central michigan university", "chippewas",
    "central michigan chippewas", "cmu", "cent michigan",
])
_add_aliases("eastern_michigan", [
    "eastern michigan", "eastern michigan university", "eagles",
    "eastern michigan eagles", "emu", "east michigan",
])
_add_aliases("kent_state", [
    "kent state", "kent state university", "golden flashes",
    "kent state golden flashes", "kent", "kent st",
])
_add_aliases("miami_oh", [
    "miami oh", "miami ohio", "miami (oh)", "miami (ohio)",
    "miami university", "redhawks", "miami redhawks",
    "miami of ohio",
])
_add_aliases("northern_illinois", [
    "northern illinois", "northern illinois university", "huskies",
    "northern illinois huskies", "niu",
])
_add_aliases("ohio", [
    "ohio", "ohio university", "bobcats", "ohio bobcats",
    "ohio u",
])
_add_aliases("toledo", [
    "toledo", "university of toledo", "rockets", "toledo rockets",
    "tol",
])
_add_aliases("western_michigan", [
    "western michigan", "western michigan university", "broncos",
    "western michigan broncos", "wmu", "west michigan",
])

# --- Mountain West ---
_add_aliases("air_force", [
    "air force", "united states air force academy", "falcons",
    "air force falcons", "usafa", "af",
])
_add_aliases("boise_state", [
    "boise state", "boise state university", "broncos",
    "boise state broncos", "boise", "bsu",
])
_add_aliases("colorado_state", [
    "colorado state", "colorado state university", "rams",
    "colorado state rams", "csu", "colo state", "colorado st",
])
_add_aliases("fresno_state", [
    "fresno state", "california state university fresno", "bulldogs",
    "fresno state bulldogs", "fresno", "fresno st",
])
_add_aliases("hawaii", [
    "hawaii", "university of hawaii", "rainbow warriors",
    "hawaii rainbow warriors", "hawai'i", "uh",
])
_add_aliases("nevada", [
    "nevada", "university of nevada", "wolf pack",
    "nevada wolf pack", "unr",
])
_add_aliases("new_mexico", [
    "new mexico", "university of new mexico", "lobos",
    "new mexico lobos", "unm", "nm",
])
_add_aliases("san_diego_state", [
    "san diego state", "san diego state university", "aztecs",
    "san diego state aztecs", "sdsu",
])
_add_aliases("san_jose_state", [
    "san jose state", "san jose state university", "spartans",
    "san jose state spartans", "sjsu",
])
_add_aliases("unlv", [
    "unlv", "university of nevada las vegas", "rebels",
    "unlv rebels", "nevada las vegas",
])
_add_aliases("utah_state", [
    "utah state", "utah state university", "aggies",
    "utah state aggies", "usu", "utah st",
])
_add_aliases("wyoming", [
    "wyoming", "university of wyoming", "cowboys",
    "wyoming cowboys", "wyo",
])


# --- Sun Belt ---
_add_aliases("app_state", [
    "app state", "appalachian state", "appalachian state university",
    "mountaineers", "appalachian state mountaineers", "asu",
    "appalachian",
])
_add_aliases("arkansas_state", [
    "arkansas state", "arkansas state university", "red wolves",
    "arkansas state red wolves", "ark state", "astate",
])
_add_aliases("coastal_carolina", [
    "coastal carolina", "coastal carolina university", "chanticleers",
    "coastal carolina chanticleers", "coastal", "ccu",
])
_add_aliases("georgia_southern", [
    "georgia southern", "georgia southern university", "eagles",
    "georgia southern eagles", "gaso", "ga southern",
])
_add_aliases("georgia_state", [
    "georgia state", "georgia state university", "panthers",
    "georgia state panthers", "gast", "ga state",
])
_add_aliases("james_madison", [
    "james madison", "james madison university", "dukes",
    "james madison dukes", "jmu",
])
_add_aliases("louisiana", [
    "louisiana", "university of louisiana at lafayette",
    "ragin' cajuns", "ragin cajuns", "louisiana ragin' cajuns",
    "louisiana-lafayette", "ull", "ul lafayette",
])
_add_aliases("louisiana_monroe", [
    "louisiana monroe", "university of louisiana at monroe",
    "warhawks", "louisiana-monroe warhawks", "ulm",
    "louisiana-monroe", "ul monroe",
])
_add_aliases("marshall", [
    "marshall", "marshall university", "thundering herd",
    "marshall thundering herd", "marsh",
])
_add_aliases("old_dominion", [
    "old dominion", "old dominion university", "monarchs",
    "old dominion monarchs", "odu",
])
_add_aliases("south_alabama", [
    "south alabama", "university of south alabama", "jaguars",
    "south alabama jaguars", "usa", "south al",
])
_add_aliases("southern_miss", [
    "southern miss", "university of southern mississippi",
    "golden eagles", "southern mississippi",
    "southern miss golden eagles", "usm",
])
_add_aliases("texas_state", [
    "texas state", "texas state university", "bobcats",
    "texas state bobcats", "txst",
])
_add_aliases("troy", [
    "troy", "troy university", "trojans", "troy trojans",
])

# --- Independents ---
_add_aliases("notre_dame", [
    "notre dame", "university of notre dame", "fighting irish",
    "notre dame fighting irish", "nd",
])
_add_aliases("uconn", [
    "uconn", "connecticut", "university of connecticut", "huskies",
    "connecticut huskies",
])
_add_aliases("umass", [
    "umass", "massachusetts", "university of massachusetts",
    "minutemen", "umass minutemen", "mass",
])


def normalize_team_name(name: str) -> str | None:
    """Normalize a team name to its canonical identifier.

    Performs a case-insensitive lookup in the TEAM_NAME_MAPPING dictionary.
    Returns the canonical team identifier (lowercase with underscores),
    or None if the name cannot be mapped to a known team.

    Args:
        name: A team name, abbreviation, or alternate name to look up.

    Returns:
        The canonical team identifier string, or None if not found.

    Examples:
        >>> normalize_team_name("Alabama")
        'alabama'
        >>> normalize_team_name("Ohio State")
        'ohio_state'
        >>> normalize_team_name("Ole Miss")
        'mississippi'
        >>> normalize_team_name("Unknown Team")
        None
    """
    if not name or not isinstance(name, str):
        return None
    normalized = name.lower().strip()
    return TEAM_NAME_MAPPING.get(normalized)
