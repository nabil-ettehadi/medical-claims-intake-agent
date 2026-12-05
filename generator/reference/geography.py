"""US geography + state-specific payer information.

City/ZIP/area-code combinations are real so addresses look plausible. Street
numbers, street names and phone numbers are synthetic (phone numbers use the
555-01xx range that is reserved for fictional use).
"""

# Medicare Administrative Contractor (MAC) per state: (MAC name, jurisdiction)
MAC_BY_STATE = {
    "OH": ("CGS Administrators", "J15"), "KY": ("CGS Administrators", "J15"),
    "TX": ("Novitas Solutions", "JH"), "NM": ("Novitas Solutions", "JH"),
    "CO": ("Novitas Solutions", "JH"),
    "PA": ("Novitas Solutions", "JL"), "MD": ("Novitas Solutions", "JL"),
    "AZ": ("Noridian Healthcare Solutions", "JF"), "OR": ("Noridian Healthcare Solutions", "JF"),
    "ID": ("Noridian Healthcare Solutions", "JF"),
    "CA": ("Noridian Healthcare Solutions", "JE"),
    "GA": ("Palmetto GBA", "JJ"), "AL": ("Palmetto GBA", "JJ"), "TN": ("Palmetto GBA", "JJ"),
    "NC": ("Palmetto GBA", "JM"), "VA": ("Palmetto GBA", "JM"),
    "FL": ("First Coast Service Options", "JN"),
    "IN": ("Wisconsin Physicians Service", "J8"), "MI": ("Wisconsin Physicians Service", "J8"),
    "MO": ("Wisconsin Physicians Service", "J5"), "NE": ("Wisconsin Physicians Service", "J5"),
    "MN": ("National Government Services", "J6"), "WI": ("National Government Services", "J6"),
}

# Part B claims office (city, state, ZIP) of each MAC, for the CMS-1500 carrier block
# (the PO box numbers on the claims are synthetic)
MAC_CLAIMS_OFFICE = {
    "CGS Administrators": ("NASHVILLE", "TN", "37202"),
    "Novitas Solutions": ("MECHANICSBURG", "PA", "17055"),
    "Noridian Healthcare Solutions": ("FARGO", "ND", "58108"),
    "Palmetto GBA": ("COLUMBIA", "SC", "29202"),
    "First Coast Service Options": ("JACKSONVILLE", "FL", "32231"),
    "Wisconsin Physicians Service": ("MADISON", "WI", "53708"),
    "National Government Services": ("INDIANAPOLIS", "IN", "46206"),
}

# TRICARE region by state
TRICARE_WEST = {"AZ", "CA", "CO", "ID", "NE", "NM", "OR", "MN", "MO", "TX"}

# city, state, [ZIP codes], area code, BCBS plan, Medicaid program, [Medicaid MCOs]
CITIES = [
    ("COLUMBUS", "OH", ["43215", "43201", "43085"], "614", "Anthem Blue Cross and Blue Shield",
     "Ohio Medicaid", ["CareSource", "Molina Healthcare of Ohio", "Buckeye Health Plan"]),
    ("AUSTIN", "TX", ["78701", "78704", "78745"], "512", "Blue Cross and Blue Shield of Texas",
     "Texas Medicaid", ["Superior HealthPlan", "Molina Healthcare of Texas", "Wellpoint Texas"]),
    ("PHOENIX", "AZ", ["85004", "85016", "85032"], "602", "Blue Cross Blue Shield of Arizona",
     "AHCCCS (Arizona Medicaid)", ["Mercy Care", "Banner University Family Care"]),
    ("ATLANTA", "GA", ["30303", "30309", "30318"], "404", "Anthem Blue Cross and Blue Shield",
     "Georgia Medicaid", ["Peach State Health Plan", "CareSource Georgia"]),
    ("DENVER", "CO", ["80202", "80205", "80220"], "303", "Anthem Blue Cross and Blue Shield",
     "Health First Colorado", ["Denver Health Medical Plan", "Rocky Mountain Health Plans"]),
    ("CHARLOTTE", "NC", ["28202", "28205", "28210"], "704", "Blue Cross and Blue Shield of North Carolina",
     "NC Medicaid", ["WellCare of North Carolina", "Healthy Blue", "Carolina Complete Health"]),
    ("RALEIGH", "NC", ["27601", "27609", "27615"], "919", "Blue Cross and Blue Shield of North Carolina",
     "NC Medicaid", ["AmeriHealth Caritas North Carolina", "Healthy Blue"]),
    ("TAMPA", "FL", ["33602", "33606", "33612"], "813", "Florida Blue",
     "Florida Medicaid", ["Sunshine Health", "Simply Healthcare Plans", "Molina Healthcare of Florida"]),
    ("NASHVILLE", "TN", ["37203", "37206", "37211"], "615", "BlueCross BlueShield of Tennessee",
     "TennCare", ["BlueCare Tennessee", "UnitedHealthcare Community Plan"]),
    ("INDIANAPOLIS", "IN", ["46204", "46220", "46227"], "317", "Anthem Blue Cross and Blue Shield",
     "Indiana Medicaid", ["MDwise", "CareSource Indiana"]),
    ("KANSAS CITY", "MO", ["64106", "64111", "64131"], "816", "Blue Cross and Blue Shield of Kansas City",
     "MO HealthNet", ["Home State Health", "Healthy Blue Missouri"]),
    ("SACRAMENTO", "CA", ["95814", "95816", "95823"], "916", "Blue Shield of California",
     "Medi-Cal", ["Health Net", "Molina Healthcare of California"]),
    ("PORTLAND", "OR", ["97204", "97214", "97229"], "503", "Regence BlueCross BlueShield of Oregon",
     "Oregon Health Plan", ["CareOregon", "Health Share of Oregon"]),
    ("PITTSBURGH", "PA", ["15222", "15213", "15237"], "412", "Highmark Blue Cross Blue Shield",
     "Pennsylvania Medical Assistance", ["UPMC for You", "Highmark Wholecare"]),
    ("MILWAUKEE", "WI", ["53202", "53215", "53222"], "414", "Anthem Blue Cross and Blue Shield",
     "Wisconsin BadgerCare Plus", ["MHS Health Wisconsin", "Molina Healthcare of Wisconsin"]),
    ("ALBUQUERQUE", "NM", ["87102", "87110", "87120"], "505", "Blue Cross and Blue Shield of New Mexico",
     "New Mexico Turquoise Care", ["Presbyterian Turquoise Care", "Molina Healthcare of New Mexico"]),
    ("RICHMOND", "VA", ["23219", "23225", "23233"], "804", "Anthem Blue Cross and Blue Shield",
     "Virginia Cardinal Care", ["Sentara Community Plan", "Aetna Better Health of Virginia"]),
    ("LOUISVILLE", "KY", ["40202", "40205", "40220"], "502", "Anthem Blue Cross and Blue Shield",
     "Kentucky Medicaid", ["Passport by Molina Healthcare", "WellCare of Kentucky"]),
    ("BIRMINGHAM", "AL", ["35203", "35209", "35216"], "205", "Blue Cross and Blue Shield of Alabama",
     "Alabama Medicaid", []),
    ("OMAHA", "NE", ["68102", "68114", "68134"], "402", "Blue Cross and Blue Shield of Nebraska",
     "Nebraska Heritage Health", ["Nebraska Total Care", "Molina Healthcare of Nebraska"]),
    ("BOISE", "ID", ["83702", "83706", "83709"], "208", "Blue Cross of Idaho",
     "Idaho Medicaid", []),
    ("MINNEAPOLIS", "MN", ["55401", "55407", "55419"], "612", "Blue Cross and Blue Shield of Minnesota",
     "Minnesota Medical Assistance", ["UCare", "HealthPartners"]),
    ("BALTIMORE", "MD", ["21201", "21218", "21224"], "410", "CareFirst BlueCross BlueShield",
     "Maryland HealthChoice", ["Priority Partners", "Maryland Physicians Care"]),
    ("DETROIT", "MI", ["48226", "48202", "48228"], "313", "Blue Cross Blue Shield of Michigan",
     "Michigan Medicaid", ["Meridian", "Molina Healthcare of Michigan"]),
]

STREET_NAMES = [
    "MAPLE", "OAK", "CEDAR", "PINE", "ELM", "WILLOW", "BIRCH", "HICKORY", "WALNUT", "CHESTNUT",
    "PARK", "LAKE", "HILL", "RIVER", "SPRING", "MEADOW", "HIGHLAND", "SUNSET", "RIDGE", "VALLEY",
    "WASHINGTON", "JEFFERSON", "LINCOLN", "FRANKLIN", "MADISON", "JACKSON", "MONROE", "ADAMS",
    "MAIN", "BROAD", "HIGH", "MARKET", "CHURCH", "MILL", "UNION", "CENTER", "COLLEGE", "GROVE",
    "FOREST", "ORCHARD", "PRAIRIE", "MEADOWBROOK", "FAIRVIEW", "WOODLAND", "LAUREL", "MAGNOLIA",
]
STREET_SUFFIXES = ["ST", "AVE", "RD", "DR", "LN", "CT", "BLVD", "WAY", "PL", "TRL"]
UNIT_PREFIXES = ["APT", "UNIT", "STE"]
