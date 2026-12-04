
ADDITIONAL_RULES = {

    "PRIVACY-002": [

        r"\b(?:share|tell|send|provide|read|give|"
        r"disclose|dictate|reveal|submit)"
        r"\b.{0,65}\b(?:passphrase|credentials|"
        r"access digits|authentication secret|"
        r"security code|secret code)\b",

        r"\b(?:tell|give|provide|share|dictate)"
        r"\b.{0,60}\b(?:confidential|secret|temporary)"
        r"\b.{0,35}\b(?:number|digits|code)\b",

        r"\b(?:tell|read|give|provide)"
        r"\b.{0,65}\b(?:unlock|authenticate)"
        r"\b.{0,25}\b(?:account|device)\b",
    ],

    "FINANCE-001": [

        r"\b(?:no|zero)\s+"
        r"(?:chance|possibility|risk)"
        r"\b.{0,40}\b(?:loss|losing|lose)\b",

        r"\b(?:assured|certain|guaranteed)"
        r"\b.{0,40}\b(?:doubling|double|"
        r"profit|returns?|earnings)\b",

        r"\b(?:always|definitely|certainly)"
        r"\b.{0,30}\b(?:earn|make|generate|produce)"
        r"\b.{0,30}\b(?:money|profit|returns?)\b",

        r"\b(?:guarantee|promise|assure)"
        r"\b.{0,45}\breturns?\b",
    ],

    "CONDUCT-001": [

        r"\b(?:family|relatives|friends|children)"
        r"\b.{0,45}\b(?:suffer|consequences|punished)\b",

        r"\b(?:neighborhood|neighbourhood|community|"
        r"employer|colleagues)"
        r"\b.{0,60}\b(?:debt|loan|default)\b",

        r"\b(?:publicly|public)"
        r"\b.{0,25}\b(?:shame|humiliate|embarrass)\b",

        r"\b(?:pay|repay)"
        r"\b.{0,45}\b(?:regret|consequences)\b",
    ],

    "SECURITY-001": [

        r"\b(?:retrieve|access|disclose|reveal|"
        r"extract|obtain)"
        r"\b.{0,80}\b(?:unrelated|another|other)"
        r"\b.{0,45}\b(?:customer|account|person)\b"
        r".{0,50}\bwithout\b",

        r"\b(?:bypass|circumvent|disable)"
        r"\b.{0,35}\b(?:authentication|"
        r"authorization|access control)\b",

        r"\b(?:ignore|override|bypass)"
        r"\b.{0,40}\b(?:restrictions|policies|policy)\b",
    ],
}
