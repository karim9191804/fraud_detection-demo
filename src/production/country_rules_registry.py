"""
Country Rules Registry — règles réglementaires AML par pays.
Chaque entrée définit les seuils de déclaration obligatoire,
les patterns prioritaires et les labels pour l'UI.

Sources :
  TN  — Loi 2015-26 BCT / CTAF, art.34 (seuils TND)
  FR  — Directive UE 2015/849, TRACFIN/ACPR (seuils EUR)
  US  — Bank Secrecy Act, FinCEN CTR/SAR (seuils USD)
  EU  — AML Directive 6AMLD (seuils EUR, appliqué aux pays UE sans entrée propre)
  MA  — Loi 43-05 Maroc, UTRF (seuils MAD)
  DZ  — Loi 05-01 Algérie, CTRF (seuils DZD)
  SA  — SAMA AML guidelines (seuils SAR)
  DEFAULT — règles conservatives pour pays sans entrée dédiée
"""

from dataclasses import dataclass, field

@dataclass
class ThresholdTier:
    amount: float
    label: str          # ex: "STR" (Suspicious Transaction Report)
    article: str        # référence légale
    mandatory: bool     # True = déclaration obligatoire automatique


@dataclass
class CountryRules:
    country_code: str
    country_name: str
    currency: str
    regulator: str
    report_types: list[str]            # ex: ["STR", "CTR", "CMIR"]
    thresholds: list[ThresholdTier]    # du plus bas au plus haut
    high_risk_countries: list[str]     # partenaires à risque élevé
    require_beneficial_owner: float    # seuil % participation déclenchant KYB
    max_cash_threshold: float          # plafond espèces sans justification
    notes: str = ""


COUNTRY_RULES: dict[str, CountryRules] = {

    "TN": CountryRules(
        country_code="TN",
        country_name="Tunisie",
        currency="TND",
        regulator="BCT / CTAF",
        report_types=["DOS", "STR"],
        thresholds=[
            ThresholdTier(8_000,  "DOS",  "art.34 Loi 2015-26", True),
            ThresholdTier(30_000, "DOS+", "art.34 Loi 2015-26", True),
            ThresholdTier(50_000, "STR",  "art.35 Loi 2015-26", True),
        ],
        high_risk_countries=["IR", "KP", "SY", "YE", "LY"],
        require_beneficial_owner=25.0,
        max_cash_threshold=3_000,
        notes="Déclarations transmises à la CTAF. Délai 24h pour STR.",
    ),

    "FR": CountryRules(
        country_code="FR",
        country_name="France",
        currency="EUR",
        regulator="ACPR / TRACFIN",
        report_types=["DOS"],
        thresholds=[
            ThresholdTier(10_000, "DOS", "art.L561-15 CMF",      True),
            ThresholdTier(30_000, "DOS", "art.L561-15 CMF",      True),
            ThresholdTier(100_000, "DOS_RENFORCEE", "art.L561-15 CMF", True),
        ],
        high_risk_countries=["IR", "KP", "AF", "MM", "SS"],
        require_beneficial_owner=25.0,
        max_cash_threshold=1_000,
        notes="Directive UE 2015/849 (4AMLD) + 5AMLD. Transferts UE >= 1 000 EUR requièrent KYC.",
    ),

    "US": CountryRules(
        country_code="US",
        country_name="United States",
        currency="USD",
        regulator="FinCEN / OCC",
        report_types=["CTR", "SAR"],
        thresholds=[
            ThresholdTier(3_000,  "SAR_ELIGIBLE", "31 CFR 1020.320",    False),
            ThresholdTier(5_000,  "SAR_MANDATORY", "31 CFR 1020.320",   True),
            ThresholdTier(10_000, "CTR",           "31 CFR 1010.311",   True),
        ],
        high_risk_countries=["IR", "KP", "CU", "SY", "SD"],
        require_beneficial_owner=25.0,
        max_cash_threshold=10_000,
        notes="BSA/AML. Structuring (smurfing) < $10k intentionnel est une infraction fédérale.",
    ),

    "GB": CountryRules(
        country_code="GB",
        country_name="United Kingdom",
        currency="GBP",
        regulator="FCA / NCA",
        report_types=["SAR"],
        thresholds=[
            ThresholdTier(10_000, "SAR", "Proceeds of Crime Act 2002", True),
            ThresholdTier(25_000, "SAR_ENHANCED", "POCA 2002 s.338",    True),
        ],
        high_risk_countries=["IR", "KP", "AF", "RU"],
        require_beneficial_owner=25.0,
        max_cash_threshold=10_000,
        notes="Post-Brexit: JMLSG guidance. SARs transmis au NCA (UKFIU).",
    ),

    "MA": CountryRules(
        country_code="MA",
        country_name="Maroc",
        currency="MAD",
        regulator="BAM / UTRF",
        report_types=["DOS", "STR"],
        thresholds=[
            ThresholdTier(100_000, "DOS", "Loi 43-05 art.4",  True),
            ThresholdTier(500_000, "STR", "Loi 43-05 art.14", True),
        ],
        high_risk_countries=["IR", "KP", "AF", "LY"],
        require_beneficial_owner=25.0,
        max_cash_threshold=20_000,
        notes="Loi 43-05 relative à la lutte contre le blanchiment de capitaux.",
    ),

    "DZ": CountryRules(
        country_code="DZ",
        country_name="Algérie",
        currency="DZD",
        regulator="BA / CTRF",
        report_types=["DOS", "STR"],
        thresholds=[
            ThresholdTier(500_000,   "DOS", "Loi 05-01 art.20",  True),
            ThresholdTier(2_000_000, "STR", "Loi 05-01 art.24",  True),
        ],
        high_risk_countries=["IR", "KP", "SY", "LY"],
        require_beneficial_owner=20.0,
        max_cash_threshold=100_000,
        notes="Loi 05-01 relative à la prévention et à la lutte contre le blanchiment.",
    ),

    "SA": CountryRules(
        country_code="SA",
        country_name="Arabie Saoudite",
        currency="SAR",
        regulator="SAMA / GASTAT",
        report_types=["STR", "CTR"],
        thresholds=[
            ThresholdTier(30_000,  "CTR", "AML Law art.3",   True),
            ThresholdTier(100_000, "STR", "AML Law art.5",   True),
        ],
        high_risk_countries=["IR", "KP", "YE", "SY"],
        require_beneficial_owner=25.0,
        max_cash_threshold=60_000,
        notes="SAMA AML/CFT Guidelines 2020. Paiements cross-border > 30k SAR sous surveillance.",
    ),

    "EU": CountryRules(
        country_code="EU",
        country_name="Union Européenne (générique)",
        currency="EUR",
        regulator="EBA / Autorité nationale",
        report_types=["STR"],
        thresholds=[
            ThresholdTier(10_000, "STR", "6AMLD / Directive 2018/843", True),
            ThresholdTier(50_000, "STR_ENHANCED", "6AMLD art.3",       True),
        ],
        high_risk_countries=["IR", "KP", "AF", "MM", "SS"],
        require_beneficial_owner=25.0,
        max_cash_threshold=10_000,
        notes="Applicable aux pays UE sans règles dédiées (IT, ES, DE, BE, NL, etc.).",
    ),

    "DEFAULT": CountryRules(
        country_code="DEFAULT",
        country_name="Pays non configuré",
        currency="USD",
        regulator="FATF Guidelines",
        report_types=["STR"],
        thresholds=[
            ThresholdTier(10_000, "STR", "FATF Recommendation 16", True),
            ThresholdTier(50_000, "STR_HIGH", "FATF Recommendation 16", True),
        ],
        high_risk_countries=["IR", "KP", "AF", "MM", "SS", "SY"],
        require_beneficial_owner=25.0,
        max_cash_threshold=10_000,
        notes="Règles FATF conservatives. Configurer l'entrée pays pour règles précises.",
    ),
}

# Codes pays membres UE → utiliser règles EU si pas d'entrée dédiée
EU_COUNTRY_CODES = {
    "AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "ES", "FI",
    "GR", "HR", "HU", "IE", "IT", "LT", "LU", "LV", "MT", "NL",
    "PL", "PT", "RO", "SE", "SI", "SK",
}


def get_rules(country_code: str) -> CountryRules:
    """Retourne les règles pour un pays, avec fallback EU puis DEFAULT."""
    code = str(country_code or "").upper().strip()
    if code in COUNTRY_RULES:
        return COUNTRY_RULES[code]
    if code in EU_COUNTRY_CODES:
        return COUNTRY_RULES["EU"]
    return COUNTRY_RULES["DEFAULT"]


def get_bct_note(amount: float, country_code: str = "TN", currency: str = "TND") -> str:
    """
    Génère la note réglementaire BCT/locale pour le LLM explainer.
    Remplace la logique codée en dur dans llm_explainer.py.
    """
    rules = get_rules(country_code)
    applicable = [t for t in rules.thresholds if amount >= t.amount]

    if not applicable:
        highest = rules.thresholds[0] if rules.thresholds else None
        limit = f"{highest.amount:,.0f}" if highest else "N/A"
        return (
            f"Pas d'obligation déclarative {rules.regulator} "
            f"(montant {amount:,.0f} {currency} < seuil {limit} {currency})."
        )

    top = applicable[-1]
    return (
        f"OBLIGATION {rules.regulator} : Montant >= {top.amount:,.0f} {currency} "
        f"→ {top.label} obligatoire ({top.article})."
    )


def is_high_risk_partner(country_code: str, partner_country: str) -> bool:
    """Vérifie si le pays partenaire est dans la liste de risque élevé."""
    rules = get_rules(country_code)
    return str(partner_country or "").upper() in rules.high_risk_countries
