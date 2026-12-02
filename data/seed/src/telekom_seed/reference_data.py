"""Hardcoded reference lists for the synthetic billing data.

Every name, company and domain here is invented. Names are Latin script. Weights are relative.
"""

# Macedonian surnames are gendered; generate.py derives the feminine form
# (-ski -> -ska, -ov/-ev -> -ova/-eva), so list only the masculine one.
MK_MALE_FIRST_NAMES = (
    "Aleksandar", "Stefan", "Marko", "Nikola", "Dimitar", "Goran", "Igor", "Vladimir",
    "Bojan", "Zoran", "Darko", "Kristijan", "Petar", "Martin", "Dejan", "Viktor",
    "Ljupčo", "Kiril", "Blagoja", "Toni",
)  # fmt: skip
MK_FEMALE_FIRST_NAMES = (
    "Ivana", "Marija", "Elena", "Ana", "Katerina", "Biljana", "Jovana", "Simona",
    "Sanja", "Tamara", "Maja", "Vesna", "Dragana", "Nataša", "Sara", "Teodora",
    "Aleksandra", "Milena", "Snežana", "Gordana",
)  # fmt: skip
MK_SURNAMES = (
    "Petrovski", "Trajkovski", "Stojanovski", "Nikolovski", "Jovanovski", "Ristovski",
    "Angelovski", "Kostovski", "Spasovski", "Todorovski", "Ilievski", "Mitrevski",
    "Pavlovski", "Velkovski", "Popovski", "Stojanov", "Nikolov", "Georgiev",
    "Atanasov", "Andreev",
)  # fmt: skip

# Albanian surnames are not gendered.
AL_MALE_FIRST_NAMES = (
    "Arben", "Besnik", "Driton", "Agron", "Fatmir", "Ilir", "Valon", "Bujar",
    "Ermal", "Florian", "Gëzim", "Shpend", "Artan", "Blerim", "Kushtrim", "Visar",
)  # fmt: skip
AL_FEMALE_FIRST_NAMES = (
    "Arta", "Blerta", "Drita", "Elira", "Fjolla", "Lirije", "Mimoza", "Teuta",
    "Vjosa", "Albana", "Edona", "Shqipe", "Besa", "Dafina", "Hana", "Lindita",
)  # fmt: skip
AL_SURNAMES = (
    "Rexhepi", "Ademi", "Shabani", "Xhaferi", "Ibraimi", "Memeti", "Sulejmani", "Bajrami",
    "Jashari", "Ismaili", "Zeqiri", "Hasani", "Osmani", "Selmani", "Aliu", "Fazliu",
    "Mustafa", "Emini", "Asani", "Iseni",
)  # fmt: skip

# (city, weight) per name group, so Albanian names cluster in the north-west and Skopje.
MK_CITIES = (
    ("Skopje", 34), ("Bitola", 8), ("Kumanovo", 7), ("Prilep", 6), ("Veles", 5),
    ("Štip", 5), ("Ohrid", 5), ("Strumica", 5), ("Kavadarci", 4), ("Kočani", 3),
    ("Gevgelija", 3), ("Kičevo", 2), ("Tetovo", 2), ("Struga", 2),
)  # fmt: skip
AL_CITIES = (
    ("Skopje", 30), ("Tetovo", 22), ("Gostivar", 15), ("Struga", 9), ("Kumanovo", 8),
    ("Kičevo", 7), ("Debar", 5), ("Ohrid", 4),
)  # fmt: skip

# (preferred_language, weight) per name group.
MK_LANGUAGES = (("mk", 90), ("en", 10))
AL_LANGUAGES = (("sq", 80), ("mk", 12), ("en", 8))

# Public catalog: (name, monthly_price MKD, data_gb, minutes, roaming_included).
PUBLIC_PLANS = (
    ("Start", 399, 5, 300, False),
    ("Smart", 699, 20, 1000, False),
    ("Plus", 999, 50, 3000, False),
    ("Max", 1599, 150, 5000, True),
    ("Business", 1199, 60, 3000, False),
    ("Business Pro", 1799, 200, 5000, True),
)
B2C_PLAN_WEIGHTS = (("Start", 30), ("Smart", 35), ("Plus", 20), ("Max", 15))
B2B_PLAN_WEIGHTS = (("Business", 70), ("Business Pro", 30))

# B2B customers: (slug, company name, number of lines). Each company is one tenant
# (tenant_id "b2b-<slug>") and its email domain is "<slug>.example" (reserved TLD, RFC 2606).
COMPANIES = (
    ("vardar-logistika", "Vardar Logistika", 25),
    ("pelister-soft", "Pelister Soft", 18),
    ("ilirija-trade", "Ilirija Trade", 15),
    ("ohrid-tours", "Ohrid Tours", 12),
    ("sharr-agro", "Sharr Agro", 10),
    ("babuna-build", "Babuna Build", 10),
    ("arberia-med", "Arberia Med", 8),
    ("treska-energy", "Treska Energy", 7),
    ("galicica-foods", "Galičica Foods", 5),
    ("kozjak-print", "Kozjak Print", 4),
    ("drin-transport", "Drin Transport", 3),
    ("korab-legal", "Korab Legal", 3),
)

# Negotiated plans for three companies: slug -> (monthly_price MKD, data_gb, minutes).
# All include roaming. Every line of these companies is on its company's custom plan.
CUSTOM_PLANS = {
    "vardar-logistika": (1050, 100, 5000),
    "pelister-soft": (1350, 250, 3000),
    "ilirija-trade": (990, 80, 4000),
}
