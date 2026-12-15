CLASSES_CIBLES = [
    "Prenom",
    "Nom",
    "Date_de_naissance",
    "Date_d_expiration",
    "CIN",
    "Ville",
    "Autre",
]

LABEL_TO_ID = {label: idx for idx, label in enumerate(CLASSES_CIBLES)}
ID_TO_LABEL = {idx: label for idx, label in enumerate(CLASSES_CIBLES)}

LABEL_TOLERANCES = {
    "Prenom": 62,
    "Nom": 40,
    "Date_de_naissance": 10,
    "Date_d_expiration": 30,
    "CIN": 10,
    "Ville": 40,
}

DEFAULT_COORDINATE_TOLERANCE = 40