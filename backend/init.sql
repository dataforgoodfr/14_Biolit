CREATE TABLE IF NOT EXISTS doris_table (
    nom_scientifique TEXT,
    lien_doris TEXT,
    UNIQUE (nom_scientifique)
);

CREATE TABLE IF NOT EXISTS ml_no_crops (
    run_name TEXT,
    id_observation TEXT PRIMARY KEY,
    path_s3 TEXT
);

-- path_s3 pointe sur l'image ORIGINALE ; le crop n'est pas stocké, il est défini
-- par sa boîte (x1, y1, x2, y2) en pixels de l'original (orig_width x orig_height).
CREATE TABLE IF NOT EXISTS ml_crops (
    run_name TEXT,
    id_crops TEXT PRIMARY KEY,
    regne TEXT,
    confiance FLOAT,
    path_s3 TEXT,
    x1 INT,
    y1 INT,
    x2 INT,
    y2 INT,
    orig_width INT,
    orig_height INT
);

-- Bases déjà créées avant l'ajout de la boîte (idempotent, sans effet sinon).
-- Les anciennes lignes gardent des coordonnées NULL et un path_s3 vers le crop.
ALTER TABLE ml_crops
    ADD COLUMN IF NOT EXISTS x1 INT,
    ADD COLUMN IF NOT EXISTS y1 INT,
    ADD COLUMN IF NOT EXISTS x2 INT,
    ADD COLUMN IF NOT EXISTS y2 INT,
    ADD COLUMN IF NOT EXISTS orig_width INT,
    ADD COLUMN IF NOT EXISTS orig_height INT;

CREATE TABLE IF NOT EXISTS ml_taxonomy (
    run_name TEXT,
    id_crops TEXT PRIMARY KEY,
    id_observation INT,
    latitude FLOAT,
    longitude FLOAT,
    regne TEXT,
    confiance FLOAT,
    path_s3 TEXT,
    nom_scientifique TEXT,
    lien_doris TEXT
);

CREATE TABLE IF NOT EXISTS observations (
    id_observation INT PRIMARY KEY,
    date_observation TIMESTAMP,
    lien_observation TEXT,
    observateur TEXT,
    url_sortie TEXT,
    espece_identifiee TEXT,
    heure_debut TIME,
    heure_fin TIME,
    latitude FLOAT,
    longitude FLOAT,
    photos TEXT,
    relais INT,
    id_espece INT,
    nom_scientifique TEXT,
    nom_commun TEXT,
    categorie_programme INT,
    programme TEXT,
    validee TEXT
);