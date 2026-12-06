CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;
CREATE TABLE IF NOT EXISTS embedding_migrations (
    name text PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS labels (
    id text PRIMARY KEY,
    set_id text NOT NULL,
    version integer NOT NULL,
    effective date NOT NULL,
    aliases text[] NOT NULL,
    UNIQUE (set_id, version)
);
CREATE INDEX IF NOT EXISTS labels_aliases ON labels USING gin(aliases);
CREATE INDEX IF NOT EXISTS labels_set_version ON labels (set_id, version DESC);

CREATE TABLE IF NOT EXISTS sections (
    label_id text REFERENCES labels(id) ON DELETE CASCADE,
    name text NOT NULL,
    body text NOT NULL,
    PRIMARY KEY (label_id, name)
);
CREATE TABLE IF NOT EXISTS chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    label_id text NOT NULL,
    section text NOT NULL,
    ordinal integer NOT NULL,
    body text NOT NULL,
    embedding vector(384) NOT NULL,
    document tsvector GENERATED ALWAYS AS (
        to_tsvector('english', replace(section, '_', ' ') || ' ' || body)
    ) STORED,
    FOREIGN KEY (label_id, section) REFERENCES sections(label_id, name) ON DELETE CASCADE,
    UNIQUE (label_id, section, ordinal)
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks USING gin(document);

CREATE OR REPLACE VIEW current_labels AS
SELECT DISTINCT ON (set_id) * FROM labels ORDER BY set_id, version DESC;
