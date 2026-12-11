-- Runs once, on first start of an empty data volume (an existing volume: python -m cfr_v2.stores setup).
-- cfr_stores: the LightRAG stores, one workspace each, and their records (LDR-0049).
CREATE DATABASE cfr_stores OWNER cfr;
\connect cfr_stores
CREATE EXTENSION IF NOT EXISTS vector;
