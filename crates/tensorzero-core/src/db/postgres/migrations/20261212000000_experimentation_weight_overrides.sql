CREATE TABLE IF NOT EXISTS tensorzero.experimentation_weight_overrides (
    function_name TEXT PRIMARY KEY,
    candidate_variants JSONB NOT NULL,
    fallback_variants TEXT[] NOT NULL DEFAULT '{}',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
