CREATE TABLE model_benchmarks (
    model_name TEXT PRIMARY KEY,
    vram_gb REAL NOT NULL,
    pass_at_1 REAL NOT NULL,
    tokens_per_sec REAL NOT NULL,
    architecture TEXT NOT NULL
);
INSERT INTO model_benchmarks VALUES ('qwen2.5:7b', 4.7, 54.0, 68.5, '稠密 7B');
INSERT INTO model_benchmarks VALUES ('qwen3.5:9b', 6.6, 76.5, 62.0, '稠密 9B 混合模型');
INSERT INTO model_benchmarks VALUES ('qwen3.8:27b', 17.5, 88.0, 41.2, '稠密 27B 推理模型');
