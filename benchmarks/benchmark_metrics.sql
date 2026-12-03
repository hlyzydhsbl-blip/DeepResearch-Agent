CREATE TABLE model_benchmarks (
    model_name TEXT PRIMARY KEY,
    vram_gb REAL NOT NULL,
    pass_at_1 REAL NOT NULL,
    tokens_per_sec REAL NOT NULL,
    ttft_ms INTEGER NOT NULL,
    architecture TEXT NOT NULL
);
INSERT INTO model_benchmarks VALUES ('qwen2.5:7b', 4.7, 54.0, 68.5, 115, '稠密 7B 模型');
INSERT INTO model_benchmarks VALUES ('qwen3.5:9b', 6.6, 76.5, 62.0, 145, '稠密 9B 混合推理模型');
INSERT INTO model_benchmarks VALUES ('qwen3.5:14b', 9.8, 82.4, 48.0, 210, '稠密 14B 中量级模型');
INSERT INTO model_benchmarks VALUES ('qwen3.8:27b', 17.5, 88.0, 41.2, 320, '稠密 27B 旗舰本地模型');
INSERT INTO model_benchmarks VALUES ('qwen3-moe:30b-a3b', 18.8, 84.6, 79.4, 165, 'MoE 30B 总参 / 3B 激活模型');
INSERT INTO model_benchmarks VALUES ('deepseek-v3-api', 0.0, 91.8, 85.0, 420, '云端 MoE 远程 API');
INSERT INTO model_benchmarks VALUES ('bge-reranker-v2-m3', 1.2, 0.0, 420.0, 18, '多语言精排交叉编码器');
INSERT INTO model_benchmarks VALUES ('llama3.1:8b', 5.1, 61.5, 64.0, 130, '稠密 8B 通用模型');

CREATE TABLE serving_configs (
    config_id TEXT PRIMARY KEY,
    gpu_spec TEXT NOT NULL,
    kv_precision TEXT NOT NULL,
    max_context_k INTEGER NOT NULL,
    peak_vram_gb REAL NOT NULL,
    p99_ttft_ms INTEGER NOT NULL,
    end_to_end_latency_s REAL NOT NULL,
    monthly_cost_cny INTEGER NOT NULL
);
INSERT INTO serving_configs VALUES ('CFG-12G-Q4-FP16KV', '单卡 RTX 4070 12GB', 'FP16', 8, 12.6, 480, 18.4, 950);
INSERT INTO serving_configs VALUES ('CFG-12G-Q4-Q8KV', '单卡 RTX 4070 12GB', 'q8_0', 16, 10.4, 240, 11.2, 950);
INSERT INTO serving_configs VALUES ('CFG-24G-14B-FP8KV', '单卡 RTX 4090D 24GB', 'FP8', 24, 18.2, 290, 14.5, 2200);
INSERT INTO serving_configs VALUES ('CFG-DUAL4090D-27B-TP2', '双卡 RTX 4090D 48GB', 'FP8', 32, 29.4, 310, 19.8, 4300);
INSERT INTO serving_configs VALUES ('CFG-ROUTED-9B-27B', '12GB 本机 9B + 远程 27B 路由', 'q8_0/FP8', 16, 10.4, 210, 9.6, 1480);
INSERT INTO serving_configs VALUES ('CFG-NAIVE-27B-ALL', '全量 27B 单阶段串行推理', 'FP16', 16, 36.2, 540, 20.1, 4300);
