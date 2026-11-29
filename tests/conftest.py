import os

# Tests never export traces or warm up real models, even if a developer's .env turns these on: set
# before app.main is imported, and load_dotenv never overrides a variable that is already set.
os.environ["TRACING_ENABLED"] = "false"
os.environ["WARMUP_ENABLED"] = "false"
