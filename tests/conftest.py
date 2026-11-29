import os

# Tests never export traces, even if a developer's .env turns tracing on: set before app.main is
# imported, and load_dotenv never overrides a variable that is already set.
os.environ["TRACING_ENABLED"] = "false"
