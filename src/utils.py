import os
import sys
from dotenv import load_dotenv

# Reconfigure stdout/stderr to UTF-8 on Windows to prevent console crashes with unicode characters
if sys.platform.startswith("win") and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if sys.platform.startswith("win") and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Base project directory (parent of src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Load variables from .env
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Path configurations
STOCKFISH_PATH = os.environ.get("STOCKFISH_PATH", "")
DB_PATH = os.path.join(BASE_DIR, "db", "position_db")
MODEL_PATH = os.path.join(BASE_DIR, "models", "extraction_model_v2.pt")
OLD_MODEL_PATH = os.path.join(BASE_DIR, "models", "extraction_model.pt")

# Folders
TRAINING_DIR = os.path.join(BASE_DIR, "data", "training_data")
RETRAIN_DIR = os.path.join(BASE_DIR, "data", "retrain_data")
INPUT_DIR = os.path.join(BASE_DIR, "data", "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# Ensure folders exist
os.makedirs(os.path.join(BASE_DIR, "db"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
os.makedirs(TRAINING_DIR, exist_ok=True)
os.makedirs(RETRAIN_DIR, exist_ok=True)
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Sane defaults for keys
LLM_MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
PORT = int(os.environ.get("PORT", "5001"))

# Stockfish fallback search
if not STOCKFISH_PATH or not os.path.exists(STOCKFISH_PATH):
    import shutil
    candidate = shutil.which("stockfish")
    if candidate:
        STOCKFISH_PATH = candidate
    else:
        # Search common system directories or display a helpful message
        pass


class GroqKeyManager:
    """
    Manages a pool of Groq API keys and rotates them when rate limits (429) occur.
    """
    def __init__(self, keys=None):
        if keys is None:
            keys_str = os.environ.get("GROQ_API_KEYS", "")
            if not keys_str:
                single_key = os.environ.get("GROQ_API_KEY", "")
                keys = [single_key] if single_key else []
            else:
                keys = [k.strip() for k in keys_str.split(",") if k.strip()]
        
        # Deduplicate and preserve order
        seen = set()
        self.keys = [x for x in keys if not (x in seen or seen.add(x))]
        self.current_index = 0
        
        if not self.keys:
            print("[GroqKeyManager] WARNING: No Groq API keys configured. Please set GROQ_API_KEYS in your .env.")
        else:
            print(f"[GroqKeyManager] Loaded {len(self.keys)} unique API keys for rotation.")

    def get_client(self):
        if not self.keys:
            # Re-read in case dotenv loaded late
            self.__init__()
            if not self.keys:
                raise ValueError("No Groq API keys found. Set GROQ_API_KEYS in your .env file.")
        
        from groq import Groq
        key = self.keys[self.current_index]
        return Groq(api_key=key)

    def rotate_key(self):
        if not self.keys or len(self.keys) <= 1:
            return
        self.current_index = (self.current_index + 1) % len(self.keys)
        masked_key = f"...{self.keys[self.current_index][-6:]}" if len(self.keys[self.current_index]) > 6 else "Key"
        print(f"[GroqKeyManager] Rotated to Groq API key index {self.current_index} (ending in {masked_key})")
