"""
Entry point to run the Streamlit UI.

Usage:
    python run_ui.py
    OR
    streamlit run ui/streamlit_app.py
"""

import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "ui/streamlit_app.py",
        "--server.port", "8501",
    ])
