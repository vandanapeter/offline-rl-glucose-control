#!/usr/bin/env python3
"""
Launch the T1D Offline RL Web Dashboard

Simple launcher script for the Streamlit web interface.
Run this to start the interactive dashboard.
"""

import subprocess
import sys
import os
from pathlib import Path

def main():
    # Change to project directory
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    print("🩺 T1D Offline RL Dashboard")
    print("=" * 40)
    print("Starting web interface...")
    print("📱 URL: http://localhost:8501")
    print("⏹️  Press Ctrl+C to stop")
    print("=" * 40)
    
    try:
        # Launch Streamlit
        cmd = [
            str(project_root / "ven" / "Scripts" / "streamlit.exe"),
            "run",
            "frontend/app.py",
            "--server.address", "localhost",
            "--server.port", "8501",
            "--browser.gatherUsageStats", "false"
        ]
        
        subprocess.run(cmd, check=True)
        
    except KeyboardInterrupt:
        print("\n👋 Shutting down web server...")
        
    except FileNotFoundError:
        print("❌ Streamlit not found. Please install with:")
        print("   pip install streamlit")
        
    except Exception as e:
        print(f"❌ Error launching app: {e}")

if __name__ == "__main__":
    main()