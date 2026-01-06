#!/usr/bin/env python3
"""
Quick start script for the Financial Chatbot Demo.

This script sets up the environment and launches the Streamlit demo.
"""

import subprocess
import sys
from pathlib import Path


def check_requirements():
    """Check if required packages are installed."""
    required_packages = [
        "streamlit",
        "pandas", 
        "numpy",
        "scikit-learn",
        "transformers",
        "plotly"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"Missing required packages: {', '.join(missing_packages)}")
        print("Please install them with: pip install -r requirements.txt")
        return False
    
    return True


def setup_data():
    """Set up sample data if it doesn't exist."""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Check if data files exist
    news_file = data_dir / "financial_news.csv"
    chat_file = data_dir / "chat_interactions.csv"
    
    if not news_file.exists() or not chat_file.exists():
        print("Creating sample data...")
        try:
            from src.data.preprocessing import create_sample_datasets
            create_sample_datasets("data")
            print("Sample data created successfully!")
        except Exception as e:
            print(f"Error creating sample data: {e}")
            return False
    
    return True


def launch_demo():
    """Launch the Streamlit demo."""
    demo_file = Path("demo/streamlit_app.py")
    
    if not demo_file.exists():
        print(f"Demo file not found: {demo_file}")
        return False
    
    print("Launching Financial Chatbot Demo...")
    print("The demo will open in your browser at http://localhost:8501")
    print("Press Ctrl+C to stop the demo")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(demo_file), "--server.port", "8501"
        ])
    except KeyboardInterrupt:
        print("\nDemo stopped by user")
    except Exception as e:
        print(f"Error launching demo: {e}")
        return False
    
    return True


def main():
    """Main function."""
    print("Financial Chatbot Demo - Quick Start")
    print("=" * 40)
    
    # Check requirements
    if not check_requirements():
        sys.exit(1)
    
    # Setup data
    if not setup_data():
        sys.exit(1)
    
    # Launch demo
    if not launch_demo():
        sys.exit(1)
    
    print("Demo completed successfully!")


if __name__ == "__main__":
    main()
