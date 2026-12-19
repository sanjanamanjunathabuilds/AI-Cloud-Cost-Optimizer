"""
AI-Based Cloud Cost Optimization System
Day 1: Project initialization
"""

from datetime import datetime


def display_project_information():
    print("=" * 60)
    print("AI-BASED CLOUD COST OPTIMIZATION SYSTEM")
    print("=" * 60)

    print("Project Status  : Initializing")
    print("Programming     : Python")
    print("Machine Learning: Scikit-learn")
    print("Cloud Platform  : AWS")
    print("AI Integration  : Google Gemini")
    print("Dashboard       : Streamlit")
    print("Backend         : FastAPI")

    print("-" * 60)
    print(
        "Project started:",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    print("Environment setup successful!")
    print("=" * 60)


if __name__ == "__main__":
    display_project_information()
