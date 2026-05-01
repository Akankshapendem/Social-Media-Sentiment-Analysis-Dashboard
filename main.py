"""
Main entry point for Social Media Sentiment Analysis Dashboard
Run this script to start the complete pipeline
"""

import os
import sys
import argparse
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def run_data_generation():
    """Run data generation pipeline"""
    print("🔄 Running Data Generation Pipeline...")
    try:
        from data_generator import main as gen_main
        gen_main()
        print("✅ Data generation completed!")
    except Exception as e:
        print(f"❌ Data generation failed: {e}")

def run_preprocessing():
    """Run data preprocessing pipeline"""
    print("🔄 Running Data Preprocessing Pipeline...")
    try:
        from preprocessing import main as prep_main
        prep_main()
        print("✅ Data preprocessing completed!")
    except Exception as e:
        print(f"❌ Data preprocessing failed: {e}")

def run_feature_engineering():
    """Run feature engineering pipeline"""
    print("🔄 Running Feature Engineering Pipeline...")
    try:
        from feature_engineering import main as feat_main
        feat_main()
        print("✅ Feature engineering completed!")
    except Exception as e:
        print(f"❌ Feature engineering failed: {e}")

def run_model_training():
    """Run model training pipeline"""
    print("🔄 Running Model Training Pipeline...")
    try:
        from train_model import main as train_main
        train_main()
        print("✅ Model training completed!")
    except Exception as e:
        print(f"❌ Model training failed: {e}")

def run_dashboard():
    """Run the dashboard"""
    print("🚀 Starting Dashboard...")
    try:
        import subprocess
        import webbrowser
        import time
        
        # Start Streamlit dashboard
        dashboard_path = os.path.join(os.path.dirname(__file__), 'app', 'dashboard.py')
        
        print("📊 Launching Streamlit dashboard...")
        print(f"📍 Dashboard location: {dashboard_path}")
        
        # Open dashboard in browser after a short delay
        def open_browser():
            time.sleep(3)
            webbrowser.open('http://localhost:8501')
        
        import threading
        browser_thread = threading.Thread(target=open_browser)
        browser_thread.daemon = True
        browser_thread.start()
        
        # Run streamlit
        subprocess.run(['streamlit', 'run', dashboard_path, '--server.port', '8501'])
        
    except Exception as e:
        print(f"❌ Dashboard failed to start: {e}")

def run_full_pipeline():
    """Run the complete pipeline"""
    print("🚀 Starting Complete Pipeline...")
    print("=" * 50)
    
    # Step 1: Data Generation
    run_data_generation()
    print()
    
    # Step 2: Data Preprocessing
    run_preprocessing()
    print()
    
    # Step 3: Feature Engineering
    run_feature_engineering()
    print()
    
    # Step 4: Model Training
    run_model_training()
    print()
    
    # Step 5: Dashboard
    print("✅ Complete pipeline finished!")
    print("🎉 You can now run the dashboard using: python main.py --dashboard")
    print("📊 Or start the dashboard directly with: streamlit run app/dashboard.py")

def check_requirements():
    """Check if required files and directories exist"""
    print("🔍 Checking requirements...")
    
    required_dirs = [
        'data/raw',
        'data/processed', 
        'src',
        'models',
        'app',
        'outputs/plots'
    ]
    
    missing_dirs = []
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print("❌ Missing directories:")
        for dir_path in missing_dirs:
            print(f"  - {dir_path}")
        print("Please run the setup first or create missing directories.")
        return False
    
    print("✅ All required directories exist!")
    return True

def setup_project():
    """Setup project structure and dependencies"""
    print("🔧 Setting up project...")
    
    # Create directories
    directories = [
        'data/raw',
        'data/processed',
        'src',
        'models', 
        'app',
        'outputs/plots',
        'outputs/reports',
        'images',
        'docs',
        'notebooks'
    ]
    
    for dir_path in directories:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✅ Created directory: {dir_path}")
    
    # Check requirements.txt
    if not os.path.exists('requirements.txt'):
        print("❌ requirements.txt not found!")
        return False
    
    print("✅ Project setup completed!")
    print("💡 Next steps:")
    print("   1. Install dependencies: pip install -r requirements.txt")
    print("   2. Run full pipeline: python main.py --full")
    print("   3. Start dashboard: python main.py --dashboard")
    
    return True

def main():
    """Main function with command line arguments"""
    parser = argparse.ArgumentParser(
        description="Social Media Sentiment Analysis Dashboard",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --setup              # Setup project structure
  python main.py --full               # Run complete pipeline
  python main.py --generate           # Generate synthetic data only
  python main.py --preprocess         # Preprocess data only
  python main.py --features           # Feature engineering only
  python main.py --train              # Train model only
  python main.py --dashboard          # Start dashboard only
  python main.py --check              # Check requirements
        """
    )
    
    parser.add_argument('--setup', action='store_true', 
                       help='Setup project structure and directories')
    parser.add_argument('--check', action='store_true',
                       help='Check if all requirements are met')
    parser.add_argument('--full', action='store_true',
                       help='Run complete pipeline from data generation to model training')
    parser.add_argument('--generate', action='store_true',
                       help='Generate synthetic social media data')
    parser.add_argument('--preprocess', action='store_true',
                       help='Run data preprocessing pipeline')
    parser.add_argument('--features', action='store_true',
                       help='Run feature engineering pipeline')
    parser.add_argument('--train', action='store_true',
                       help='Run model training pipeline')
    parser.add_argument('--dashboard', action='store_true',
                       help='Start the Streamlit dashboard')
    
    args = parser.parse_args()
    
    # Print header
    print("🎯 Social Media Sentiment Analysis Dashboard")
    print("=" * 50)
    
    # Handle arguments
    if args.setup:
        setup_project()
    elif args.check:
        check_requirements()
    elif args.full:
        if check_requirements():
            run_full_pipeline()
    elif args.generate:
        run_data_generation()
    elif args.preprocess:
        run_preprocessing()
    elif args.features:
        run_feature_engineering()
    elif args.train:
        run_model_training()
    elif args.dashboard:
        run_dashboard()
    else:
        print("📖 Help: Use --help to see available options")
        print("\n🚀 Quick Start:")
        print("   1. python main.py --setup")
        print("   2. python main.py --full")
        print("   3. python main.py --dashboard")

if __name__ == "__main__":
    main()
