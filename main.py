from ultra_accurate_asl_system import UltraAccurateASLSystem

def main():
    """Primary entry point for the ASL recognition system."""
    print("Starting the Ultra-Accurate ASL Recognition System...")
    
    try:
        # Initialize and run the high-accuracy system
        asl_system = UltraAccurateASLSystem()
        
        # The main loop is encapsulated within the original script's main function
        # so we call it directly.
        from ultra_accurate_asl_system import main as run_ultra_accurate_system
        run_ultra_accurate_system()
        
    except ImportError:
        print("Error: Could not import from 'ultra_accurate_asl_system.py'.")
        print("Please ensure the file is in the correct directory and all dependencies are installed.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()