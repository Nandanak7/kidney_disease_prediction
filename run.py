import subprocess
import sys
import time

def main():
    print("Starting Kidney Disease Prediction System...")

    # Start FastAPI backend
    backend_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend:app", "--host", "127.0.0.1", "--port", "8010"],
        stdout=sys.stdout,
        stderr=sys.stderr
    )
    print("FastAPI backend started on http://127.0.0.1:8010")

    # Give backend a moment to start
    time.sleep(2)

    # Start Streamlit frontend
    frontend_process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "frontend.py", "--server.port", "8510", "--server.address", "127.0.0.1"],
        stdout=sys.stdout,
        stderr=sys.stderr
    )
    print("Streamlit frontend started on http://127.0.0.1:8510")

    try:
        # Keep the main process alive
        while True:
            time.sleep(1)
            # Check if either process terminated unexpectedly
            if backend_process.poll() is not None:
                print("Backend process terminated. Exiting.")
                break
            if frontend_process.poll() is not None:
                print("Frontend process terminated. Exiting.")
                break
    except KeyboardInterrupt:
        print("Shutting down services...")
    finally:
        backend_process.terminate()
        frontend_process.terminate()
        backend_process.wait()
        frontend_process.wait()
        print("Services stopped.")

if __name__ == "__main__":
    main()
