"""The zipper-merge simulator with all its settings in one window.

    Scripts\\python.exe gui.py

Settings sit in tabs on top (Simulation, Experiments, Training); the road runs below.

This file only starts the window. It stays this small on purpose: the Experiments tab
runs simulations in worker processes, and on Windows every worker re-imports this file.
"""
if __name__ == "__main__":
    from gui_app import main
    main()
