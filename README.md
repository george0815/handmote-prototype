# handmote-prototype


Python prototype that aims to turn a webcam into a wiimote.

- Google MediaPipe for hand tracking
- OpenCV for computer vision
- Cemu DSU for the motion server

1. Run the prototype using uv run pointer.py
2. Open Dolphin, configure wiimotes and chose evdev/0/Handmote
3. Load the handmote.ini controller profile included in this repo


In the future I want to fork Dolphin, port this to C++ and integrate into Dolphin directly.
