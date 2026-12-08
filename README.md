# Terminator 2: Judgement Day

An autonomous simulation: John Connor tries to escape, the T-800 protects him and the T-1000 hunts him.

## Download

1. On GitHub, click **Code → Download ZIP**.
2. Extract the ZIP and open `final_project`. If `main.py` is already in the extracted folder, use that folder instead.
3. Install **Python 3.12 or newer** from [python.org](https://www.python.org/downloads/).

Keep all the program files together.

## Run

Open a terminal in the folder containing `main.py`.

**Mac / Linux:**

```bash
python3 main.py
```

**Windows:**

```bat
py -3 main.py
```

If Python reports that Tkinter is missing, install Tkinter for your Python installation.

## Controls

- **Run / Pause:** start or pause.
- **Step:** advance one step while paused.
- **Reset:** restart.
- **Map seed:** enter a whole number, then press Reset to change hazard placement.
- **Strategy:** choose advanced or baseline, then press Reset.
- **Speed slider:** change the playback speed.

**J** = John, **8** = T-800, **T** = T-1000. Dark cells are walls, orange cells are hazards and the green safe-zone cell is John's destination.

The run stops when John escapes, John or the T-1000 is eliminated, or the time limit is reached. Press Reset to run again. Close the window to exit.
