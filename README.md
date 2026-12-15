# 🐱 Meowdoku Solver
**Live Demo:** [meowdukusolver.streamlit.app](https://meowdukusolver.streamlit.app/)


An automated computer-vision and constraint-satisfaction solver for **Meowdoku** (Queens / Star Battle style logic puzzles). Upload a mobile screenshot of any board, and the application automatically detects the grid, clusters color regions, identifies pre-placed cats and `X` marks, and computes the exact solution.

---

## 📋 Table of Contents
- [Puzzle Rules](#-puzzle-rules)
- [Architecture Diagram](#-architecture-diagram)
- [Installation](#-installation)
- [How to Run](#-how-to-run)
- [Repository Files & Versions](#-repository-files--versions)
- [Solver Logic & Architecture](#-solver-logic--architecture)

---

## 🧩 Puzzle Rules
Every valid Meowdoku board obeys four constraints:
1. **One Cat per Row:** Each horizontal row contains exactly one cat.
2. **One Cat per Column:** Each vertical column contains exactly one cat.
3. **One Cat per Color Region:** Each colored territory contains exactly one cat.
4. **No Touching:** No two cats may touch horizontally, vertically, or diagonally (8-neighbor exclusion).

---

## 🗺️ Architecture Diagram

![Meowdoku Solver Architecture Diagram](./meowdoku_solver_logic.svg)

---

## ⚙️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/froilan-sia/meowdokusolver.git
   cd meowdokusolver
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install required Python dependencies:**
   ```bash
   pip install streamlit opencv-python-headless numpy scipy pandas pillow scikit-learn matplotlib
   ```

---

## 🚀 How to Run

### Streamlit Web Apps (`app*.py`)
Launch any of the Streamlit versions from your terminal:
```bash
streamlit run app-v5..py
```
*(Replace `app-v5..py` with `app.py`, `app-v2.py`, `app-v3.py`, or `app-v4.py` to test earlier iterations.)*

Once running, open the local URL shown in your terminal (typically `http://localhost:8501`) and drag and drop a mobile screenshot (e.g., `mobile_screenshot.png` or `mobile_screenshot_ok.png`).

### Standalone CLI Script (`meowduku_solver.py`)
```bash
python meowduku_solver.py
```

---

## 📂 Repository Files & Versions

| File | Role / Stage | Key Features & Changes |
| :--- | :--- | :--- |
| `meowduku_solver.py` | Standalone CLI Prototype | Command-line OpenCV script for local testing; isolates the board, generates diagnostic region overlays (`debug_regions.png`), and outputs solved trap cages (`meowdoku_solved.png`). |
| `app.py.old.py` | Archived Baseline | Earliest Streamlit web prototype prior to scale-invariant tile detection and constraint solver refactoring. |
| `app.py` | Web App (v1) | Base drag-and-drop Streamlit UI featuring resolution-independent tile lattice detection, 70th-percentile brightness watermark removal, pre-placed cat / `X` recognition, and recursive backtracking with one-click image download. |
| `app-v2.py` | Iteration v2 | Enhanced board isolation and perspective warping (`800x800` normalization) with refined LAB color clustering (`AgglomerativeClustering`) to prevent pastel region merging on larger boards. |
| `app-v3.py` | Iteration v3 | Added human-style step-by-step deterministic logical elimination alongside visual step breakdowns and debug region inspection. |
| `app-v4.py` | Iteration v4 | Improved pre-placed cat sprite detection (combining dark outline thresholds `< 65` and white fur highlights `> 235`) and enhanced Pillow (`PIL`) grid overlay rendering. |
| `app-v5..py` | Iteration v5 | **Pandas Exact Probability Engine:** Enumerates all valid full-board layouts via constrained backtracking, loads solutions into a `pandas.DataFrame` (`solutions_df`), and computes an $N \times N$ probability matrix (`1.00` guaranteed cat, `0.00` impossible cell, fractional odds on ambiguous boards) alongside styled heatmaps. |
| `app-v6.py` | Iteration v6 (Latest) | **Robust Mobile CV & X-Mark Support:** Uses HSV saturation morphological closing to isolate boards regardless of ad banners, filters out darker tile watermarks (waves/paws/bones) via 50th-percentile lightness masking, switches to Ward linkage (`linkage="ward"`) to separate close pastel shades (e.g., light pink vs. lilac), and detects user-placed white `X` marks (`blocked_cells`) with an interactive UI toggle. |
| `meowdoku_solver_logic.svg` | Architecture Diagram | Visual pipeline flowchart rendered in this README. |
| `mobile_screenshot*.png` | Test Inputs | Sample iPhone/Android game screenshots used to validate grid and tile detection. |
| `debug_regions.png` / `meowdoku_solved*.png` | Sample Outputs | Diagnostic region ID maps and solved board overlays. |


---

## 🧠 Solver Logic & Architecture

The solver pipeline operates in four stages:

### 1. Computer Vision (`parse_screenshot` / `locate_tile_grid`)
* **Grid & Tile Detection:** Extracts colorful tile contours via HSV saturation/grayscale masks, filters out decorative header icons and UI buttons using median tile dimensions, and infers the exact $N \times N$ lattice.
* **Perspective Warping:** Applies a 4-point perspective transform (`cv2.getPerspectiveTransform`) to normalize skewed or padded board crops into a clean square.
* **Watermark-Free Color Clustering:** Samples background pixels in **CIELAB color space** (filtering out darker paw/wave/fishbone tile watermarks) and groups the $N^2$ tiles into $N$ distinct color regions.
* **Pre-placed Cat & `X` Recognition:** Scans tile centers for high-contrast features (dark outlines/ears `< 65` and white highlights `> 235` for cats; thin diagonal strokes for user-placed `X` marks) to lock or exclude cells before solving.

### 2. Logical Deduction & Pandas Probability Solving (`app-v5..py`)
* **Deterministic Elimination (v1–v4):** Iteratively applies human deduction rules—locking sole open candidates in a row, column, or color region and eliminating 8-neighbor/line exclusions.
* **Constrained Backtracking + Pandas Probability Matrix (v5):**
  1. Recursively places one cat per row (`0` to `N-1`), skipping rows already locked by a preset cat.
  2. Prunes branches violating column uniqueness, region uniqueness, or 8-neighbor adjacency (`|Δr| <= 1` and `|Δc| <= 1`).
  3. Aggregates all valid board states into a `pandas.DataFrame` (`solutions_df`) and calculates `solutions_df.mean().unstack()` to render an $N \times N$ probability table (`1.00` = guaranteed cat, `0.00` = impossible square, fractional values = remaining candidates).

### 3. Visualization (`render_solved_board`)
* Overlays color-matched trap cages and badges (`PRESET` vs. solved `CAT`) directly onto the original mobile screenshot, paired with a downloadable PNG and the interactive `pandas` probability matrix in Streamlit.
