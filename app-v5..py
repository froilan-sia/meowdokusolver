import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from sklearn.cluster import AgglomerativeClustering

st.set_page_config(page_title="Meowdoku Solver", page_icon="🐱", layout="wide")


# ---------------------------------------------------------
# 1. COMPUTER VISION: BOARD, COLORS & EXISTING CATS
# ---------------------------------------------------------
def parse_screenshot(bgr_img, warp_size=800):
    min_bgr = np.min(bgr_img, axis=2)
    _, mask = cv2.threshold(min_bgr, 232, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_h, img_w = bgr_img.shape[:2]
    min_tile_w, max_tile_w = img_w * 0.055, img_w * 0.14

    raw_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if min_tile_w < w < max_tile_w and 0.82 < (w / float(h)) < 1.22:
            raw_boxes.append((x, y, x + w, y + h, w, h))

    if len(raw_boxes) < 16:
        raise ValueError(f"Could not detect enough grid tiles (found {len(raw_boxes)}).")

    widths = np.array([b[4] for b in raw_boxes])
    med_w = np.median(widths)
    tile_boxes = [
        (b[0], b[1], b[2], b[3])
        for b in raw_boxes
        if abs(b[4] - med_w) <= med_w * 0.15 and abs(b[5] - med_w) <= med_w * 0.15
    ]

    tile_boxes.sort(key=lambda b: b[1])
    clusters = [[tile_boxes[0]]]
    for box in tile_boxes[1:]:
        if box[1] - clusters[-1][-1][3] > med_w * 1.5:
            clusters.append([box])
        else:
            clusters[-1].append(box)
    grid_boxes = max(clusters, key=len)

    boxes = np.array(grid_boxes)
    x_min, y_min = boxes[:, 0].min(), boxes[:, 1].min()
    x_max, y_max = boxes[:, 2].max(), boxes[:, 3].max()

    pitch = med_w * 1.065
    n_x = int(round((x_max - x_min) / pitch))
    n_y = int(round((y_max - y_min) / pitch))
    n = n_x if n_x == n_y else int(round((n_x + n_y) / 2))

    src_pts = np.array(
        [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [[0.0, 0.0], [warp_size, 0.0], [warp_size, warp_size], [0.0, warp_size]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(bgr_img, M, (warp_size, warp_size))

    lab_board = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
    gray_board = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    cell_size = warp_size / n

    rim_lab_features = []
    rim_rgb_colors = []
    preset_cats = []

    for r in range(n):
        for c in range(n):
            y1, x1 = int(r * cell_size), int(c * cell_size)
            y2, x2 = int((r + 1) * cell_size), int((c + 1) * cell_size)

            cell_lab = lab_board[y1:y2, x1:x2]
            cell_bgr = warped[y1:y2, x1:x2]
            cell_gray = gray_board[y1:y2, x1:x2]
            ch, cw = cell_lab.shape[:2]

            patches_lab = [
                cell_lab[int(ch * 0.12):int(ch * 0.22), int(cw * 0.12):int(cw * 0.22)],
                cell_lab[int(ch * 0.12):int(ch * 0.22), int(cw * 0.78):int(cw * 0.88)],
                cell_lab[int(ch * 0.78):int(ch * 0.88), int(cw * 0.12):int(cw * 0.22)],
                cell_lab[int(ch * 0.78):int(ch * 0.88), int(cw * 0.78):int(cw * 0.88)],
            ]
            patches_bgr = [
                cell_bgr[int(ch * 0.12):int(ch * 0.22), int(cw * 0.12):int(cw * 0.22)],
                cell_bgr[int(ch * 0.12):int(ch * 0.22), int(cw * 0.78):int(cw * 0.88)],
                cell_bgr[int(ch * 0.78):int(ch * 0.88), int(cw * 0.12):int(cw * 0.22)],
                cell_bgr[int(ch * 0.78):int(ch * 0.88), int(cw * 0.78):int(cw * 0.88)],
            ]
            rim_lab_features.append(
                np.median(np.vstack([p.reshape(-1, 3) for p in patches_lab]), axis=0)
            )
            bgr_med = np.median(
                np.vstack([p.reshape(-1, 3) for p in patches_bgr]), axis=0
            )
            rim_rgb_colors.append((int(bgr_med[2]), int(bgr_med[1]), int(bgr_med[0])))

            center_gray = cell_gray[int(ch * 0.25):int(ch * 0.75), int(cw * 0.25):int(cw * 0.75)]
            has_black = np.mean(center_gray < 65) > 0.04
            has_white = np.mean(center_gray > 235) > 0.04
            if has_black and has_white:
                preset_cats.append((r, c))

    clustering = AgglomerativeClustering(
        n_clusters=n, metric="euclidean", linkage="average"
    )
    labels = clustering.fit_predict(np.array(rim_lab_features))
    regions = labels.reshape((n, n))

    region_palette = {}
    for reg_id in range(n):
        idxs = [i for i, lbl in enumerate(labels) if lbl == reg_id]
        avg_rgb = np.mean([rim_rgb_colors[i] for i in idxs], axis=0).astype(int)
        region_palette[reg_id] = tuple(avg_rgb)

    return n, regions, region_palette, preset_cats


# ---------------------------------------------------------
# 2. PANDAS EXACT PROBABILITY SOLVER
# ---------------------------------------------------------
def solve_with_pandas_probs(regions, preset_cats):
    """
    Finds all valid cat placements honoring detected preset_cats,
    loads them into a pandas DataFrame, and returns the exact probability grid.
    """
    n = regions.shape[0]
    colors_df = pd.DataFrame(regions)

    preset_by_row = {r: c for r, c in preset_cats}
    if len(preset_by_row) != len(preset_cats):
        raise ValueError("Invalid preset cats detected: two cats in the same row.")

    valid_boards = []

    def backtrack(row, placed_cats, used_cols, used_regions):
        if row == n:
            flat_board = [
                1 if (r, c) in placed_cats else 0
                for r in range(n)
                for c in range(n)
            ]
            valid_boards.append(flat_board)
            return

        candidate_cols = [preset_by_row[row]] if row in preset_by_row else range(n)

        for col in candidate_cols:
            reg = int(regions[row, col])

            if col in used_cols or reg in used_regions:
                continue

            if any(abs(r - row) <= 1 and abs(c - col) <= 1 for r, c in placed_cats):
                continue

            placed_cats.add((row, col))
            used_cols.add(col)
            used_regions.add(reg)

            backtrack(row + 1, placed_cats, used_cols, used_regions)

            placed_cats.remove((row, col))
            used_cols.remove(col)
            used_regions.remove(reg)

    backtrack(0, set(), set(), set())

    if not valid_boards:
        raise ValueError(
            "No valid solution found! Check if the screenshot cropped cleanly or misidentified a cat."
        )

    cols = pd.MultiIndex.from_product([range(n), range(n)], names=["row", "col"])
    solutions_df = pd.DataFrame(valid_boards, columns=cols)

    prob_df = solutions_df.mean().unstack(level="col")
    return prob_df, colors_df, len(valid_boards)


# ---------------------------------------------------------
# 3. BOARD RENDERER (COLOR GRID + PROBABILITIES / CATS)
# ---------------------------------------------------------
def render_solved_board(regions, region_palette, prob_df, preset_cats, cell_px=80):
    n = regions.shape[0]
    img = Image.new("RGB", (n * cell_px, n * cell_px), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    for r in range(n):
        for c in range(n):
            x1, y1 = c * cell_px, r * cell_px
            x2, y2 = x1 + cell_px, y1 + cell_px
            bg_color = region_palette[int(regions[r, c])]
            draw.rectangle([x1 + 2, y1 + 2, x2 - 2, y2 - 2], fill=bg_color)

            prob = prob_df.loc[r, c]
            cx, cy = x1 + cell_px // 2, y1 + cell_px // 2

            if (r, c) in preset_cats:
                draw.text((cx - 18, cy - 8), "PRESET", fill=(0, 0, 0))
            elif np.isclose(prob, 1.0):
                draw.ellipse(
                    [cx - 18, cy - 18, cx + 18, cy + 18],
                    fill=(20, 20, 20),
                    outline=(255, 255, 255),
                    width=2,
                )
                draw.text((cx - 10, cy - 6), "CAT", fill=(255, 255, 255))
            elif prob > 0:
                draw.text((cx - 14, cy - 6), f"{prob:.0%}", fill=(0, 0, 0))
            else:
                draw.text((cx - 3, cy - 6), "·", fill=(80, 80, 80))

    return img


# ---------------------------------------------------------
# 4. STREAMLIT UI
# ---------------------------------------------------------
st.title("🐱 Meowdoku Pandas Probability Solver")
uploaded_file = st.file_uploader("Upload a Meowdoku screenshot", type=["png", "jpg", "jpeg"])

if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    try:
        n, regions, region_palette, preset_cats = parse_screenshot(bgr_img)
        prob_df, colors_df, num_solutions = solve_with_pandas_probs(regions, preset_cats)

        st.success(
            f"Detected **{n}×{n}** board with **{len(preset_cats)}** pre-placed cat(s). "
            f"Found **{num_solutions}** valid solution(s)."
        )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Solved Board Overlay")
            solved_img = render_solved_board(regions, region_palette, prob_df, preset_cats)
            st.image(solved_img, use_container_width=True)

        with col2:
            st.subheader("Pandas Probability DataFrame")
            display_df = prob_df.copy()
            display_df.index = [f"R{i+1}" for i in range(n)]
            display_df.columns = [f"C{i+1}" for i in range(n)]
            st.dataframe(
                display_df.style.format("{:.2f}").background_gradient(
                    cmap="YlGn", vmin=0, vmax=1
                )
            )

        with st.expander("Detected Region ID DataFrame"):
            reg_display = colors_df.copy()
            reg_display.index = [f"R{i+1}" for i in range(n)]
            reg_display.columns = [f"C{i+1}" for i in range(n)]
            st.dataframe(reg_display)

    except Exception as e:
        st.error(f"Error solving board: {e}")
