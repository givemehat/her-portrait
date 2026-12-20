import os
import math
import pygame
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(BASE_DIR, "portrait.jpg")

COLS = 220
FONT_SIZE = 8
RENDER_FPS = 60
INTRO_SEC = 10.5
BG = (0, 0, 0)
RAMP = " .,:;+*#%@"

LEFT_EYE = (20.0, 99.0, 1.8, 5.2)
RIGHT_EYE = (20.6, 138.0, 1.9, 5.8)

# Vivid palettes (cycle with C)
COLOR_MODES = [
    ("Royal Crimson & Gold", 0.92, (255, 232, 215), 1.18),
    ("Ruby & Champagne",     0.85, (255, 210, 218), 1.16),
    ("Emerald & Gold",       0.75, (195, 255, 225), 1.15),
    ("Pure Silver",          0.00, (255, 255, 255), 1.00),
]

STORY_BEATS = [
    (1.5,  8.5,  "out of the dark, a quiet memory begins to form..."),
    (11.0, 17.5, "first the eyes, then the stillness of her gaze."),
    (18.5, 25.5, "crimson silk, molten gold, and a silence that stays."),
]


def boost_vibrance(rgb, factor=1.35):
    """Boost color richness (crimson & gold) without blowing out skin."""
    lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])[..., None]
    return np.clip(lum + (rgb - lum) * factor, 0.0, 1.0).astype(np.float32)


def load_portrait(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError("Unable to read portrait image.")

    bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    h, w = bgr.shape[:2]

    y0, y1 = int(h * 0.06), int(h * 0.95)
    x0, x1 = int(w * 0.12), int(w * 0.88)
    crop = bgr[y0:y1, x0:x1]

    smooth = cv2.bilateralFilter(crop, d=5, sigmaColor=22, sigmaSpace=22)
    blur = cv2.GaussianBlur(smooth, (0, 0), 1.4)
    sharp = cv2.addWeighted(smooth, 1.38, blur, -0.38, 0)

    rows = int(COLS * (y1 - y0) / (x1 - x0) * 0.5)
    g = cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB)

    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    g_mix = cv2.addWeighted(g, 0.80, clahe.apply(g), 0.20, 0)

    small_g = cv2.resize(g_mix, (COLS, rows), interpolation=cv2.INTER_AREA).astype(np.float32)
    small_rgb = cv2.resize(rgb, (COLS, rows), interpolation=cv2.INTER_AREA).astype(np.float32)

    red_richness = np.clip(small_rgb[..., 0] - 0.5 * (small_rgb[..., 1] + small_rgb[..., 2]), 0.0, 255.0)
    yy_s, xx_s = np.mgrid[0:rows, 0:COLS].astype(np.float32)
    in_face_region = (yy_s >= rows * 0.12) & (yy_s <= rows * 0.52) & (xx_s >= COLS * 0.38) & (xx_s <= COLS * 0.68)

    small_g_rich = np.where(
        in_face_region,
        small_g,
        np.maximum(small_g, small_g * 0.6 + red_richness * 1.25)
    )

    lo, hi = np.percentile(small_g_rich, 14), np.percentile(small_g_rich, 99.8)
    col_lo = np.percentile(small_rgb, 6)
    col_hi = max(float(np.percentile(small_rgb, 99.5)), col_lo + 1.0)

    norm_g = np.clip((small_g_rich - lo) / max(hi - lo, 1.0), 0.0, 1.0)
    norm_g = norm_g * norm_g * (3.0 - 2.0 * norm_g)
    norm_g = np.where(in_face_region, np.power(norm_g, 1.22) * 0.92, np.power(norm_g, 0.86))

    norm_rgb = np.clip((small_rgb - col_lo) / (col_hi - col_lo), 0.0, 1.0)
    norm_rgb = np.power(norm_rgb, 0.84)

    # Nose & face high-pass detail
    face_blur = cv2.GaussianBlur(norm_g, (0, 0), 2.8)
    face_detail = norm_g - face_blur
    nose_zone = (yy_s >= rows * 0.25) & (yy_s <= rows * 0.42) & (xx_s >= COLS * 0.46) & (xx_s <= COLS * 0.62)
    norm_g = np.where(nose_zone, np.clip(norm_g + face_detail * 1.65, 0.0, 1.0), norm_g)

    # Rich crimson lips
    r_f, g_f, b_f = norm_rgb[..., 0], norm_rgb[..., 1], norm_rgb[..., 2]
    lip_zone = (yy_s >= rows * 0.36) & (yy_s <= rows * 0.50) & (xx_s >= COLS * 0.45) & (xx_s <= COLS * 0.63)
    is_lip = lip_zone & ((r_f - g_f) > 0.14) & ((r_f - b_f) > 0.16)
    norm_g = np.where(is_lip, np.clip(norm_g * 0.66 + face_detail * 1.2, 0.12, 0.72), norm_g)
    norm_rgb = np.where(
        is_lip[..., None],
        np.stack([np.clip(r_f * 1.25, 0.0, 1.0), g_f * 0.55, b_f * 0.60], axis=-1),
        norm_rgb
    )

    # Lift both shoulders & saree folds
    both_shoulders = (yy_s > rows * 0.50) & (xx_s > COLS * 0.08) & (xx_s < COLS * 0.92) & (norm_g > 0.015)
    norm_g = np.where(both_shoulders, np.clip(np.power(norm_g, 0.68) * 1.22, 0.0, 1.0), norm_g)
    norm_rgb = np.where(both_shoulders[..., None], np.clip(np.power(norm_rgb, 0.72) * 1.22, 0.0, 1.0), norm_rgb)

    # Boost vivid crimson saree & molten gold jewelry/embroidery (keep face skin natural!)
    r_ch, g_ch, b_ch = norm_rgb[..., 0], norm_rgb[..., 1], norm_rgb[..., 2]
    is_earring = (yy_s > rows * 0.34) & ((xx_s < COLS * 0.44) | (xx_s > COLS * 0.64))
    is_gold = ((yy_s > rows * 0.56) | is_earring) & (~in_face_region) & (r_ch > 0.32) & (g_ch > 0.20) & ((r_ch - b_ch) > 0.12)
    is_crimson = (yy_s > rows * 0.50) & (~in_face_region) & ((r_ch - g_ch) > 0.12) & (~is_gold)

    norm_g = np.where(is_gold, np.clip(norm_g * 1.28 + 0.08, 0.0, 1.0), norm_g)
    norm_rgb = np.where(
        is_gold[..., None],
        np.stack([np.clip(r_ch * 1.28, 0.0, 1.0), np.clip(g_ch * 1.18, 0.0, 1.0), b_ch * 0.65], axis=-1),
        norm_rgb
    )
    norm_rgb = np.where(
        is_crimson[..., None],
        np.stack([np.clip(r_ch * 1.35, 0.0, 1.0), g_ch * 0.62, b_ch * 0.68], axis=-1),
        norm_rgb
    )

    # Clean stray upper-right background dots
    stray_bg = (xx_s > COLS * 0.78) & (yy_s < rows * 0.52) & (norm_g < 0.08)
    norm_g = np.where(stray_bg, 0.0, norm_g)
    norm_rgb = np.where(stray_bg[..., None], 0.0, norm_rgb)

    # Eye clarity
    for (cy, cx, ry, rx) in (LEFT_EYE, RIGHT_EYE):
        d2 = ((yy_s - cy) / (ry * 1.15)) ** 2 + ((xx_s - cx) / (rx * 1.15)) ** 2
        w_eye = np.exp(-d2 * 1.4)
        boosted = np.clip((norm_g - 0.18) * 1.28, 0.0, 1.0)
        norm_g = (1.0 - w_eye) * norm_g + w_eye * boosted

    # Jawline & face-cut sculpting
    grad_y = cv2.Sobel(norm_g, cv2.CV_32F, 0, 1, ksize=3)
    grad_x = cv2.Sobel(norm_g, cv2.CV_32F, 1, 0, ksize=3)
    edge_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    jaw_zone = (yy_s >= rows * 0.36) & (yy_s <= rows * 0.60) & (xx_s >= COLS * 0.38) & (xx_s <= COLS * 0.72)
    under_jaw_shadow = jaw_zone & (grad_y < -0.05) & (norm_g < 0.72)
    norm_g = np.where(under_jaw_shadow, np.clip(norm_g * 0.72, 0.0, 1.0), norm_g)
    face_rim = jaw_zone & (edge_mag > 0.10) & (norm_g >= 0.48)
    norm_g = np.where(face_rim, np.clip(norm_g * 1.10, 0.0, 1.0), norm_g)

    return norm_g.astype(np.float32), norm_rgb.astype(np.float32), rows, is_gold


def build_blur_levels(norm_g, norm_rgb):
    sigmas = [20.0, 12.0, 7.0, 3.8, 1.8, 0.7, 0.0]
    g_levels, rgb_levels = [], []
    for s in sigmas:
        if s == 0.0:
            g_levels.append(norm_g)
            rgb_levels.append(norm_rgb)
        else:
            gb = cv2.GaussianBlur(norm_g, (0, 0), sigmaX=s, sigmaY=s * 0.6)
            rb = cv2.GaussianBlur(norm_rgb, (0, 0), sigmaX=s, sigmaY=s * 0.6)
            g_levels.append(np.clip(gb * 1.05, 0.0, 1.0).astype(np.float32))
            rgb_levels.append(np.clip(rb * 1.05, 0.0, 1.0).astype(np.float32))
    return g_levels, rgb_levels


def build_hair_wisps(norm_g, norm_rgb, rows, cols):
    rng = np.random.default_rng(2026)
    g_out = norm_g.copy()
    rgb_out = norm_rgb.copy()

    for r in range(6, min(rows - 8, 56)):
        for c in range(40, cols - 18):
            in_face = ((r - 27) / 14.0) ** 2 + ((c - 118) / 22.0) ** 2 < 1.0
            if in_face:
                continue
            if g_out[r, c] < 0.04 and (c < 100 or (c > 138 and r < 34)):
                nbr = norm_g[max(0, r - 2):min(rows, r + 3), max(0, c - 4):min(cols, c + 5)].max()
                if 0.06 < nbr < 0.45 and rng.random() < 0.16:
                    val = float(rng.uniform(0.10, 0.24))
                    g_out[r, c] = val
                    rgb_out[r, c] = [val * 0.95, val * 0.82, val * 0.78]

    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    face_dist = ((yy - 28.0) / 13.5) ** 2 + ((xx - 118.0) / 21.0) ** 2
    hair_region = (face_dist > 1.05) & (yy < 54.0) & (g_out > 0.0) & (g_out < 0.40)
    return g_out, rgb_out, hair_region


def blink_amount(t):
    if t < INTRO_SEC + 1.0:
        return 0.0
    schedule = [1.5, 7.4, 12.8, 19.6, 25.5, 32.1]
    period = 36.0
    t_mod = (t - INTRO_SEC) % period
    for start in schedule:
        dt = t_mod - start
        if 0.0 <= dt <= 0.78:
            if dt < 0.24:
                return 0.5 - 0.5 * math.cos(math.pi * (dt / 0.24))
            elif dt < 0.36:
                return 1.0
            else:
                return 0.5 + 0.5 * math.cos(math.pi * ((dt - 0.36) / 0.42))
    return 0.0


def main():
    pygame.init()
    norm_g, norm_rgb, rows, is_gold = load_portrait(IMAGE_PATH)
    norm_g, norm_rgb, hair_region = build_hair_wisps(norm_g, norm_rgb, rows, COLS)
    g_levels, rgb_levels = build_blur_levels(norm_g, norm_rgb)
    n_levels = len(g_levels)

    font = pygame.font.SysFont("menlo,consolas,dejavusansmono", FONT_SIZE)
    story_font = pygame.font.SysFont("georgia,timesnewroman,serif", 15, italic=True)
    cw, ch = font.size("M")[0], font.get_linesize()
    win_w, win_h = COLS * cw, rows * ch

    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("Her Portrait")

    rng = np.random.default_rng(42)
    sparkle_mask = (norm_g > 0.70) | is_gold
    sparkle_phase = rng.random((rows, COLS)).astype(np.float32) * (2.0 * math.pi)
    sparkle_speed = 1.6 + rng.random((rows, COLS)).astype(np.float32) * 2.4

    # Floating golden stardust particles
    n_dust = 42
    dust_x = rng.uniform(0, win_w, n_dust)
    dust_y = rng.uniform(0, win_h, n_dust)
    dust_vy = rng.uniform(-14.0, -5.0, n_dust)
    dust_vx = rng.uniform(-4.0, 4.0, n_dust)
    dust_phase = rng.uniform(0, 2 * math.pi, n_dust)
    dust_chars = rng.choice([".", "*", "+", "'"], size=n_dust)

    yy, xx = np.mgrid[0:rows, 0:COLS].astype(np.float32)
    yy_norm = yy / max(rows - 1, 1)
    xx_norm = xx / max(COLS - 1, 1)

    eye_masks = []
    for (cy, cx, ry, rx) in (LEFT_EYE, RIGHT_EYE):
        d_ell = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
        inside = d_ell <= 1.0
        r_skin = max(0, int(cy - ry - 1))
        c_skin = int(cx)
        skin_g = float(np.median(norm_g[r_skin:r_skin + 2, c_skin - 2:c_skin + 3]))
        skin_rgb = np.median(norm_rgb[r_skin:r_skin + 2, c_skin - 2:c_skin + 3], axis=(0, 1))
        x_rel = (xx - cx) / rx
        curve_offset = 0.35 * (x_rel ** 2) * ry
        eye_masks.append((inside, cy - ry, cy + ry, curve_offset, skin_g, skin_rgb))

    glyph_cache = {}
    def get_glyph(ch_idx, col_tuple):
        key = (ch_idx, col_tuple)
        g = glyph_cache.get(key)
        if g is None:
            g = font.render(RAMP[ch_idx], True, col_tuple)
            glyph_cache[key] = g
        return g

    paused = False
    fullscreen = False
    show_story = True
    mode_idx = 0
    clock = pygame.time.Clock()
    elapsed_ms = 0
    last_tick = pygame.time.get_ticks()
    running = True

    while running:
        now = pygame.time.get_ticks()
        dt = now - last_tick
        last_tick = now
        if not paused:
            elapsed_ms += dt

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    elapsed_ms = 0
                elif e.key == pygame.K_c:
                    mode_idx = (mode_idx + 1) % len(COLOR_MODES)
                    glyph_cache.clear()
                elif e.key == pygame.K_s:
                    show_story = not show_story
                elif e.key == pygame.K_f:
                    fullscreen = not fullscreen
                    flags = (pygame.FULLSCREEN | pygame.SCALED) if fullscreen else 0
                    screen = pygame.display.set_mode((win_w, win_h), flags)

        t = elapsed_ms / 1000.0
        dt_s = dt / 1000.0

        if t < INTRO_SEC:
            p = t / INTRO_SEC
            p_ease = p * p * (3.0 - 2.0 * p)
            fade_in = min(1.0, p / 0.25)
            pos = p_ease * (n_levels - 1)
            idx0 = min(int(pos), n_levels - 1)
            idx1 = min(idx0 + 1, n_levels - 1)
            alpha = pos - idx0
            g_base = ((1.0 - alpha) * g_levels[idx0] + alpha * g_levels[idx1]) * fade_in
            rgb_base = ((1.0 - alpha) * rgb_levels[idx0] + alpha * rgb_levels[idx1]) * fade_in
        else:
            g_base = norm_g
            rgb_base = norm_rgb

        # Gentle golden spotlight sweep + breathing wave + jewelry sparkle
        spot_x = 0.5 + 0.35 * math.sin(t * 0.45)
        spot_y = 0.42 + 0.18 * math.cos(t * 0.35)
        spotlight = 1.0 + 0.12 * np.exp(-(((xx_norm - spot_x) ** 2 + (yy_norm - spot_y) ** 2) / 0.14))
        breath = 1.0 + 0.03 * np.sin(t * 0.9 - yy_norm * 2.8 + xx_norm * 1.1)
        twinkle = 1.0 + 0.22 * np.sin(t * sparkle_speed + sparkle_phase) * sparkle_mask

        g_live = np.clip(g_base * breath * spotlight * twinkle, 0.0, 1.0)
        rgb_live = np.clip(rgb_base * breath[..., None] * spotlight[..., None] * twinkle[..., None], 0.0, 1.0)

        if t >= INTRO_SEC * 0.7:
            sway = (np.sin(t * 1.1 + yy * 0.28) * 1.0).astype(np.int32)
            shifted_g = np.roll(g_live, 1, axis=1)
            shifted_g_back = np.roll(g_live, -1, axis=1)
            g_live = np.where(hair_region & (sway > 0), 0.55 * g_live + 0.45 * shifted_g, g_live)
            g_live = np.where(hair_region & (sway < 0), 0.55 * g_live + 0.45 * shifted_g_back, g_live)

        b = blink_amount(t)
        if b > 0.02:
            for (inside, top_y, bot_y, curve_offset, skin_g, skin_rgb) in eye_masks:
                lid_y = top_y + b * (bot_y - top_y) - curve_offset * (1.0 - 0.5 * b)
                covered = inside & (yy <= lid_y)
                lash_arc = inside & (np.abs(yy - lid_y) < 0.55)
                lid_shade = np.clip(0.55 + 0.35 * (1.0 - (lid_y - yy) / max(bot_y - top_y, 1.0)), 0.45, 0.85)
                g_live = np.where(covered, skin_g * lid_shade, g_live)
                rgb_live = np.where(covered[..., None], skin_rgb * lid_shade[..., None], rgb_live)
                g_live = np.where(lash_arc, 0.14, g_live)
                rgb_live = np.where(lash_arc[..., None], skin_rgb * 0.25, rgb_live)

        _, sat, tint, vib = COLOR_MODES[mode_idx]
        tint_arr = np.array(tint, dtype=np.float32) / 255.0
        rgb_vivid = boost_vibrance(rgb_live, vib)

        char_idx = np.clip((g_live * (len(RAMP) - 1)).astype(np.int32), 0, len(RAMP) - 1)
        if sat > 0.0:
            col_f = ((1.0 - sat) * (g_live[..., None] * tint_arr) + sat * rgb_vivid) * 255.0
        else:
            col_f = (g_live[..., None] * tint_arr) * 255.0
        quant_col = (np.clip(col_f, 0, 255).astype(np.uint8) // 16) * 16

        screen.fill(BG)
        ys, xs = np.nonzero(char_idx > 0)
        c_list = char_idx[ys, xs].tolist()
        r_list = quant_col[ys, xs, 0].tolist()
        g_list = quant_col[ys, xs, 1].tolist()
        b_list = quant_col[ys, xs, 2].tolist()
        x_px = (xs * cw).tolist()
        y_px = (ys * ch).tolist()

        for k, rv, gv, bv, px, py in zip(c_list, r_list, g_list, b_list, x_px, y_px):
            screen.blit(get_glyph(k, (rv, gv, bv)), (px, py))

        # Floating golden stardust particles
        if not paused:
            dust_x = (dust_x + dust_vx * dt_s) % win_w
            dust_y = (dust_y + dust_vy * dt_s) % win_h
        for i in range(n_dust):
            glow = int(90 + 110 * (0.5 + 0.5 * math.sin(t * 2.2 + dust_phase[i])))
            d_surf = font.render(str(dust_chars[i]), True, (glow, int(glow * 0.78), int(glow * 0.35)))
            screen.blit(d_surf, (int(dust_x[i]), int(dust_y[i])))

        # Subtle storyline caption beats (toggle with S)
        if show_story:
            for s_t, e_t, line in STORY_BEATS:
                if s_t <= t <= e_t:
                    fade = min(1.0, (t - s_t) / 1.2, (e_t - t) / 1.2)
                    c_val = int(215 * fade)
                    txt = story_font.render(line, True, (c_val, int(c_val * 0.88), int(c_val * 0.72)))
                    screen.blit(txt, (24, win_h - 32))
                    break

        pygame.display.flip()
        clock.tick(RENDER_FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
