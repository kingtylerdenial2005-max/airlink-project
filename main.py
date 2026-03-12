import cv2
import mediapipe as mp
import numpy as np
from pusher import Pusher
import base64
import requests
import time
import threading
import math

# ── CONFIG ──────────────────────────────────────────────
pusher_client = Pusher(
    app_id='2115144',

    key='c584164b9037922da69a',
    secret='204e3dde6c248af9f9f8',
    cluster='ap2',
    ssl=True
)
IMGBB_API_KEY = "116dae06114f5689298e064d85d53179"

# ── MEDIAPIPE ────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(max_num_hands=1,
                          min_detection_confidence=0.65,
                          min_tracking_confidence=0.55)

# ── CAMERA ───────────────────────────────────────────────
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS,          30)
cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
time.sleep(1.5)

if not cap.isOpened():
    print("❌ Camera failed"); exit()

# ── STATE ────────────────────────────────────────────────
captured_img        = None
is_ready            = False
anim_active         = False
anim_start          = 0
ANIM_DUR            = 0.7
capture_anim_active = False
capture_anim_start  = 0
CAPTURE_ANIM_DUR    = 1.0

# ── FIST-OPEN GESTURE STATE ──────────────────────────────
# idle → fist_held (hold fist for FIST_HOLD_FRAMES) → waiting_open (open hand triggers send)
gesture_state      = 'idle'   # 'idle' | 'fist_held' | 'waiting_open'
fist_held_frames   = 0
FIST_HOLD_FRAMES   = 8        # frames fist must be held (~0.25s at 30fps)
gesture_cooldown   = False
gesture_cd_start   = 0
GESTURE_CD         = 2.0

TIPS = [8, 12, 16, 20]
MIDS = [6, 10, 14, 18]

# ── COLORS ───────────────────────────────────────────────
HUD_COLOR     = (0, 220, 255)
HUD_COLOR_DIM = (0, 120, 140)
WHITE         = (255, 255, 255)
GOLD_COLOR    = (0, 200, 255)


# ═══════════════════════════════════════════════════════════
#  UPLOAD
# ═══════════════════════════════════════════════════════════
def upload_and_send(img):
    t0 = time.time()
    h, w = img.shape[:2]
    if w > 960:
        scale = 960 / w
        img = cv2.resize(img, (960, int(h * scale)), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        print("❌ Encode failed"); return

    b64 = base64.b64encode(buf).decode('utf-8')
    print(f"📦 Payload: {len(b64)//1024} KB")

    for attempt in range(1, 4):
        try:
            sess = requests.Session()
            sess.headers.update({'Connection': 'close'})
            r = sess.post(
                "https://api.imgbb.com/1/upload",
                data={"key": IMGBB_API_KEY, "image": b64},
                timeout=18
            )
            if r.status_code == 200:
                url = r.json()['data']['url']
                pusher_client.trigger('airlink-channel', 'teleport', {'url': url})
                print(f"✅ SENT in {time.time()-t0:.2f}s → {url}")
                return
            else:
                print(f"⚠ HTTP {r.status_code} attempt {attempt}")
        except Exception as e:
            print(f"⚠ Attempt {attempt} error: {e}")
        if attempt < 3:
            time.sleep(attempt * 0.8)

    print("❌ All attempts failed")


# ═══════════════════════════════════════════════════════════
#  CAPTURE ANIMATION (Iron Man HUD shutter)
# ═══════════════════════════════════════════════════════════
def draw_capture_anim(frame, prog):
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    out = frame.copy()

    # White flash
    if prog < 0.18:
        alpha = (1.0 - prog / 0.18) ** 0.5
        white_layer = np.full_like(frame, 255)
        cv2.addWeighted(out, 1 - alpha * 0.92, white_layer, alpha * 0.92, 0, out)

    # Vignette pulse
    vign = np.zeros((h, w), dtype=np.float32)
    for y in range(h):
        for x in range(0, w, 4):
            dx = (x - cx) / (w * 0.6)
            dy = (y - cy) / (h * 0.6)
            d = math.sqrt(dx*dx + dy*dy)
            vign[y, x:x+4] = min(1.0, d * 1.2)
    vign_pulse = 0.55 + 0.45 * math.sin(prog * math.pi)
    vign_layer = np.stack([vign * vign_pulse * 180] * 3, axis=2).astype(np.uint8)
    out = cv2.subtract(out, vign_layer)

    # Corner brackets snap inward
    if prog > 0.08:
        p    = min(1.0, (prog - 0.08) / 0.35)
        ease = 1.0 - (1.0 - p) ** 3
        margin = int(20 + (1 - ease) * 80)
        blen, bthick = 40, 2
        alpha_b = min(1.0, p * 2)
        brackets = out.copy()
        for (bx, by), (dx, dy) in zip(
            [(margin, margin), (w-margin, margin), (margin, h-margin), (w-margin, h-margin)],
            [(1,1), (-1,1), (1,-1), (-1,-1)]
        ):
            cv2.line(brackets, (bx, by), (bx + dx*blen, by), HUD_COLOR, bthick, cv2.LINE_AA)
            cv2.line(brackets, (bx, by), (bx, by + dy*blen), HUD_COLOR, bthick, cv2.LINE_AA)
            cv2.circle(brackets, (bx, by), 3, HUD_COLOR, -1)
        cv2.addWeighted(out, 1 - alpha_b * 0.85, brackets, alpha_b * 0.85, 0, out)

    # Expanding reticle
    if prog > 0.25:
        p    = min(1.0, (prog - 0.25) / 0.4)
        ease = 1.0 - (1.0 - p) ** 2
        max_r = int(min(w, h) * 0.38)
        r = int(ease * max_r)
        alpha_r = min(1.0, p * 1.5) * (1 - max(0, (prog - 0.75) / 0.25))
        if r > 0 and alpha_r > 0:
            reticle = out.copy()
            cv2.circle(reticle, (cx, cy), r, HUD_COLOR, 1, cv2.LINE_AA)
            cv2.circle(reticle, (cx, cy), r + 4, HUD_COLOR_DIM, 1, cv2.LINE_AA)
            for angle in range(0, 360, 30):
                rad = math.radians(angle)
                x1 = int(cx + (r-6) * math.cos(rad))
                y1 = int(cy + (r-6) * math.sin(rad))
                x2 = int(cx + (r+2) * math.cos(rad))
                y2 = int(cy + (r+2) * math.sin(rad))
                cv2.line(reticle, (x1, y1), (x2, y2), HUD_COLOR, 1, cv2.LINE_AA)
            clen = 12
            cv2.line(reticle, (cx-clen, cy), (cx+clen, cy), HUD_COLOR, 1, cv2.LINE_AA)
            cv2.line(reticle, (cx, cy-clen), (cx, cy+clen), HUD_COLOR, 1, cv2.LINE_AA)
            cv2.addWeighted(out, 1 - alpha_r * 0.9, reticle, alpha_r * 0.9, 0, out)

    # Scan sweep
    if 0.35 < prog < 0.78:
        p = (prog - 0.35) / 0.43
        sy = int(p * h)
        fade_out = 1.0 - max(0, (prog - 0.65) / 0.13)
        for offset, a_line in [(-3,0.15),(-2,0.3),(-1,0.55),(0,1.0),(1,0.55),(2,0.3),(3,0.15)]:
            yy = max(0, min(h-1, sy+offset))
            scan_l = out.copy()
            cv2.line(scan_l, (0, yy), (w, yy), HUD_COLOR, 1)
            cv2.addWeighted(out, 1 - a_line * fade_out * 0.7, scan_l, a_line * fade_out * 0.7, 0, out)

    # "CAPTURED" text
    if prog > 0.60:
        a   = min(1.0, (prog - 0.60) / 0.20)
        txt = "CAPTURED"
        fs, fw = 1.8, 3
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, fw)
        tx, ty = (w-tw)//2, (h+th)//2
        glow = out.copy()
        for blur_size, g_alpha in [(15,0.3),(9,0.45),(5,0.6)]:
            gl = out.copy()
            cv2.putText(gl, txt, (tx,ty), cv2.FONT_HERSHEY_SIMPLEX, fs, HUD_COLOR, fw+blur_size//3, cv2.LINE_AA)
            cv2.addWeighted(glow, 1-g_alpha*a, gl, g_alpha*a, 0, glow)
        cv2.putText(glow, txt, (tx,ty), cv2.FONT_HERSHEY_SIMPLEX, fs, WHITE, fw, cv2.LINE_AA)
        cv2.addWeighted(out, 1-a*0.95, glow, a*0.95, 0, out)

    # Top data bar
    if prog > 0.15:
        a = min(1.0, (prog-0.15)/0.2)
        bar = out.copy()
        cv2.rectangle(bar, (0,0), (w,26), (0,0,0), -1)
        cv2.putText(bar, f"SYS:CAPTURE  RES:{w}x{h}  STATUS:LOCKED",
                    (8,18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_COLOR, 1, cv2.LINE_AA)
        cv2.addWeighted(out, 1-a*0.88, bar, a*0.88, 0, out)

    return out


# ═══════════════════════════════════════════════════════════
#  TRANSMIT ANIMATION
# ═══════════════════════════════════════════════════════════
def draw_anim(frame, prog):
    h, w = frame.shape[:2]
    out = frame.copy()

    if prog < 0.35:
        alpha = 1.0 - prog / 0.35
        white = np.full_like(frame, 255)
        cv2.addWeighted(frame, 1 - alpha * 0.5, white, alpha * 0.5, 0, out)

    if prog > 0.2:
        p = (prog - 0.2) / 0.8
        y = int(p * h)
        for offset in [-2, -1, 0, 1, 2]:
            yy = max(0, min(h-1, y+offset))
            cv2.line(out, (0, yy), (w, yy), HUD_COLOR, 1)

    if prog > 0.15:
        a = min(1.0, (prog - 0.15) / 0.25)
        txt = "TRANSMITTED"
        fs, fw = 1.6, 3
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, fw)
        tx, ty = (w-tw)//2, (h+th)//2
        ov = out.copy()
        cv2.putText(ov, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, HUD_COLOR, fw, cv2.LINE_AA)
        cv2.addWeighted(out, 1-a*0.95, ov, a*0.95, 0, out)

    return out


# ═══════════════════════════════════════════════════════════
#  GESTURE HELPERS
# ═══════════════════════════════════════════════════════════
def count_curled(lm):
    return sum(1 for t, m in zip(TIPS, MIDS) if lm[t].y > lm[m].y)


def draw_static_hud(display, h, w):
    margin, blen = 12, 28
    for (bx, by), (dx, dy) in zip(
        [(margin,margin),(w-margin,margin),(margin,h-margin),(w-margin,h-margin)],
        [(1,1),(-1,1),(1,-1),(-1,-1)]
    ):
        cv2.line(display, (bx,by), (bx+dx*blen,by), HUD_COLOR_DIM, 1, cv2.LINE_AA)
        cv2.line(display, (bx,by), (bx,by+dy*blen), HUD_COLOR_DIM, 1, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════
#  FIST METER OVERLAY
# ═══════════════════════════════════════════════════════════
def draw_fist_meter(display, h, w, pct, state):
    bar_w = 180
    bar_h = 6
    bx    = (w - bar_w) // 2
    by    = h - 50

    # Background track
    cv2.rectangle(display, (bx, by), (bx+bar_w, by+bar_h), (30, 30, 30), -1)

    # Fill
    fill = int(pct * bar_w)
    if fill > 0:
        color = (0, 255, 160) if state == 'waiting_open' else HUD_COLOR
        cv2.rectangle(display, (bx, by), (bx+fill, by+bar_h), color, -1)

    # Border
    cv2.rectangle(display, (bx, by), (bx+bar_w, by+bar_h), HUD_COLOR_DIM, 1)

    # Label
    if state == 'idle':
        label = "MAKE A FIST"
    elif state == 'fist_held':
        label = "HOLDING..."
    else:
        label = "NOW OPEN YOUR HAND!"

    color = (0, 255, 160) if state == 'waiting_open' else HUD_COLOR
    (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    lx = (w - lw) // 2
    cv2.putText(display, label, (lx, by - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════
print("═" * 40)
print("  AIRLINK VISION — READY")
print("  SPACE = capture | Q = quit")
print("  ✊ Hold fist → 🖐 Open hand = SEND")
print("═" * 40)

while True:
    ok, frame = cap.read()
    if not ok or frame is None:
        continue

    frame   = cv2.flip(frame, 1)
    display = frame.copy()
    now     = time.time()
    h, w    = frame.shape[:2]

    # Cooldown reset
    if gesture_cooldown and now - gesture_cd_start > GESTURE_CD:
        gesture_cooldown = False
        gesture_state    = 'idle'
        fist_held_frames = 0

    # ── HAND DETECTION ────────────────────────────────────
    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.multi_hand_landmarks and is_ready and not gesture_cooldown:
        lm     = results.multi_hand_landmarks[0].landmark
        curled = count_curled(lm)
        is_fist_now = curled >= 4
        is_open_now = curled <= 0   # all 4 fingers open

        if gesture_state == 'idle':
            if is_fist_now:
                fist_held_frames += 1
                if fist_held_frames >= FIST_HOLD_FRAMES:
                    gesture_state = 'waiting_open'
                    print("✊ Fist held — now open your hand to send!")
            else:
                fist_held_frames = max(0, fist_held_frames - 1)

        elif gesture_state == 'waiting_open':
            if is_open_now:
                # 🚀 TRIGGER SEND
                print("🖐 Hand opened → TRANSMITTING!")
                gesture_state    = 'idle'
                fist_held_frames = 0
                gesture_cooldown = True
                gesture_cd_start = now
                is_ready         = False
                anim_active      = True
                anim_start       = now

                if captured_img is not None:
                    threading.Thread(
                        target=upload_and_send,
                        args=(captured_img.copy(),),
                        daemon=True
                    ).start()

    elif not results.multi_hand_landmarks:
        # No hand — decay fist hold
        if gesture_state == 'fist_held':
            fist_held_frames = max(0, fist_held_frames - 2)
            if fist_held_frames == 0:
                gesture_state = 'idle'

    # ── HUD ───────────────────────────────────────────────
    draw_static_hud(display, h, w)

    # ── CAPTURE ANIMATION ─────────────────────────────────
    if capture_anim_active:
        cp = min((now - capture_anim_start) / CAPTURE_ANIM_DUR, 1.0)
        display = draw_capture_anim(display, cp)
        if cp >= 1.0:
            capture_anim_active = False

    # ── TRANSMIT ANIMATION ────────────────────────────────
    elif anim_active:
        prog = min((now - anim_start) / ANIM_DUR, 1.0)
        display = draw_anim(display, prog)
        if prog >= 1.0:
            anim_active = False

    # ── THUMBNAIL ─────────────────────────────────────────
    if is_ready and captured_img is not None and not capture_anim_active:
        thumb = cv2.resize(captured_img, (140, 105))
        display[10:115, 10:150] = thumb
        cv2.rectangle(display, (10,10), (150,115), HUD_COLOR, 1)
        cv2.putText(display, "CLOSE FIST TO SEND",
                    (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.45, HUD_COLOR, 1, cv2.LINE_AA)

    # ── FIST METER (shown when photo is ready) ────────────
    if is_ready and not capture_anim_active and not anim_active:
        pct = fist_held_frames / FIST_HOLD_FRAMES
        draw_fist_meter(display, h, w, min(pct, 1.0), gesture_state)

    # ── STATUS ────────────────────────────────────────────
    if capture_anim_active:
        state_str, col = "CAPTURING...", WHITE
    elif is_ready and gesture_state == 'waiting_open':
        state_str, col = "OPEN HAND!", (0, 255, 160)
    elif is_ready:
        state_str, col = "ARMED", HUD_COLOR
    elif anim_active:
        state_str, col = "TRANSMITTING...", (0, 200, 100)
    else:
        state_str, col = "STANDBY", (80, 80, 80)

    cv2.putText(display, state_str, (w-200, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)

    # ── HAND TRACKING DOT ────────────────────────────────
    if results.multi_hand_landmarks:
        lm  = results.multi_hand_landmarks[0].landmark
        px  = int((1 - lm[9].x) * w)
        py  = int(lm[9].y * h)
        dot_col = (0, 255, 160) if gesture_state == 'waiting_open' else HUD_COLOR
        cv2.circle(display, (px, py), 8,  dot_col, -1)
        cv2.circle(display, (px, py), 14, dot_col, 1)
        cv2.circle(display, (px, py), 20, HUD_COLOR_DIM, 1)

    cv2.imshow("AirLink Vision", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(' '):
        captured_img        = frame.copy()
        is_ready            = True
        gesture_state       = 'idle'
        fist_held_frames    = 0
        capture_anim_active = True
        capture_anim_start  = now
        print("📸 Captured — make a fist then open to transmit")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()