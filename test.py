"""
Run this FIRST to diagnose the exact problem.
Usage: python3 test_vision.py
"""
import cv2, base64, os, sys

print("\n" + "="*50)
print("  BLIND ASSISTANT — VISION DIAGNOSTIC TEST")
print("="*50)

# ── Step 1: Check API key ─────────────────────────────
key = os.environ.get("ANTHROPIC_API_KEY", "")

# Also check server.py for hardcoded key
try:
    with open("server.py") as f:
        content = f.read()
    import re
    m = re.search(r'HARDCODED_KEY\s*=\s*["\']([^"\']+)["\']', content)
    if m and m.group(1) and m.group(1) != "sk-ant-paste-your-key-here":
        key = m.group(1)
        print(f"✅ Found key in server.py: {key[:20]}...")
    elif key:
        print(f"✅ Found key in environment: {key[:20]}...")
    else:
        print("❌ NO API KEY FOUND!")
        print("   Open server.py and set HARDCODED_KEY = 'sk-ant-your-key'")
        sys.exit(1)
except FileNotFoundError:
    if not key:
        print("❌ NO API KEY FOUND!")
        sys.exit(1)

# ── Step 2: Check camera ──────────────────────────────
print("\n🔄 Testing camera...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not found! Check webcam connection.")
    sys.exit(1)

ret, frame = cap.read()
cap.release()

if not ret or frame is None:
    print("❌ Camera opened but cannot read frames!")
    sys.exit(1)

h, w = frame.shape[:2]
print(f"✅ Camera works! Frame size: {w}x{h}")

# ── Step 3: Test JPEG encoding at different qualities ─
print("\n🔄 Testing image encoding...")
for quality in [95, 85, 75, 60, 40]:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    img_bytes = buf.tobytes()
    size_kb = len(img_bytes) / 1024
    b64 = base64.standard_b64encode(img_bytes).decode("utf-8")
    print(f"   Quality {quality}: {size_kb:.1f} KB → base64 {len(b64)//1024} KB")

# Use quality 85 for the test
_, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
img_bytes = buf.tobytes()
size_kb = len(img_bytes) / 1024
b64 = base64.standard_b64encode(img_bytes).decode("utf-8")
print(f"\n✅ Using quality 85: {size_kb:.1f} KB")

# ── Step 4: Test Claude Vision API ───────────────────
print("\n🔄 Testing Claude Vision API...")
try:
    import anthropic
    client = anthropic.Anthropic(api_key=key)

    # Try with a very simple prompt first
    print("   Sending image to Claude...")
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=100,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": b64,
                    }
                },
                {
                    "type": "text",
                    "text": "What do you see in this image? One sentence only."
                }
            ]
        }]
    )
    answer = msg.content[0].text.strip()
    print(f"\n✅ Claude Vision WORKS!")
    print(f"   Claude says: {answer}")
    print("\n🎉 Everything is working! Run: python3 server.py")

except anthropic.AuthenticationError:
    print("❌ API KEY IS INVALID!")
    print("   Get a new key at: https://console.anthropic.com")

except anthropic.PermissionDeniedError:
    print("❌ API KEY HAS NO PERMISSION!")
    print("   Check your account at: https://console.anthropic.com")

except anthropic.BadRequestError as e:
    print(f"❌ BAD REQUEST ERROR: {e}")
    print("   The image format is being rejected by Claude.")
    print("   Trying PNG format instead...")

    # Try PNG
    _, buf_png = cv2.imencode(".png", frame)
    png_bytes = buf_png.tobytes()
    b64_png = base64.standard_b64encode(png_bytes).decode("utf-8")
    size_kb_png = len(png_bytes) / 1024
    print(f"   PNG size: {size_kb_png:.1f} KB")

    try:
        msg = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=100,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": b64_png,
                        }
                    },
                    {"type": "text", "text": "What do you see? One sentence."}
                ]
            }]
        )
        print(f"✅ PNG format WORKS! Claude says: {msg.content[0].text.strip()}")
        print("\n   Fix: Change image/jpeg to image/png in server.py")
        print("   Run this to fix:")
        print("   sed -i 's/image\\/jpeg/image\\/png/g' server.py")
        print("   sed -i 's/IMWRITE_JPEG_QUALITY, 75/IMWRITE_PNG_COMPRESSION, 3/g' server.py")
        print("   sed -i 's/.jpg/.png/g' server.py")
    except Exception as e2:
        print(f"❌ PNG also failed: {e2}")

except anthropic.RateLimitError:
    print("❌ RATE LIMIT — too many requests. Wait 1 minute and try again.")

except Exception as e:
    print(f"❌ UNEXPECTED ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()