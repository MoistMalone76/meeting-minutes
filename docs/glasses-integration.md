# Glasses integration notes

Verified 2026-12-16/17 against the "1376 eyewear" glasses
(MAC `XX:XX:XX:XX:XX:XX`) paired to the Xiaomi 17 Ultra.

## How the glasses connect

Full HCI snoop capture (Android developer option, mode FULL) while the
vendor app ran a demo, decoded with Wireshark:

- Classic Bluetooth only: **A2DP** (speaker), **HFP** (microphone / call
  audio over RFCOMM + SCO), **AVRCP**, **SDP**.
- **No BLE/GATT connection** was ever established - only LE advertising
  reports appeared. The "BLE + Opus" strings inside the vendor app are for
  other hardware paths, not this glasses model.
- Therefore the glasses behave as a standard Bluetooth headset, and
  recreating a proprietary BLE service is unnecessary for mic/speaker use.

## Using the glasses with our recorder

1. Pair in Android Settings -> Bluetooth -> "1376 eyewear".
2. Open the Meeting Minutes Recorder (the local PWA).
3. Pick "1376 eyewear" as Microphone (and it is used as speaker for
   playback automatically as the connected audio device).

Caveats:

- When the glasses act as a Bluetooth mic, Android switches to HFP
  (call mode): narrowband 8-16 kHz mono. Whisper resamples to 16 kHz, so
  it works, but a phone mic is noticeably better for room meetings.
- A2DP playback (speaker) is high quality and fine for TTS/minutes.
- The phone must stay connected over Bluetooth; the app itself is local.

## If a BLE control channel is ever needed

Re-run the capture with:

1. Developer options -> "Enable Bluetooth HCI snoop log" (FULL mode).
2. Open the vendor app and keep the glasses connected for a session.
3. `adb bugreport` and decode with `tshark` (ATT filter), as done before.

The previous capture had no GATT traffic, so there is nothing to
reverse-engineer until a session actually opens one.
