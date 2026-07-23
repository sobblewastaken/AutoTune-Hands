import sys
import math
import numpy as np
import pyaudio
import aubio
import jetson.inference
import jetson.utils
import cv2
import wave
import subprocess
import os

# Global variables for cross-thread sync
autotune_active = False

# ==========================================
# 1. STUDIO-GRADE AUDIO DESIGN WITH GAIN BOOST
# ==========================================
CHUNK = 2048  
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100

# CONFIGURATION CONTROLS: Tweak these to fit your room!
GAIN_MULTIPLIER = 3.5      # Boosts autotune volume (Increase this if still too quiet!)
NOISE_GATE_THRESHOLD = 0.015 # Blocks loud room background noise from triggering autotune

A_MAJOR_SCALE = [220.00, 246.94, 277.18, 293.66, 329.63, 369.99, 415.30, 440.00]

pitch_detector = aubio.pitch("mcomb", CHUNK * 2, CHUNK, RATE)
pitch_detector.set_unit("Hz")
pitch_detector.set_tolerance(0.5) 

fft_s = CHUNK * 2
half_chunk = CHUNK // 2
phase_cum = np.zeros(fft_s // 2 + 1)
last_phase = np.zeros(fft_s // 2 + 1)

audio_in_buffer = np.zeros(fft_s, dtype=np.float32)
audio_out_buffer = np.zeros(fft_s, dtype=np.float32)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WAVE_OUTPUT_FILENAME = os.path.join(BASE_DIR, "temp_audio.wav")
TEMP_VIDEO_FILENAME = os.path.join(BASE_DIR, "temp_video.mp4")
FINAL_OUTPUT_FILENAME = os.path.join(BASE_DIR, "output_record.mp4")

wave_file = wave.open(WAVE_OUTPUT_FILENAME, 'wb')
wave_file.setnchannels(CHANNELS)
wave_file.setsampwidth(2) 
wave_file.setframerate(RATE)

def apply_smooth_autotune(audio_data):
    global phase_cum, last_phase, audio_in_buffer, audio_out_buffer
    
    int_samples = np.frombuffer(audio_data, dtype=np.int16)
    float_samples = int_samples.astype(np.float32) / 32768.0
    
    # NOISE GATE: Calculate root-mean-square (RMS) volume of the current slice
    rms_volume = np.sqrt(np.mean(float_samples**2))
    if rms_volume < NOISE_GATE_THRESHOLD:
        # If it's just background noise, pass quiet data and don't autotune it
        return (int_samples * 0.1).astype(np.int16).tobytes()
    
    audio_in_buffer[:CHUNK] = audio_in_buffer[CHUNK:]
    audio_in_buffer[CHUNK:] = float_samples
    
    current_pitch = float(pitch_detector(audio_in_buffer[half_chunk:half_chunk+CHUNK]))
    
    if 80.0 < current_pitch < 800.0:
        closest_note = min(A_MAJOR_SCALE, key=lambda x: abs(x - current_pitch))
        shift_factor = closest_note / current_pitch
        
        if shift_factor > 1.5: shift_factor = 1.2
        if shift_factor < 0.5: shift_factor = 0.8
        
        window = np.hanning(fft_s)
        windowed_input = audio_in_buffer * window
        
        fft_data = np.fft.rfft(windowed_input, n=fft_s)
        magnitude = np.abs(fft_data)
        phase = np.angle(fft_data)
        
        # Formant Preservation Step
        envelope = cv2.GaussianBlur(magnitude.reshape(1, -1), (1, 51), 0).flatten()
        envelope = np.clip(envelope, 1e-6, None)
        flat_magnitude = magnitude / envelope
        
        phase_diff = phase - last_phase
        last_phase = phase.copy()
        
        shifted_flat_magnitude = np.zeros_like(flat_magnitude)
        shifted_phase_diff = np.zeros_like(phase_diff)
        
        for i in range(len(flat_magnitude)):
            new_idx = int(round(i * shift_factor))
            if new_idx < len(shifted_flat_magnitude):
                shifted_flat_magnitude[new_idx] = flat_magnitude[i]
                shifted_phase_diff[new_idx] = phase_diff[i] * shift_factor
                
        final_magnitude = shifted_flat_magnitude * envelope
        phase_cum += shifted_phase_diff
        new_fft = final_magnitude * np.exp(1j * phase_cum)
        
        inverse_output = np.fft.irfft(new_fft, n=fft_s) * window
        
        audio_out_buffer += inverse_output
        output_samples = audio_out_buffer[:CHUNK].copy()
        
        audio_out_buffer[:CHUNK] = audio_out_buffer[CHUNK:]
        audio_out_buffer[CHUNK:] = 0.0
        
        # FIX: Apply our Digital Pre-Amp Gain Multiplier to pump up the autotuned output volume
        boosted_samples = output_samples * GAIN_MULTIPLIER
        final_int_samples = np.clip(boosted_samples * 32768.0, -32768, 32767).astype(np.int16)
        return final_int_samples.tobytes()
        
    return audio_data

def pyaudio_callback(in_data, frame_count, time_info, status):
    global autotune_active
    out_data = apply_smooth_autotune(in_data) if autotune_active else in_data
    wave_file.writeframes(out_data)
    return (out_data, pyaudio.paContinue)

p = pyaudio.PyAudio()
audio_stream = p.open(
    format=FORMAT, channels=CHANNELS, rate=RATE,
    input=True, output=True, frames_per_buffer=CHUNK,
    stream_callback=pyaudio_callback
)

# ==========================================
# 2. VISION & JETSON INFERENCE CONFIGURATION
# ==========================================
print("[System] Loading TensorRT Hand Tracking engine onto GPU... Please wait...")
net = jetson.inference.poseNet(argv=["main.py", "--network=resnet18-hand"])

print("[System] Connecting to Logitech C270 USB webcam...")
camera = jetson.utils.videoSource("/dev/video0", options={'width': 640, 'height': 480, 'framerate': 30}) 
display = jetson.utils.videoOutput("webrtc://@:8554/output")

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter(TEMP_VIDEO_FILENAME, fourcc, 30.0, (640, 480))

def is_palm_open(pose):
    if len(pose) > 0:
        print(f"[DEBUG] Camera sees {len(pose)} hand(s) on screen.", end='\r')
        
    for obj in pose:
        wrist = next((k for k in obj.Keypoints if k.ID == 0), None)
        index_tip = next((k for k in obj.Keypoints if k.ID == 8), None) 
        middle_tip = next((k for k in obj.Keypoints if k.ID == 12), None) 
        
        if wrist and index_tip and middle_tip:
            dist_index = math.sqrt((index_tip.x - wrist.x)**2 + (index_tip.y - wrist.y)**2)
            dist_middle = math.sqrt((middle_tip.x - wrist.x)**2 + (middle_tip.y - wrist.y)**2)
            if dist_index > 65 and dist_middle > 65: 
                return True
    return False

# ==========================================
# 3. INTERLOCKED VIDEO LOOP
# ==========================================
print("\n🚀 Loud-Environment Studio Autotune Engine Active!")
print("Laptop Preview Link: http://192.168.137.241:8554")
print("Press Ctrl+C in this terminal window to stop processing and save your video.")

audio_stream.start_stream()
timeout_count = 0

try:
    while audio_stream.is_active():
        capture_result = camera.Capture(timeout=1000)
        
        if capture_result is None:
            timeout_count += 1
            if timeout_count > 3: break
            continue
            
        if isinstance(capture_result, tuple):
            img, width, height = capture_result
        else:
            img = capture_result
        
        timeout_count = 0 
        poses = net.Process(img, overlay="links,keypoints")
        autotune_active = is_palm_open(poses)
        
        center_coords = (int(40), int(40))
        if autotune_active:
            jetson.utils.cudaDrawCircle(img, center_coords, 15, (0, 255, 0, 255)) 
        else:
            jetson.utils.cudaDrawCircle(img, center_coords, 15, (255, 0, 0, 255)) 
            
        display.Render(img)
        
        frame_rgba = jetson.utils.cudaToNumpy(img)
        frame_bgr = cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2BGR)
        video_writer.write(frame_bgr)

except KeyboardInterrupt:
    print("\nStopping application manually via terminal interrupt...")

finally:
    print("Shutting down cleanly and closing file handlers...")
    audio_stream.stop_stream()
    audio_stream.close()
    p.terminate()
    wave_file.close()
    video_writer.release()
    
    print("🎬 Muxing video and boosted audio track together using FFmpeg...")
    cmd = f"ffmpeg -y -i {TEMP_VIDEO_FILENAME} -i {WAVE_OUTPUT_FILENAME} -c:v copy -c:a aac {FINAL_OUTPUT_FILENAME}"
    subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    if os.path.exists(TEMP_VIDEO_FILENAME): os.remove(TEMP_VIDEO_FILENAME)
    if os.path.exists(WAVE_OUTPUT_FILENAME): os.remove(WAVE_OUTPUT_FILENAME)
    
    print(f"✅ Louder studio video file saved cleanly as: {FINAL_OUTPUT_FILENAME}")
