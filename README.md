# BRIEF about your project. 
This project unlocks the ability to control the presence of auto-tune with your physical hands outside of the DAW. Whenever the user opens their palm, the autotune activates opposed to when the user closes their hand into a fist, their voice returns to normal, disabling the autotune.

# Write about the librares 

1. PyAudio (Hardware Sound Input/Output)
PyAudio is a library that has the ability to link the code in my python script to the NVIDIA Orin Jetson Nano Linux Sound Architecture. Meaning that with PyAudio, we can control the sound being outputed on the Jetson Nano. It manages the physical audio ports on the Jetson Nano and opens a low-latency audio stream that is constantly pull the raw information from the microphones input. 

2. Aubio (Pitch Detection Engine)
Aubio is a digital signal processing framework built to analyze musical audio features. It acts as the ears of the program, monitering your voice and using its algorithm to isolate background noise to detect the pitch of your voice helping the Auto-Tune effect to not be affected by the sound around you.

3. NumPy (Matrix Mathematics)
The core scientific computing library used for fast numerical operations and multi-dimensional array calculations in Python. NumPy procceses the sound-waves from your microphone into a long list of numbers. NumPy normalizes these raw 16-bit binary integer streams into 32-bit floating-point arrays so the script can execute mathematical Fast Fourier Transforms (FFT) instantly.

4. Jetson Inference & Utils (Nvidia GPU Edge-AI)
Jetson Inference is Nvidia's proprietary library designed to deploy deep learning models natively onto embedded Jetson hardware using highly optimized TensorRT acceleration.
 a. poseNet: Loads the pre-trained resnet18-hand model onto the GPU to track 21 distinct skeletal coordinate landmarks on your fingers.
 b. videoSource: Deploys an accelerated GStreamer pipeline to pull 480p frames from your  webcam.
 c. videoOutput: Hardware-encodes the final visual frames directly into an H.264 video format while maintaining low latency.

 5. OpenCV & FFmpeg (Media Handling)
 OpenCV and FFmpeg are frameworks used for computer vision operations and multimedia stream encoding. They handle background pixel matrix conversions and bind your microphone audio track to your camera frames, making sure the user doesn't experience any delays between the audio and video playback.