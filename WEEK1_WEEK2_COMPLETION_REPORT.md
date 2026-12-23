WORLDFORGE

## Week 1 & Week 2 Project Completion Report

**Project Domain:** Generative AI – World Models and Diffusion  
**Technologies:** Python, PyTorch, DiT, VAE, React, WebRTC  
**Internship:** Infotact Solutions

---

## 1. Project Overview

WorldForge is an interactive AI-based world model project that uses video data, latent representations and action-conditioned diffusion models to generate future visual frames based on user inputs.

The project combines deep learning models with a React-based interactive interface and WebRTC communication.

## 2. Week 1 – Dataset Preparation and Latent Encoding

### Objectives

- Prepare an action-labelled video dataset.
- Extract video frames.
- Encode frames into latent representations using a VAE.
- Develop a React canvas and Python WebRTC streaming backend.

### Work Completed

- Integrated the BAIR robotic trajectory dataset.
- Processed 256 trajectories containing 7,680 video frames.
- Extracted and organized video frames.
- Generated action-labelled CSV data.
- Implemented and trained a Variational Autoencoder.
- Generated 128-dimensional latent representations.
- Developed a React-based interactive canvas.
- Implemented Python video streaming using aiortc and WebRTC.

### Outcome

Successfully completed dataset preparation, VAE-based latent encoding and the initial interactive video streaming environment.

## 3. Week 2 – Action-Conditioned Diffusion Transformer

### Objectives

- Develop an Action-Conditioned Diffusion Transformer.
- Predict future latent frames using previous frames and action inputs.
- Integrate keyboard controls through WebRTC DataChannels.
- Connect model inference with the interactive interface.

### Work Completed

- Implemented a compact Action-Conditioned DiT architecture.
- Used four previous latent frames as context.
- Integrated action embeddings into the model.
- Prepared the action-conditioned training dataset.
- Trained the DiT model for 20 epochs.
- Saved the trained model checkpoint.
- Implemented inference using the trained DiT and VAE models.
- Generated a sequence of 30 consecutive frames.
- Integrated keyboard controls W, A, S and D.
- Connected React keyboard inputs to the Python backend through WebRTC DataChannels.
- Integrated generated-frame updates into the WebRTC video stream.

### Outcome

Successfully implemented the core action-conditioned latent prediction and video generation pipeline.

## 4. Technology Stack

| Component            | Technology                    |
| -------------------- | ----------------------------- |
| Programming Language | Python                        |
| Deep Learning        | PyTorch                       |
| Generative Model     | Diffusion Transformer (DiT)   |
| Latent Encoding      | Variational Autoencoder (VAE) |
| Dataset              | BAIR                          |
| Frontend             | React.js                      |
| Backend              | Python, aiohttp               |
| Communication        | WebRTC, aiortc                |
| Computer Vision      | OpenCV                        |
| Version Control      | Git and GitHub                |

## 5. Major Project Achievements

- Processed 7,680 video frames.
- Generated 128-dimensional latent representations.
- Trained an Action-Conditioned DiT model.
- Implemented keyboard-based action communication.
- Established WebRTC video streaming.
- Integrated DiT inference and VAE decoding.
- Generated a 30-frame video sequence.
- Connected generated frames to the interactive streaming pipeline.

## 6. Challenges and Solutions

- **Dataset processing:** Organized trajectory data and extracted video frames using Python and OpenCV.
- **Model training:** Addressed CPU-based training limitations and completed model training.
- **Latent and action alignment:** Prepared compatible action-conditioned latent sequences.
- **WebRTC integration:** Implemented DataChannel communication between React and Python.
- **Inference integration:** Connected trained model checkpoints to the backend generation pipeline.

## 7. Current Limitations and Further Validation

- DataChannel latency must be measured against the 15 ms target.
- Left/right camera controllability requires further verification.
- Visual coherence and object permanence across generated frames require evaluation.
- Real-time generation speed can be further optimized.

## 8. Overall Conclusion

The core implementation of WorldForge for Week 1 and Week 2 has been completed. The project successfully combines dataset processing, VAE latent encoding, action-conditioned diffusion modelling, interactive React controls and WebRTC-based video streaming.

The integration of DiT and VAE inference enables the backend to generate visual frames in response to user actions, establishing the foundation for an interactive generative world model.
